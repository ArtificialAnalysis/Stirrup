"""File transfer between the host and ExecEnvs, and between two ExecEnvs.

These are free functions over the ExecEnv protocol rather than methods, so an
environment only implements primitives. Host-backed environments (those whose
``host_path`` returns a path) get a host-side fast path that preserves file
modes; others transfer bytes through ``read_file_bytes`` / ``write_file_bytes``.
"""

import logging
import shutil
from pathlib import Path, PurePosixPath

from stirrup.exec_env.base import (
    ExecEnv,
    SavedFile,
    SaveOutputFilesResult,
    UploadedFile,
    UploadFilesResult,
    _atomic_write_bytes,
    _reserve_output_destination,
    _safe_output_relative_path,
    _save_host_output_files,
)

logger = logging.getLogger(__name__)


def _host_root(env: ExecEnv) -> Path | None:
    return env.host_path(".")


async def _prepare_output_sources(source: ExecEnv, paths: list[str]) -> None:
    """Run the environment's batch preparation; a failure is logged and each path is still checked."""
    try:
        await source.prepare_output_sources(paths)
    except Exception:
        logger.exception("Preparing output sources failed in %s", type(source).__name__)


async def save_output_files(
    source: ExecEnv,
    paths: list[str],
    output_dir: Path | str,
    *,
    dest: ExecEnv | None = None,
) -> SaveOutputFilesResult:
    """Copy files out of ``source`` into a directory on the host or in another ExecEnv.

    Each source path is preserved relative to ``output_dir``: relative
    sources keep their directory structure, and absolute sources are made
    relative to a matching root from ``source.output_source_roots()``.
    Sources that are empty, contain traversal, fall outside every declared
    root, or fail ``source.resolve_output_source()`` are rejected, and a
    second source that resolves to an already-claimed destination is rejected
    rather than overwriting it (first requested output wins). Every rejection
    is recorded in ``SaveOutputFilesResult.failed``. Sources stay in place.

    Args:
        source: Environment to copy from.
        paths: Paths in ``source``.
        output_dir: A host directory, or a directory in ``dest`` when given.
        dest: Destination environment for a cross-environment transfer.
    """
    paths = list(dict.fromkeys(paths))
    await _prepare_output_sources(source, paths)
    if dest is None and _host_root(source) is not None:
        return await _save_host_backed(source, paths, output_dir)

    result = SaveOutputFilesResult()
    output_dir_str = str(output_dir)
    reserved_destinations: dict[str, str] = {}
    local_output_root = Path(output_dir)
    if dest is None:
        local_output_root.mkdir(parents=True, exist_ok=True)

    for source_path in dict.fromkeys(paths):
        try:
            relative_path = _safe_output_relative_path(source_path, source_roots=source.output_source_roots())
            resolved_source_path = await source.resolve_output_source(source_path)
            content = await source.read_file_bytes(resolved_source_path)

            if dest is not None:
                destination = PurePosixPath(output_dir_str) / relative_path
                identity = await dest.output_destination_identity(destination.as_posix(), output_dir)
                if identity in reserved_destinations:
                    raise ValueError(
                        f"Output destination collision: {destination} "
                        f"(already claimed by {reserved_destinations[identity]})"
                    )
                reserved_destinations[identity] = source_path
                logger.debug(
                    "CROSS-ENV TRANSFER: %s (%d bytes) -> %s (dest: %s)",
                    source_path,
                    len(content),
                    destination,
                    type(dest).__name__,
                )
                await dest.write_file_bytes(destination.as_posix(), content)
                result.saved.append(SavedFile(source_path, destination, len(content)))
            else:
                local_destination = local_output_root.joinpath(*relative_path.parts)
                _reserve_output_destination(
                    local_destination,
                    reserved_destinations,
                    claimant=source_path,
                    output_root=local_output_root,
                )
                logger.debug("SAVE TO LOCAL: %s (%d bytes) -> %s", source_path, len(content), local_destination)
                _atomic_write_bytes(content, local_destination)
                result.saved.append(SavedFile(source_path, local_destination, len(content)))
        except (ValueError, FileNotFoundError) as e:
            logger.warning("TRANSFER FAILED: %s -> %s: %s", source_path, output_dir_str, e)
            result.failed[source_path] = str(e)
        except Exception as e:
            logger.exception("TRANSFER FAILED: %s -> %s", source_path, output_dir_str)
            result.failed[source_path] = str(e)

    return result


async def _save_host_backed(source: ExecEnv, paths: list[str], output_dir: Path | str) -> SaveOutputFilesResult:
    """Copy outputs of a host-backed environment on the host, preserving file modes."""
    resolved: dict[str, str] = {}
    rejected: dict[str, str] = {}
    for source_path in dict.fromkeys(paths):
        try:
            resolved[source_path] = await source.resolve_output_source(source_path)
        except (ValueError, FileNotFoundError) as exc:
            logger.warning("Rejected output file %s: %s", source_path, exc)
            rejected[source_path] = str(exc)
        except Exception as exc:
            logger.exception("Could not resolve output file %s", source_path)
            rejected[source_path] = str(exc)

    def resolve_on_host(source_path: str) -> Path:
        host = source.host_path(resolved[source_path])
        if host is None:
            raise ValueError(f"Output source is not host-backed: {source_path}")
        return host

    result = _save_host_output_files(
        list(resolved),
        output_dir,
        source_roots=source.output_source_roots(),
        resolve_source=resolve_on_host,
    )
    result.failed = {**rejected, **result.failed}
    return result


async def upload_files(
    dest: ExecEnv,
    *paths: Path | str,
    source: ExecEnv | None = None,
    dest_dir: str | None = None,
) -> UploadFilesResult:
    """Copy files or directories into ``dest``.

    A file lands at ``dest_dir/<name>``. A directory lands at
    ``dest_dir/<name>/...`` when ``dest_dir`` is None, and its contents land
    directly in ``dest_dir`` otherwise. Reported ``dest_path`` values are
    paths in ``dest``, relative to its working directory unless ``dest_dir``
    is absolute.

    Args:
        dest: Environment to copy into.
        *paths: Host paths, or paths in ``source`` when given.
        source: Source environment for a cross-environment transfer.
        dest_dir: Destination directory in ``dest``; None means its working directory.
    """
    if source is None and _host_root(dest) is not None:
        return _upload_host_backed(dest, *paths, dest_dir=dest_dir)

    result = UploadFilesResult()
    dest_dir_str = dest_dir or ""

    def dest_for(relative: str) -> str:
        return f"{dest_dir_str}/{relative}" if dest_dir_str else relative

    for path in paths:
        path_str = str(path)
        try:
            if source is not None:
                if await source.is_directory(path_str):
                    dir_name = Path(path_str).name
                    for rel_file_path in await source.list_files(path_str):
                        src_file_path = f"{path_str}/{rel_file_path}"
                        dest_path = dest_for(rel_file_path) if dest_dir_str else f"{dir_name}/{rel_file_path}"
                        content = await source.read_file_bytes(src_file_path)
                        await dest.write_file_bytes(dest_path, content)
                        result.uploaded.append(UploadedFile(Path(src_file_path), dest_path, len(content)))
                else:
                    content = await source.read_file_bytes(path_str)
                    dest_path = dest_for(Path(path_str).name)
                    await dest.write_file_bytes(dest_path, content)
                    result.uploaded.append(UploadedFile(Path(path_str), dest_path, len(content)))
            else:
                local_path = Path(path)
                if not local_path.exists():
                    raise FileNotFoundError("File or directory does not exist")
                if local_path.is_dir():
                    for file_path in local_path.rglob("*"):
                        if file_path.is_file():
                            relative = file_path.relative_to(local_path).as_posix()
                            dest_path = dest_for(relative) if dest_dir_str else f"{local_path.name}/{relative}"
                            content = file_path.read_bytes()
                            await dest.write_file_bytes(dest_path, content)
                            result.uploaded.append(UploadedFile(file_path, dest_path, len(content)))
                else:
                    dest_path = dest_for(local_path.name)
                    content = local_path.read_bytes()
                    await dest.write_file_bytes(dest_path, content)
                    result.uploaded.append(UploadedFile(local_path, dest_path, len(content)))
        except Exception as e:
            logger.debug("UPLOAD FAILED: %s -> %s: %s", path_str, dest_dir_str, e)
            result.failed[path_str] = str(e)

    return result


def _upload_host_backed(dest: ExecEnv, *paths: Path | str, dest_dir: str | None) -> UploadFilesResult:
    """Copy host files into a host-backed environment, preserving modes and directory structure."""
    result = UploadFilesResult()
    dest_dir_str = dest_dir or ""
    try:
        dest_base = dest.host_path(dest_dir_str or ".")
    except Exception as exc:
        for path in paths:
            result.failed[str(path)] = str(exc)
        return result
    if dest_base is None:
        raise RuntimeError(f"{type(dest).__name__} stopped being host-backed during upload")
    dest_base.mkdir(parents=True, exist_ok=True)

    def env_path(relative: PurePosixPath) -> str:
        return (PurePosixPath(dest_dir_str) / relative).as_posix() if dest_dir_str else relative.as_posix()

    for raw_source in paths:
        source_path = Path(raw_source).resolve()
        if not source_path.exists():
            result.failed[str(source_path)] = "File or directory does not exist"
            logger.warning("Upload source does not exist: %s", source_path)
            continue
        try:
            if source_path.is_file():
                shutil.copy2(source_path, dest_base / source_path.name)
                result.uploaded.append(
                    UploadedFile(source_path, env_path(PurePosixPath(source_path.name)), source_path.stat().st_size)
                )
            elif source_path.is_dir():
                if dest_dir_str:
                    # An explicit dest_dir receives the directory's contents.
                    target, prefix = dest_base, PurePosixPath()
                    for item in source_path.iterdir():
                        if item.is_file():
                            shutil.copy2(item, target / item.name)
                        else:
                            shutil.copytree(item, target / item.name, dirs_exist_ok=True)
                else:
                    target, prefix = dest_base / source_path.name, PurePosixPath(source_path.name)
                    shutil.copytree(source_path, target, dirs_exist_ok=True)
                for file_path in source_path.rglob("*"):
                    if file_path.is_file():
                        relative = PurePosixPath(*file_path.relative_to(source_path).parts)
                        result.uploaded.append(
                            UploadedFile(file_path, env_path(prefix / relative), file_path.stat().st_size)
                        )
        except Exception as exc:
            result.failed[str(source_path)] = str(exc)
            logger.exception("Failed to upload: %s", source_path)

    return result
