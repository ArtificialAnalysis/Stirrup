"""The ExecEnv protocol: the layer that talks to an execution environment provider.

An ExecEnv is where commands run and files live (a Docker container, an E2B
sandbox, a local temp directory). It holds no tool or model-facing policy: no
allowlists, no output formatting, no tool schemas. Tool providers in
``stirrup.tools.shell`` build tools on top of an ExecEnv.
"""

import logging
import os
import shutil
import tempfile
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath
from stat import S_IMODE
from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

if TYPE_CHECKING:
    from stirrup.exec_env.process import ProcessRunner

logger = logging.getLogger(__name__)

DEFAULT_COMMAND_TIMEOUT = 60 * 5
"""Default per-command wall-clock timeout, in seconds, when a caller passes ``timeout=None``."""


@dataclass(frozen=True)
class OutputSourceRoot:
    """An absolute execution-environment root accepted when resolving output paths.

    Attributes:
        path: Absolute POSIX root path (execution environments are Linux).
        host_path: Set when this root is a directory on the host filesystem.
            Enables canonical (symlink-aware) resolution, e.g. accepting
            ``/tmp/...`` spellings of a ``/private/tmp/...`` root on macOS.
    """

    path: str
    host_path: Path | None = None

    @classmethod
    def for_host(cls, path: Path) -> "OutputSourceRoot":
        """Build a root backed by the host filesystem."""
        return cls(path=str(path), host_path=path)


def _safe_output_relative_path(
    source_path: str,
    *,
    source_roots: tuple[OutputSourceRoot, ...] = (),
) -> PurePosixPath:
    """Return a safe POSIX path relative to an output destination.

    Relative paths retain their directory structure. Absolute paths are made
    relative to the first matching backend root; for host-backed roots a
    symlink-equivalent (canonical) spelling of the root is also accepted.

    Raises:
        ValueError: If the path is empty, contains NUL or traversal, does not
            identify a file, or is absolute but outside every declared root.
    """
    if not source_path or "\x00" in source_path:
        raise ValueError("Output source path is empty or invalid")

    source = PurePosixPath(source_path)
    if ".." in source.parts:
        raise ValueError(f"Output source path contains traversal: {source_path}")
    if not source.name:
        raise ValueError(f"Output source path does not identify a file: {source_path}")

    relative = _relative_to_canonical_host_root(source_path, source_roots)
    if relative is None:
        relative = source
        if source.is_absolute():
            for root in (PurePosixPath(item.path) for item in source_roots):
                try:
                    relative = source.relative_to(root)
                except ValueError:
                    continue
                break
            else:
                raise ValueError(f"Output source path is outside known execution roots: {source_path}")

    if not relative.name or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Output source path cannot be safely preserved: {source_path}")
    return relative


def _relative_to_canonical_host_root(
    source_path: str,
    source_roots: tuple[OutputSourceRoot, ...],
) -> PurePosixPath | None:
    """Preserve a lexical suffix beneath an equivalent canonical host root."""
    source = Path(source_path)
    if not source.is_absolute():
        return None

    for root in source_roots:
        if root.host_path is None:
            continue
        canonical_root = root.host_path.resolve(strict=False)
        for ancestor in (source, *source.parents):
            if ancestor.resolve(strict=False) == canonical_root:
                return PurePosixPath(*source.relative_to(ancestor).parts)
    return None


def _is_case_sensitive_filesystem(directory: Path) -> bool:
    """Probe whether names differing only by case are distinct in ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, probe_name = tempfile.mkstemp(prefix=".stirrup-Case-Probe-", dir=directory)
    os.close(descriptor)
    probe = Path(probe_name)
    alternate = probe.with_name(probe.name.swapcase())
    try:
        return not alternate.exists() or not os.path.samefile(probe, alternate)
    finally:
        probe.unlink(missing_ok=True)


def _host_output_destination_identity(destination: Path, output_root: Path) -> str:
    """Validate a host destination and return its filesystem-aware identity."""
    resolved_root = output_root.resolve(strict=False)
    resolved_destination = destination.resolve(strict=False)
    try:
        resolved_destination.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Output destination escapes output directory: {destination}") from exc

    probe_directory = resolved_destination.parent
    while not probe_directory.exists() and probe_directory != resolved_root:
        probe_directory = probe_directory.parent

    identity = str(resolved_destination)
    return identity if _is_case_sensitive_filesystem(probe_directory) else identity.casefold()


def _reserve_output_destination(
    destination: Path,
    reserved: dict[str, str],
    *,
    claimant: str,
    output_root: Path,
) -> None:
    """Reserve one canonical destination path for ``claimant``."""
    identity = _host_output_destination_identity(destination, output_root)
    if identity in reserved:
        raise ValueError(f"Output destination collision: {destination} (already claimed by {reserved[identity]})")
    reserved[identity] = claimant


@dataclass
class CommandResult:
    """Raw result from command execution (before formatting)."""

    exit_code: int
    stdout: str
    stderr: str
    error_kind: str | None = None  # "invalid_argument", "timeout", etc.
    advice: str | None = None  # Optional advice for error cases


@dataclass
class SavedFile:
    """Information about a file saved from the execution environment."""

    source_path: str  # Original path in execution environment
    output_path: PurePath  # Concrete locally; PurePosixPath in another execution environment
    size: int


@dataclass(frozen=True)
class _CapturedOutputFile:
    """One host-backed output captured before destination writes begin."""

    source_path: str
    output_path: Path
    snapshot_path: Path
    size: int
    mode: int


@dataclass
class SaveOutputFilesResult:
    """Result of saving output files from the execution environment."""

    saved: list[SavedFile] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # source_path -> error message


def _atomic_copy(snapshot: Path, destination: Path, mode: int) -> None:
    """Copy a snapshot into place without exposing a partial destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The temp name must stay valid even when the destination name is already
    # at the filesystem's maximum length.
    descriptor, temporary_name = tempfile.mkstemp(prefix=".stirrup-out-", dir=destination.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copyfile(snapshot, temporary_path)
        temporary_path.chmod(mode)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_write_bytes(content: bytes, destination: Path) -> None:
    """Write bytes atomically to a local output destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The temp name must stay valid even when the destination name is already
    # at the filesystem's maximum length.
    descriptor, temporary_name = tempfile.mkstemp(prefix=".stirrup-out-", dir=destination.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(content)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _save_host_output_files(
    paths: list[str],
    output_dir: Path | str,
    *,
    source_roots: tuple[OutputSourceRoot, ...],
    resolve_source: Callable[[str], Path],
) -> SaveOutputFilesResult:
    """Copy host-backed outputs while preserving safe source-relative paths.

    Sources are captured before any destination is written so an output
    directory may overlap the execution directory without request ordering
    changing the copied bytes. Sources remain in the execution environment.
    """
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    result = SaveOutputFilesResult()
    planned_destinations: dict[str, str] = {}
    captured_files: list[_CapturedOutputFile] = []

    with tempfile.TemporaryDirectory(prefix="stirrup-output-snapshot-") as snapshot_dir_str:
        snapshot_dir = Path(snapshot_dir_str)
        for index, source_path in enumerate(dict.fromkeys(paths)):
            try:
                relative_path = _safe_output_relative_path(source_path, source_roots=source_roots)
                source_fs_path = resolve_source(source_path)
                if not source_fs_path.exists():
                    raise FileNotFoundError("File does not exist")
                if not source_fs_path.is_file():
                    raise ValueError("Path is not a file")

                destination = output_root.joinpath(*relative_path.parts)
                _reserve_output_destination(
                    destination,
                    planned_destinations,
                    claimant=source_path,
                    output_root=output_root,
                )
                source_stat = source_fs_path.stat()
                snapshot_path = snapshot_dir / str(index)
                shutil.copyfile(source_fs_path, snapshot_path)
                captured_files.append(
                    _CapturedOutputFile(
                        source_path=source_path,
                        output_path=destination,
                        snapshot_path=snapshot_path,
                        size=snapshot_path.stat().st_size,
                        mode=S_IMODE(source_stat.st_mode),
                    )
                )
            except (ValueError, FileNotFoundError) as exc:
                result.failed[source_path] = str(exc)
                logger.warning("Rejected output file %s: %s", source_path, exc)
            except Exception as exc:
                result.failed[source_path] = str(exc)
                logger.exception("Failed to capture output file: %s", source_path)

        for captured in captured_files:
            try:
                _atomic_copy(captured.snapshot_path, captured.output_path, captured.mode)
                result.saved.append(SavedFile(captured.source_path, captured.output_path, captured.size))
            except Exception as exc:
                result.failed[captured.source_path] = str(exc)
                logger.exception("Failed to save captured file: %s", captured.source_path)

    return result


@dataclass
class UploadedFile:
    """Information about a file uploaded to the execution environment."""

    source_path: Path  # Original path on local filesystem
    dest_path: str  # Path in the execution environment
    size: int


@dataclass
class UploadFilesResult:
    """Result of uploading files to the execution environment."""

    uploaded: list[UploadedFile] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # source_path -> error message


@runtime_checkable
class ExecEnv(Protocol):
    """An execution environment: runs commands and holds files.

    Implementations must provide the abstract primitives. The concrete methods
    are defaults that hold for an environment with no host-visible filesystem
    and no absolute roots; host-backed environments override ``host_path``,
    and environments with absolute paths override the output-path hooks.

    Paths are POSIX paths inside the environment. Relative paths are relative
    to the environment's working directory.
    """

    @abstractmethod
    async def __aenter__(self) -> Self:
        """Start the environment."""
        ...

    @abstractmethod
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Stop the environment and release its resources."""
        ...

    @abstractmethod
    async def run_command(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
    ) -> CommandResult:
        """Run a command and return its raw result.

        Args:
            cmd: A string runs through bash. A list is an argv and runs without
                a shell, so its arguments are passed literally.
            timeout: Wall-clock timeout in seconds. None uses the environment's
                default.
            workdir: Directory to run in. None uses the working directory;
                relative paths are relative to it.

        Raises:
            RuntimeError: If the environment is not started.
        """
        ...

    @abstractmethod
    async def read_file_bytes(self, path: str) -> bytes:
        """Read a file.

        Raises:
            RuntimeError: If the environment is not started.
            FileNotFoundError: If the file does not exist.
        """
        ...

    @abstractmethod
    async def write_file_bytes(self, path: str, content: bytes) -> None:
        """Write a file, creating parent directories.

        Raises:
            RuntimeError: If the environment is not started.
        """
        ...

    @abstractmethod
    async def file_exists(self, path: str) -> bool:
        """Return whether ``path`` exists and is a regular file."""
        ...

    @abstractmethod
    async def is_directory(self, path: str) -> bool:
        """Return whether ``path`` exists and is a directory."""
        ...

    @abstractmethod
    async def list_files(self, path: str) -> list[str]:
        """List files under a directory recursively, relative to it.

        Returns an empty list when ``path`` is not a directory.
        """
        ...

    @property
    def isolated(self) -> bool:
        """Whether commands are confined to the environment.

        False for an environment whose commands can reach the host (such as a
        local temp directory). Tool providers use it to turn on host-protecting
        guards by default.

        The default fails safe: an environment whose files are on the host
        (``host_path`` returns a path, or raises) counts as not isolated. A
        host-backed environment whose commands still run in a sandbox, such as
        a container with a bind mount, overrides this to return True.
        """
        try:
            return self.host_path(".") is None
        except Exception:
            return False

    def host_path(self, path: str) -> Path | None:  # noqa: ARG002
        """Return the host filesystem path backing ``path``, or None if the environment is not host-backed.

        Host-backed environments (a local temp directory, a bind-mounted
        container) return a path so transfers can copy on the host and keep
        file modes. Implementations that return a path must reject paths that
        escape the environment with ``ValueError``.
        """
        return None

    def process_runner(self) -> "ProcessRunner | None":
        """Return this environment's native background-process runner, or None.

        Environments with a native background API override this and return the
        same runner on every call. None means callers fall back to
        ``ShellProcessRunner`` through ``get_process_runner(env)``. That runner is
        not implemented yet, and will need ``bash``, ``setsid`` and ``ps`` in the
        environment.
        """
        return None

    def output_source_roots(self) -> tuple[OutputSourceRoot, ...]:
        """Return the absolute roots accepted when resolving output paths.

        Environments with absolute paths override this so sources beneath a
        known root keep their structure relative to it.
        """
        return ()

    async def prepare_output_sources(self, source_paths: list[str]) -> None:  # noqa: ARG002
        """Prepare a batch of output sources before they are resolved and read.

        ``save_output_files`` calls this once with every requested path, before
        ``resolve_output_source``. Environments with a per-batch step override it
        (Docker repairs file ownership with one command). It should not raise
        for individual bad paths; ``resolve_output_source`` rejects those.
        """
        return None

    async def resolve_output_source(self, source_path: str) -> str:
        """Prepare an output source and return the path that is safe to read.

        Environments whose files need preparation before host reads, or whose
        symlinks could escape the root, override this.

        Raises:
            ValueError: If the source is invalid or escapes the environment.
        """
        return source_path

    async def output_destination_identity(self, destination: str, output_root: Path | str) -> str:
        """Validate a destination inside this environment and return its canonical identity."""
        normalized_destination = PurePosixPath(destination)
        normalized_root = PurePosixPath(str(output_root))
        if ".." in normalized_destination.parts:
            raise ValueError(f"Output destination escapes output directory: {destination}")
        try:
            normalized_destination.relative_to(normalized_root)
        except ValueError as exc:
            raise ValueError(f"Output destination escapes output directory: {destination}") from exc
        return normalized_destination.as_posix()
