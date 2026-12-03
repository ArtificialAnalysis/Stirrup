"""Local execution environment: an isolated temp directory on the host."""

import contextlib
import logging
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Self

import anyio

from stirrup.exec_env.base import (
    DEFAULT_COMMAND_TIMEOUT,
    CommandResult,
    ExecEnv,
    OutputSourceRoot,
    _atomic_write_bytes,
    _host_output_destination_identity,
)

logger = logging.getLogger(__name__)


class LocalExecEnv(ExecEnv):
    """Runs commands on the host, in a fresh temp directory that is removed on exit.

    This is not a sandbox: commands can reach the whole host filesystem. File
    operations are confined to the temp directory, but commands are not; the
    shell tool provider applies an absolute-path guard for this environment by
    default.

    Usage:
        async with LocalExecEnv() as env:
            result = await env.run_command("python --version")
    """

    def __init__(
        self,
        *,
        temp_base_dir: Path | str | None = None,
        default_timeout: float = DEFAULT_COMMAND_TIMEOUT,
    ) -> None:
        """Configure the environment.

        Args:
            temp_base_dir: Directory to create the temp directory in. None uses
                the system default.
            default_timeout: Timeout in seconds for ``run_command`` calls that pass ``timeout=None``.
        """
        self._temp_dir: Path | None = None
        self._temp_base_dir: Path | None = Path(temp_base_dir) if temp_base_dir else None
        self._default_timeout = default_timeout

    @property
    def isolated(self) -> bool:
        """False: commands run on the host and can reach its whole filesystem."""
        return False

    @property
    def temp_dir(self) -> Path | None:
        """The temp directory, or None if not started."""
        return self._temp_dir

    async def __aenter__(self) -> Self:
        """Create the temp directory."""
        if self._temp_base_dir:
            self._temp_base_dir.mkdir(parents=True, exist_ok=True)
        self._temp_dir = Path(tempfile.mkdtemp(prefix="local_exec_env_", dir=self._temp_base_dir))
        logger.debug("Created local execution environment temp directory: %s", self._temp_dir)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Cleanup the local execution environment."""
        if self._temp_dir and self._temp_dir.exists():
            try:
                shutil.rmtree(self._temp_dir)
            except Exception as exc:
                logger.warning("Failed to cleanup temp directory %s: %s", self._temp_dir, exc)
        self._temp_dir = None

    def _resolve_and_validate_path(self, path: str) -> Path:
        """Resolve a path and validate it's within the temp directory.

        Args:
            path: File path (relative or absolute within the temp dir).

        Returns:
            Resolved absolute Path.

        Raises:
            RuntimeError: If environment not started.
            ValueError: If path is outside temp directory.
            FileNotFoundError: If path does not exist (for reads).

        """
        if self._temp_dir is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = self._temp_dir / resolved

        # Security: ensure path is within temp directory
        try:
            resolved.resolve().relative_to(self._temp_dir.resolve())
        except ValueError as e:
            raise ValueError(f"Path is outside execution environment: {path}") from e

        return resolved

    def host_path(self, path: str) -> Path:
        """Return the host path for ``path``; every path in this environment is on the host."""
        return self._resolve_and_validate_path(path)

    async def read_file_bytes(self, path: str) -> bytes:
        """Read file content as bytes from the temp directory.

        Args:
            path: File path (relative or absolute within the temp dir).

        Returns:
            File contents as bytes.

        Raises:
            RuntimeError: If environment not started.
            ValueError: If path is outside temp directory.
            FileNotFoundError: If file does not exist.

        """
        resolved = self._resolve_and_validate_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return resolved.read_bytes()

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        """Write bytes to a file in the temp directory.

        Args:
            path: Destination path (relative or absolute within the temp dir).
            content: File contents to write.

        Raises:
            RuntimeError: If environment not started.
            ValueError: If path is outside temp directory.

        """
        resolved = self._resolve_and_validate_path(path)
        _atomic_write_bytes(content, resolved)

    async def file_exists(self, path: str) -> bool:
        """Check if a file exists in the temp directory.

        Args:
            path: File path (relative or absolute within the temp dir).

        Returns:
            True if the file exists, False otherwise.

        Raises:
            RuntimeError: If environment not started.
            ValueError: If path is outside temp directory.

        """
        resolved = self._resolve_and_validate_path(path)
        return resolved.exists() and resolved.is_file()

    async def is_directory(self, path: str) -> bool:
        """Check if a path is a directory in the temp directory.

        Args:
            path: Path (relative or absolute within the temp dir).

        Returns:
            True if the path exists and is a directory, False otherwise.

        Raises:
            RuntimeError: If environment not started.
            ValueError: If path is outside temp directory.

        """
        resolved = self._resolve_and_validate_path(path)
        return resolved.exists() and resolved.is_dir()

    async def list_files(self, path: str) -> list[str]:
        """List all files recursively in a directory within the temp directory.

        Args:
            path: Directory path (relative or absolute within the temp dir).

        Returns:
            List of file paths (relative to the given path) for all files in the directory.
            Returns an empty list if the path is a file or doesn't exist.

        Raises:
            RuntimeError: If environment not started.
            ValueError: If path is outside temp directory.

        """
        resolved = self._resolve_and_validate_path(path)
        if not resolved.exists() or not resolved.is_dir():
            return []

        files = []
        for file_path in resolved.rglob("*"):
            if file_path.is_file():
                rel_path = file_path.relative_to(resolved)
                files.append(str(rel_path))
        return files

    async def run_command(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
    ) -> CommandResult:
        """Run a command in the temp directory (or ``workdir`` inside it).

        A string runs through bash; a list runs as argv without a shell. On
        timeout the whole process group is killed.
        """
        if self._temp_dir is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        if timeout is None:
            timeout = self._default_timeout
        cwd = self._resolve_and_validate_path(workdir) if workdir is not None else self._temp_dir

        process = None
        process = None
        try:
            with anyio.fail_after(timeout):
                # start_new_session=True puts the child at the head of its own
                # session, so pgid == child pid and we can killpg the whole tree
                # on timeout. Without it, process.kill() only terminates the
                # root process, leaving grandchildren reparented to init (same
                # bug shape as the docker orphan leak that motivated this PR).
                process = await anyio.open_process(
                    cmd if isinstance(cmd, list) else ["bash", "-c", cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=cwd,
                    start_new_session=True,
                )

                # Read all output from streams concurrently
                stdout_chunks: list[bytes] = []
                stderr_chunks: list[bytes] = []

                async def read_stdout() -> None:
                    if process.stdout:
                        stdout_chunks.extend([chunk async for chunk in process.stdout])

                async def read_stderr() -> None:
                    if process.stderr:
                        stderr_chunks.extend([chunk async for chunk in process.stderr])

                async with anyio.create_task_group() as tg:
                    tg.start_soon(read_stdout)
                    tg.start_soon(read_stderr)

                await process.wait()

                return CommandResult(
                    exit_code=process.returncode or 0,
                    stdout=b"".join(stdout_chunks).decode("utf-8", errors="replace"),
                    stderr=b"".join(stderr_chunks).decode("utf-8", errors="replace"),
                )

        except TimeoutError:
            if process:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                with anyio.move_on_after(5):
                    await process.wait()
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=f"Command timed out after {timeout} seconds",
                error_kind="timeout",
            )
        except Exception as exc:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=str(exc),
                error_kind="execution_error",
            )

    def output_source_roots(self) -> tuple[OutputSourceRoot, ...]:
        """Return absolute execution roots accepted when resolving output paths."""
        return (OutputSourceRoot.for_host(self._temp_dir),) if self._temp_dir is not None else ()

    async def output_destination_identity(self, destination: str, output_root: Path | str) -> str:
        """Validate a cross-environment destination and return its host identity."""
        resolved_destination = self._resolve_and_validate_path(destination)
        resolved_root = self._resolve_and_validate_path(str(output_root))
        return _host_output_destination_identity(resolved_destination, resolved_root)
