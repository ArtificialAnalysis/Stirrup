"""E2B execution environment: a cloud sandbox."""

import shlex
from contextlib import AbstractAsyncContextManager
from pathlib import Path, PurePosixPath
from typing import Self

try:
    from e2b import InvalidArgumentException, TimeoutException
    from e2b.sandbox.filesystem.filesystem import FileType
    from e2b_code_interpreter import AsyncSandbox, CommandExitException
except ImportError as e:
    raise ImportError(
        "Requires installation of the e2b extra. Install with (for example): `uv pip install stirrup[e2b]` or `uv add stirrup[e2b]`",
    ) from e

import logging

from stirrup.constants import SANDBOX_REQUEST_TIMEOUT, SANDBOX_TIMEOUT
from stirrup.exec_env.base import DEFAULT_COMMAND_TIMEOUT, CommandResult, ExecEnv, OutputSourceRoot

logger = logging.getLogger(__name__)

# Home/working directory of the default E2B sandbox template. A custom template
# must use this same home directory; otherwise output-path resolution and symlink
# validation reject files that live under its actual home.
E2B_WORKING_DIR = "/home/user"


def _quote_argv_for_shell(argv: list[str]) -> str:
    """Render argv as a shell command string that runs exactly those arguments.

    Every argument is quoted. The command word is quoted even when it would
    not normally need it, so the shell cannot treat it as a reserved word
    (``time``) or an assignment — only as a plain command lookup. This matches
    the behavior of the backends that skip the shell entirely.
    """
    head = "'" + argv[0].replace("'", "'\"'\"'") + "'"
    return f"{head} {shlex.join(argv[1:])}" if len(argv) > 1 else head


def _absolute(path: str) -> str:
    """Anchor a relative sandbox path at the working directory."""
    return str(PurePosixPath(E2B_WORKING_DIR, path))


def make_create_gate(max_rate: float, time_period: float = 1) -> AbstractAsyncContextManager[object]:
    """Build a shared rate-limit gate suitable for ``E2BExecEnv(create_gate=...)``.

    Wraps ``aiolimiter.AsyncLimiter`` so callers don't have to import it directly.
    Pass a single instance to every environment that should share the same budget — e.g.
    to stay within E2B's per-account /sandboxes rate limit.

    Args:
        max_rate: Maximum number of sandbox creations allowed per ``time_period`` seconds.
        time_period: Window in seconds over which ``max_rate`` applies. Defaults to 1
                     (per-second cap), unlike ``AsyncLimiter``'s 60s default.

    Raises:
        ImportError: If the ``aiolimiter`` package is not installed. Install it via the
            ``e2b-throttle`` extra (``pip install stirrup[e2b-throttle]``) or directly
            (``pip install aiolimiter``).

    """
    try:
        from aiolimiter import AsyncLimiter
    except ImportError as e:
        raise ImportError(
            "Sandbox creation throttling requires the `aiolimiter` package, which is not installed. "
            "Install it via the `e2b-throttle` extra (e.g. `uv pip install stirrup[e2b-throttle]` "
            "or `uv add stirrup[e2b-throttle]`), or install `aiolimiter` directly.",
        ) from e
    return AsyncLimiter(max_rate=max_rate, time_period=time_period)


class E2BExecEnv(ExecEnv):
    """E2B cloud sandbox execution environment.

    Relative paths are relative to ``/home/user`` (``E2B_WORKING_DIR``).

    Usage:
        env = E2BExecEnv(timeout=600, template="my-template")
        agent = Agent(client=client, name="assistant", tools=[ShellToolProvider(env)])

        async with E2BExecEnv() as env:
            result = await env.run_command("python script.py")
    """

    def __init__(
        self,
        *,
        timeout: int = SANDBOX_TIMEOUT,
        request_timeout: int = SANDBOX_REQUEST_TIMEOUT,
        template: str | None = None,
        create_gate: AbstractAsyncContextManager[object] | None = None,
        sandbox_kwargs: dict | None = None,
        default_timeout: float = DEFAULT_COMMAND_TIMEOUT,
    ) -> None:
        """Initialize E2B execution environment configuration.

        Args:
            timeout: Execution environment lifetime in seconds (default: 10 minutes).
            template: Optional E2B template name/alias. A custom template must
                use ``/home/user`` as its home/working directory; output-path
                resolution and symlink validation are anchored there, so a
                template with a different home will have its output files
                rejected as outside the execution root.
            sandbox_kwargs: Additional keyword arguments forwarded to
                            ``AsyncSandbox.create`` (e.g. ``allow_internet_access=False``,
                            ``metadata={...}``, ``envs={...}``). ``timeout`` and
                            ``template`` take precedence over matching keys here.
            create_gate: Optional async context manager entered immediately before
                         each AsyncSandbox.create() call. Use to throttle/serialize
                         sandbox creation when many environments start concurrently —
                         e.g., to stay within E2B's per-account /sandboxes rate
                         limit. Use ``make_create_gate(max_rate=5)`` from this
                         module to build a shared gate, or pass any
                         ``AbstractAsyncContextManager`` of your choice.
                         ``make_create_gate`` requires the ``e2b-throttle`` extra
                         (``pip install stirrup[e2b-throttle]``).
            default_timeout: Timeout in seconds for ``run_command`` calls that
                pass ``timeout=None``. Distinct from ``timeout`` above, which is
                the sandbox lifetime.

        """
        self._default_timeout = default_timeout
        self._timeout = timeout
        self._request_timeout = request_timeout
        self._template = template
        self._sandbox_kwargs = sandbox_kwargs or {}
        self._sbx: AsyncSandbox | None = None
        self._create_gate = create_gate

    async def __aenter__(self) -> Self:
        """Create the E2B sandbox."""
        kwargs: dict = {**self._sandbox_kwargs, "timeout": self._timeout}
        if self._template:
            kwargs["template"] = self._template

        if self._create_gate is not None:
            async with self._create_gate:
                self._sbx = await AsyncSandbox.create(**kwargs)
        else:
            self._sbx = await AsyncSandbox.create(**kwargs)

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Cleanup the E2B execution environment."""
        if self._sbx:
            await self._sbx.kill()  # ty: ignore[no-matching-overload]
            self._sbx = None

    async def read_file_bytes(self, path: str) -> bytes:
        """Read file content as bytes from the E2B sandbox.

        Args:
            path: File path within the sandbox.

        Returns:
            File contents as bytes.

        Raises:
            RuntimeError: If environment not started.
            FileNotFoundError: If file does not exist.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        path = _absolute(path)

        if not await self._sbx.files.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        file_bytes = await self._sbx.files.read(path, format="bytes", request_timeout=self._request_timeout)
        return bytes(file_bytes)

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        """Write bytes to a file in the E2B sandbox.

        Args:
            path: Destination path within the sandbox.
            content: File contents to write.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        path = _absolute(path)

        await self._sbx.files.write(path, content, request_timeout=self._request_timeout)

    async def file_exists(self, path: str) -> bool:
        """Check if a file exists in the E2B sandbox.

        Args:
            path: File path within the sandbox.

        Returns:
            True if the file exists, False otherwise.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        path = _absolute(path)

        return await self._sbx.files.exists(path)

    async def is_directory(self, path: str) -> bool:
        """Check if a path is a directory in the E2B sandbox.

        Args:
            path: Path within the sandbox.

        Returns:
            True if the path exists and is a directory, False otherwise.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        path = _absolute(path)

        if not await self._sbx.files.exists(path):
            return False

        info = await self._sbx.files.get_info(path)
        return info.type == FileType.DIR

    async def list_files(self, path: str) -> list[str]:
        """List all files recursively in a directory within the E2B sandbox.

        Args:
            path: Directory path within the sandbox.

        Returns:
            List of file paths (relative to the given path) for all files in the directory.
            Returns an empty list if the path is a file or doesn't exist.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        path = _absolute(path)

        if not await self._sbx.files.exists(path):
            return []

        info = await self._sbx.files.get_info(path)
        if info.type != FileType.DIR:
            return []

        # Use find command to list all files recursively
        result = await self.run_command(["find", path, "-type", "f"])
        if result.exit_code != 0:
            return []

        files = []
        for line in result.stdout.strip().split("\n"):
            if line:
                # Convert absolute path to relative path
                rel_path = line.removeprefix(f"{path}/").removeprefix(path)
                if rel_path.startswith("/"):
                    rel_path = rel_path[1:]
                if rel_path:
                    files.append(rel_path)
        return files

    async def run_command(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
    ) -> CommandResult:
        """Run a command in the sandbox.

        E2B only accepts a command string, so an argv list is re-quoted; the
        sandbox shell then runs exactly those arguments with nothing to expand.
        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        if timeout is None:
            timeout = self._default_timeout
        if isinstance(cmd, list):
            cmd = _quote_argv_for_shell(cmd)
        cwd = _absolute(workdir) if workdir is not None else None

        try:
            r = await self._sbx.commands.run(cmd, cwd=cwd, timeout=timeout, request_timeout=self._request_timeout)

            return CommandResult(
                exit_code=getattr(r, "exit_code", 0),
                stdout=r.stdout,
                stderr=r.stderr,
            )
        except CommandExitException as exc:
            return CommandResult(
                exit_code=exc.exit_code,
                stdout=exc.stdout,
                stderr=exc.stderr,
            )
        except InvalidArgumentException as exc:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=str(exc),
                error_kind="invalid_argument",
                advice="Avoid NUL/control bytes and nested 'bash -lc'; use a quoted heredoc or base64 write.",
            )
        except TimeoutException as exc:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=str(exc),
                error_kind="timeout",
            )

    def output_source_roots(self) -> tuple[OutputSourceRoot, ...]:
        """Return absolute execution roots accepted when resolving output paths."""
        return (OutputSourceRoot(path=E2B_WORKING_DIR),)

    async def resolve_output_source(self, source_path: str) -> str:
        """Resolve an E2B source and require a regular file inside the working root."""
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        command = f"realpath -ze -- {shlex.quote(source_path)}"
        try:
            result = await self._sbx.commands.run(
                command,
                timeout=self._default_timeout,
                request_timeout=self._request_timeout,
            )
        except CommandExitException as exc:
            raise ValueError(f"Could not resolve E2B output source: {source_path}") from exc

        resolved_paths = [path for path in result.stdout.split("\0") if path]
        if len(resolved_paths) != 1:
            raise ValueError(f"Could not resolve E2B output source: {source_path}")
        resolved_path = PurePosixPath(resolved_paths[0])
        try:
            resolved_path.relative_to(PurePosixPath(E2B_WORKING_DIR))
        except ValueError as exc:
            raise ValueError(f"E2B output source is outside E2B execution root: {source_path}") from exc

        info = await self._sbx.files.get_info(resolved_path.as_posix())
        if info.type != FileType.FILE:
            raise ValueError(f"Path is not a file (type: {info.type})")
        return resolved_path.as_posix()

    async def output_destination_identity(self, destination: str, output_root: Path | str) -> str:
        """Validate a cross-environment destination and return its canonical identity.

        Raises:
            RuntimeError: If the execution environment is not started.
            ValueError: If the destination escapes ``output_root`` or the
                sandbox cannot canonicalize the paths.
        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        command = f"realpath -zm -- {shlex.quote(str(output_root))} {shlex.quote(destination)}"
        try:
            result = await self._sbx.commands.run(
                command,
                timeout=self._default_timeout,
                request_timeout=self._request_timeout,
            )
        except CommandExitException as exc:
            raise ValueError(
                "Could not resolve cross-environment output destination: "
                f"realpath exited {exc.exit_code}: {(exc.stderr or exc.stdout).strip()}"
            ) from exc
        resolved_paths = [path for path in result.stdout.split("\0") if path]
        if len(resolved_paths) != 2:
            raise ValueError(
                "Could not resolve cross-environment output destination "
                f"(expected 2 NUL-terminated paths from realpath; stdout: {result.stdout!r}, "
                f"stderr: {result.stderr!r})"
            )

        resolved_root, resolved_destination = map(PurePosixPath, resolved_paths)
        try:
            resolved_destination.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"Output destination escapes output directory: {destination}") from exc

        return resolved_destination.as_posix()
