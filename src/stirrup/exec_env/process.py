"""Background processes: the ProcessRunner protocol and its shell-based default.

A ``ProcessRunner`` starts commands that keep running after the call returns,
reports on them and stops them. An environment with a native background API
(such as E2B's background commands, or a local subprocess) can return its own
runner from ``ExecEnv.process_runner()``; none of the built-in environments
do yet. Every other environment is meant to get ``ShellProcessRunner``, which
will run processes through ``run_command`` and files, so environments do not
have to implement process handling. ``ShellProcessRunner`` is not implemented
yet. ``get_process_runner(env)`` picks the right one.

Runners hold no model-facing behaviour: tool providers own yield times, output
previews and formatting.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from stirrup.exec_env.base import ExecEnv

type ProcessStatus = Literal["running", "completed", "terminated"]
"""``completed``: exited on its own and has an exit code. ``terminated``: stopped by
``terminate`` or by something other than its own exit, with no exit code."""


class ProcessOperationError(RuntimeError):
    """A process operation failed while the environment itself stayed available.

    Tool providers report it to the model as a failed call. Any other exception
    from a ProcessRunner method means the environment is unusable.
    """


@dataclass(frozen=True)
class ProcessHandle:
    """A runner-assigned reference to a started process.

    Attributes:
        id: Opaque, unique within the runner for its lifetime. Tool providers
            may show it to the model as the process ID.
    """

    id: str


@dataclass(frozen=True)
class ProcessState:
    """A cheap point-in-time view of a process, for wait loops.

    Attributes:
        status: Whether the process is running, completed or terminated.
        exit_code: Set only when ``status`` is ``"completed"``.
        output_bytes: Total bytes of combined stdout and stderr written so far,
            including any no longer retained.
    """

    status: ProcessStatus
    exit_code: int | None
    output_bytes: int


@dataclass(frozen=True)
class ProcessOutput:
    """Output written after an offset, also saved to a file in the environment.

    The bytes written after the offset are ``dropped_bytes`` that were no longer
    retained followed by ``data``. Previewing and truncating them for the model
    is the tool provider's job.

    Attributes:
        state: The process state when the output was read. ``state.output_bytes``
            is the offset to pass as ``since`` on the next read.
        data: The retained bytes written after the offset.
        dropped_bytes: Bytes written after the offset that were no longer
            retained (runners keep a bounded buffer per process). They come
            before ``data`` and are not saved.
        saved_path: Path in the environment of a file holding ``data``, or None
            when ``data`` is empty. Each read saves to a new file, so earlier
            paths stay valid.
    """

    state: ProcessState
    data: bytes
    dropped_bytes: int
    saved_path: str | None


@runtime_checkable
class ProcessRunner(Protocol):
    """Runs background processes in one execution environment.

    Contract:
        - A process's stdout and stderr are combined into one stream.
        - The runner retains a bounded amount of each process's most recent
          output; older output is dropped and reported via ``dropped_bytes``.
        - Whoever starts a process terminates it when done with it; a tool
          provider terminates its processes when it exits, even when it borrows
          its environment. A runner returned by ``ExecEnv.process_runner()`` also
          terminates its remaining processes when its environment exits.
        - Methods raise ``ProcessOperationError`` for a failed operation on a
          healthy environment, and anything else when the environment is unusable.
    """

    @abstractmethod
    async def start(self, cmd: str, *, workdir: str | None = None) -> ProcessHandle:
        """Start ``cmd`` through bash in the background and return at once.

        Args:
            cmd: Shell command.
            workdir: Directory to run in. None uses the environment's working
                directory; relative paths are relative to it.
        """
        ...

    @abstractmethod
    async def state(self, handle: ProcessHandle) -> ProcessState:
        """Return the process's current state. Cheap enough to call in a wait loop."""
        ...

    @abstractmethod
    async def read_output(self, handle: ProcessHandle, *, since: int) -> ProcessOutput:
        """Return the output written after byte offset ``since``, saving it to a file.

        Args:
            handle: The process.
            since: Offset into the process's output stream, usually the previous
                read's ``state.output_bytes``.
        """
        ...

    @abstractmethod
    async def terminate(self, handle: ProcessHandle) -> None:
        """Stop the process and every process it started. Idempotent.

        Returns once they have all exited; the state is then ``"terminated"``
        unless the process had already completed.
        """
        ...


_SHELL_RUNNER_NOT_IMPLEMENTED = (
    "ShellProcessRunner is not implemented yet, so background processes need an environment "
    "with a native runner (ExecEnv.process_runner())."
)


class ShellProcessRunner(ProcessRunner):
    """The default ProcessRunner: background processes through ``run_command`` and files.

    Will work on any ExecEnv whose commands run in a POSIX shell with
    ``bash``, ``setsid`` and ``ps``. It keeps per-process state, so create one
    per tool provider and reuse it.

    Not implemented yet: this class fixes the shape, and constructing it
    raises ``NotImplementedError`` so nothing can mistake it for a working runner.
    """

    def __init__(self, exec_env: ExecEnv) -> None:
        """Run background processes in ``exec_env``, which must already be entered when used.

        Raises:
            NotImplementedError: Always, until the runner is implemented.
        """
        self._exec_env = exec_env
        raise NotImplementedError(_SHELL_RUNNER_NOT_IMPLEMENTED)

    @property
    def exec_env(self) -> ExecEnv:
        """The environment the processes run in."""
        return self._exec_env

    async def start(self, cmd: str, *, workdir: str | None = None) -> ProcessHandle:
        raise NotImplementedError(_SHELL_RUNNER_NOT_IMPLEMENTED)

    async def state(self, handle: ProcessHandle) -> ProcessState:
        raise NotImplementedError(_SHELL_RUNNER_NOT_IMPLEMENTED)

    async def read_output(self, handle: ProcessHandle, *, since: int) -> ProcessOutput:
        raise NotImplementedError(_SHELL_RUNNER_NOT_IMPLEMENTED)

    async def terminate(self, handle: ProcessHandle) -> None:
        raise NotImplementedError(_SHELL_RUNNER_NOT_IMPLEMENTED)


def get_process_runner(exec_env: ExecEnv) -> ProcessRunner:
    """Return the environment's native runner, or a new ShellProcessRunner for it.

    Call it once per tool provider and keep the result: a ShellProcessRunner
    only knows about the processes it started.

    Raises:
        NotImplementedError: If the environment has no native runner, until
            ShellProcessRunner is implemented.
    """
    return exec_env.process_runner() or ShellProcessRunner(exec_env)
