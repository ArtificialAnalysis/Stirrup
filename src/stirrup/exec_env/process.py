"""The ProcessExecEnv protocol: background processes in an execution environment.

An environment that implements ``ProcessExecEnv`` can start a command that
keeps running after the call returns, report on it, and stop it. A background
shell tool provider builds ``code_exec`` / ``process_control`` tools on top of
it; the provider owns the model-facing behaviour (yield times, minimum waits,
XML), and the environment owns everything that depends on the provider of the
sandbox (tmux sessions, ring buffers, cgroups, or a native background API).

This module defines the contract only. Implementations live with their
environments.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from stirrup.exec_env.base import ExecEnv

type ProcessStatus = Literal["running", "completed", "terminated"]
"""``completed``: exited on its own and has an exit code. ``terminated``: stopped by
``terminate_process`` or by something other than its own exit, with no exit code."""


class ProcessOperationError(RuntimeError):
    """A process operation failed while the environment itself stayed available.

    Tool providers report it to the model as a failed call. Any other exception
    from a ProcessExecEnv method means the environment is unusable.
    """


@dataclass(frozen=True)
class ProcessHandle:
    """An environment-assigned reference to a started process.

    Attributes:
        id: Opaque, unique within the environment for its lifetime. Tool providers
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
    """Output written since an offset, saved in the environment and previewed.

    Attributes:
        state: The process state when the output was read. ``state.output_bytes``
            is the offset to pass as ``since`` on the next read.
        new_bytes: Bytes written since the requested offset, including dropped ones.
        dropped_bytes: Of ``new_bytes``, how many were no longer retained (the
            environment keeps a bounded buffer per process) and are not saved.
        saved_path: Path in the environment of a file holding the retained new
            bytes, or None when there were no new bytes. Each read saves to a new
            file, so earlier paths stay valid.
        head: The start of the retained new bytes.
        tail: The end of the retained new bytes, or None when ``head`` holds
            all of them.
        omitted_bytes: Retained bytes between ``head`` and ``tail``, in the saved
            file but not in the preview.
    """

    state: ProcessState
    new_bytes: int
    dropped_bytes: int
    saved_path: str | None
    head: bytes
    tail: bytes | None
    omitted_bytes: int


@runtime_checkable
class ProcessExecEnv(ExecEnv, Protocol):
    """An ExecEnv that can run commands in the background.

    Contract:
        - A process's stdout and stderr are combined into one stream.
        - The environment retains a bounded amount of each process's most recent
          output; older output is dropped and reported via ``dropped_bytes``.
        - Exiting the environment terminates every process it started, including
          ones whose start call did not return.
        - Methods raise ``ProcessOperationError`` for a failed operation on a
          healthy environment, and anything else when the environment is unusable.
    """

    @abstractmethod
    async def start_process(self, cmd: str, *, workdir: str | None = None) -> ProcessHandle:
        """Start ``cmd`` through bash in the background and return at once.

        Args:
            cmd: Shell command.
            workdir: Directory to run in. None uses the working directory;
                relative paths are relative to it.
        """
        ...

    @abstractmethod
    async def process_state(self, handle: ProcessHandle) -> ProcessState:
        """Return the process's current state. Cheap enough to call in a wait loop."""
        ...

    @abstractmethod
    async def read_process_output(self, handle: ProcessHandle, *, since: int, preview_bytes: int) -> ProcessOutput:
        """Save the output written after byte offset ``since`` to a file and preview it.

        Args:
            handle: The process.
            since: Offset into the process's output stream, usually the previous
                read's ``state.output_bytes``.
            preview_bytes: Most bytes to return across ``head`` and ``tail``.
                When the retained new bytes fit, they are all in ``head``.
        """
        ...

    @abstractmethod
    async def terminate_process(self, handle: ProcessHandle) -> None:
        """Stop the process and every process it started. Idempotent.

        Returns once they have all exited; the state is then ``"terminated"``
        unless the process had already completed.
        """
        ...
