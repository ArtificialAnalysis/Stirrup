"""Execution environments: where commands run and files live.

``ExecEnv`` is the protocol. ``LocalExecEnv`` is importable from here;
``DockerExecEnv`` and ``E2BExecEnv`` need their extras and are imported from
``stirrup.exec_env.docker`` and ``stirrup.exec_env.e2b``.
"""

from stirrup.exec_env.base import (
    DEFAULT_COMMAND_TIMEOUT,
    CommandResult,
    ExecEnv,
    OutputSourceRoot,
    SavedFile,
    SaveOutputFilesResult,
    UploadedFile,
    UploadFilesResult,
)
from stirrup.exec_env.local import LocalExecEnv
from stirrup.exec_env.process import (
    ProcessExecEnv,
    ProcessHandle,
    ProcessOperationError,
    ProcessOutput,
    ProcessState,
    ProcessStatus,
)
from stirrup.exec_env.transfer import save_output_files, upload_files

__all__ = [
    "DEFAULT_COMMAND_TIMEOUT",
    "CommandResult",
    "ExecEnv",
    "LocalExecEnv",
    "OutputSourceRoot",
    "ProcessExecEnv",
    "ProcessHandle",
    "ProcessOperationError",
    "ProcessOutput",
    "ProcessState",
    "ProcessStatus",
    "SaveOutputFilesResult",
    "SavedFile",
    "UploadFilesResult",
    "UploadedFile",
    "save_output_files",
    "upload_files",
]
