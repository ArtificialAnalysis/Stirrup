"""Deprecated code execution providers; see ``stirrup.exec_env`` and ``stirrup.tools.shell``.

The ``*CodeExecToolProvider`` classes are kept as thin shims over
``ShellToolProvider(<ExecEnv>)``:

- LocalCodeExecToolProvider -> ShellToolProvider(LocalExecEnv())
- DockerCodeExecToolProvider -> ShellToolProvider(DockerExecEnv.from_image(...)), from ``.docker``
- E2BCodeExecToolProvider -> ShellToolProvider(E2BExecEnv(...)), from ``.e2b``
"""

from .base import (
    SHELL_TIMEOUT,
    CodeExecToolProvider,
    CodeExecutionParams,
    CommandResult,
    OutputSourceRoot,
    SavedFile,
    SaveOutputFilesResult,
    UploadedFile,
    UploadFilesResult,
    format_result,
)
from .local import LocalCodeExecToolProvider

__all__ = [
    "SHELL_TIMEOUT",
    "CodeExecToolProvider",
    "CodeExecutionParams",
    "CommandResult",
    "LocalCodeExecToolProvider",
    "OutputSourceRoot",
    "SaveOutputFilesResult",
    "SavedFile",
    "UploadFilesResult",
    "UploadedFile",
    "format_result",
]
