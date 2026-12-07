"""Deprecated compatibility layer for the pre-split code execution API.

``CodeExecToolProvider`` used to be both the execution environment and the
tool. It is now two layers:

- ``stirrup.exec_env``: ``ExecEnv`` and ``LocalExecEnv`` / ``DockerExecEnv`` / ``E2BExecEnv``.
- ``stirrup.tools.shell``: ``ShellToolProvider(exec_env)``, the ``code_exec`` tool.

The ``*CodeExecToolProvider`` classes here are thin ``ShellToolProvider``
subclasses that build their environment from the old constructor arguments and
keep the old environment methods. They will be removed in a future release.
"""

import warnings
from pathlib import Path
from typing import Any

from stirrup.core.models import ImageContentBlock, Tool, ToolUseCountMetadata
from stirrup.exec_env import transfer
from stirrup.exec_env.base import DEFAULT_COMMAND_TIMEOUT as SHELL_TIMEOUT
from stirrup.exec_env.base import (
    CommandResult,
    ExecEnv,
    OutputSourceRoot,
    SavedFile,
    SaveOutputFilesResult,
    UploadedFile,
    UploadFilesResult,
    _atomic_copy,
    _atomic_write_bytes,
    _host_output_destination_identity,
    _is_case_sensitive_filesystem,
    _relative_to_canonical_host_root,
    _reserve_output_destination,
    _safe_output_relative_path,
    _save_host_output_files,
)
from stirrup.tools.shell import (
    MAX_LENGTH_SHELL_STDERR,
    MAX_LENGTH_SHELL_STDOUT,
    CodeExecutionParams,
    ExecEnvToolProvider,
    RejectionReason,
    ShellToolProvider,
    _contains_unquoted_shell_operator,
    format_result,
)
from stirrup.tools.view_image import ViewImageParams, read_image, view_image_tool

CodeExecToolProvider = ExecEnvToolProvider
"""Kept so imports still work. Subclasses of the old class no longer instantiate: custom
backends must implement ``stirrup.exec_env.ExecEnv`` instead."""


def _as_exec_env(env: "ExecEnv | ExecEnvToolProvider | None") -> ExecEnv | None:
    return env.exec_env if isinstance(env, ExecEnvToolProvider) else env


class LegacyCodeExecToolProvider(ShellToolProvider):
    """Base of the deprecated ``*CodeExecToolProvider`` shims.

    A ``ShellToolProvider`` that also exposes the old environment methods.
    ``run_command`` applies the tool's policy (allowlist, absolute-path guard),
    as the old providers did. Other attributes fall through to the environment.
    """

    def __init__(self, exec_env: ExecEnv, **kwargs: Any) -> None:  # noqa: ANN401
        warnings.warn(
            f"{type(self).__name__} is deprecated; use ShellToolProvider({type(exec_env).__name__}(...)) "
            "from stirrup.tools.shell and stirrup.exec_env.",
            DeprecationWarning,
            stacklevel=3,
        )
        super().__init__(exec_env, **kwargs)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        exec_env = self.__dict__.get("_exec_env")
        if exec_env is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(exec_env, name)

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: ANN401
        # Writes go where reads come from: an attribute that only the environment
        # has (such as ``_client`` on Docker) is set on the environment, so code
        # written against the old providers still reaches it.
        exec_env = self.__dict__.get("_exec_env")
        if (
            exec_env is not None
            and name not in self.__dict__
            and not hasattr(type(self), name)
            and hasattr(exec_env, name)
        ):
            setattr(exec_env, name, value)
            return
        super().__setattr__(name, value)

    @property
    def temp_dir(self) -> Path | None:
        """The environment's host directory, if any."""
        return getattr(self._exec_env, "temp_dir", None)

    @property
    def _shell_timeout(self) -> float:
        return self._timeout if self._timeout is not None else self._exec_env._default_timeout  # noqa: SLF001  # ty: ignore[unresolved-attribute]

    async def read_file_bytes(self, path: str) -> bytes:
        return await self._exec_env.read_file_bytes(path)

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        await self._exec_env.write_file_bytes(path, content)

    async def file_exists(self, path: str) -> bool:
        return await self._exec_env.file_exists(path)

    async def is_directory(self, path: str) -> bool:
        return await self._exec_env.is_directory(path)

    async def list_files(self, path: str) -> list[str]:
        return await self._exec_env.list_files(path)

    def output_source_roots(self) -> tuple[OutputSourceRoot, ...]:
        return self._exec_env.output_source_roots()

    async def resolve_output_source(self, source_path: str) -> str:
        return await self._exec_env.resolve_output_source(source_path)

    async def output_destination_identity(self, destination: str, output_root: Path | str) -> str:
        return await self._exec_env.output_destination_identity(destination, output_root)

    async def save_output_files(
        self,
        paths: list[str],
        output_dir: Path | str,
        dest_env: "ExecEnv | ExecEnvToolProvider | None" = None,
    ) -> SaveOutputFilesResult:
        """Deprecated: use ``stirrup.exec_env.save_output_files``."""
        return await transfer.save_output_files(self._exec_env, paths, output_dir, dest=_as_exec_env(dest_env))

    async def upload_files(
        self,
        *paths: Path | str,
        source_env: "ExecEnv | ExecEnvToolProvider | None" = None,
        dest_dir: str | None = None,
    ) -> UploadFilesResult:
        """Deprecated: use ``stirrup.exec_env.upload_files``."""
        return await transfer.upload_files(self._exec_env, *paths, source=_as_exec_env(source_env), dest_dir=dest_dir)

    async def view_image(self, path: str) -> ImageContentBlock:
        """Deprecated: use ``stirrup.tools.view_image.read_image``."""
        return await read_image(self._exec_env, path)

    def get_view_image_tool(
        self,
        *,
        name: str = "view_image",
        description: str | None = None,
    ) -> Tool[ViewImageParams, ToolUseCountMetadata]:
        """Deprecated: use ``stirrup.tools.view_image.view_image_tool``."""
        return view_image_tool(self._exec_env, name=name, description=description)


__all__ = [
    "MAX_LENGTH_SHELL_STDERR",
    "MAX_LENGTH_SHELL_STDOUT",
    "SHELL_TIMEOUT",
    "CodeExecToolProvider",
    "CodeExecutionParams",
    "CommandResult",
    "LegacyCodeExecToolProvider",
    "OutputSourceRoot",
    "RejectionReason",
    "SaveOutputFilesResult",
    "SavedFile",
    "UploadFilesResult",
    "UploadedFile",
    "ViewImageParams",
    "_atomic_copy",
    "_atomic_write_bytes",
    "_contains_unquoted_shell_operator",
    "_host_output_destination_identity",
    "_is_case_sensitive_filesystem",
    "_relative_to_canonical_host_root",
    "_reserve_output_destination",
    "_safe_output_relative_path",
    "_save_host_output_files",
    "format_result",
]
