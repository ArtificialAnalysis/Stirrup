"""Deprecated: use ``ShellToolProvider(LocalExecEnv(...))``."""

from pathlib import Path

from stirrup.exec_env.local import LocalExecEnv
from stirrup.tools.shell import LOCAL_CODE_EXEC_DESCRIPTION

from .base import SHELL_TIMEOUT, LegacyCodeExecToolProvider


class LocalCodeExecToolProvider(LegacyCodeExecToolProvider):
    """Deprecated: ``ShellToolProvider(LocalExecEnv(...))``."""

    def __init__(
        self,
        *,
        allowed_commands: list[str] | None = None,
        temp_base_dir: Path | str | None = None,
        description: str | None = None,
        shell_timeout: float = SHELL_TIMEOUT,
    ) -> None:
        super().__init__(
            LocalExecEnv(temp_base_dir=temp_base_dir, default_timeout=shell_timeout),
            allowed_commands=allowed_commands,
            description=description or LOCAL_CODE_EXEC_DESCRIPTION,
        )
