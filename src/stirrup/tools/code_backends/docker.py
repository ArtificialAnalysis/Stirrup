"""Deprecated: use ``ShellToolProvider(DockerExecEnv.from_image(...))``."""

from pathlib import Path
from typing import Self

from stirrup.exec_env.docker import DEFAULT_WORKING_DIR, DockerExecEnv

from .base import SHELL_TIMEOUT, LegacyCodeExecToolProvider

__all__ = ["DEFAULT_WORKING_DIR", "DockerCodeExecToolProvider"]


class DockerCodeExecToolProvider(LegacyCodeExecToolProvider):
    """Deprecated: ``ShellToolProvider(DockerExecEnv(...))``."""

    def __init__(
        self,
        source: str | Path,
        *,
        is_dockerfile: bool = False,
        dockerfile_context: Path | None = None,
        working_dir: str = DEFAULT_WORKING_DIR,
        allowed_commands: list[str] | None = None,
        temp_base_dir: Path | None = None,
        env_vars: list[str] | None = None,
        shell_timeout: float = SHELL_TIMEOUT,
    ) -> None:
        super().__init__(
            DockerExecEnv(
                source,
                is_dockerfile=is_dockerfile,
                dockerfile_context=dockerfile_context,
                working_dir=working_dir,
                temp_base_dir=temp_base_dir,
                env_vars=env_vars,
                default_timeout=shell_timeout,
            ),
            allowed_commands=allowed_commands,
        )

    @classmethod
    def from_image(
        cls,
        image: str,
        *,
        working_dir: str = DEFAULT_WORKING_DIR,
        allowed_commands: list[str] | None = None,
        temp_base_dir: Path | str | None = None,
        env_vars: list[str] | None = None,
        shell_timeout: float = SHELL_TIMEOUT,
    ) -> Self:
        """Deprecated: ``ShellToolProvider(DockerExecEnv.from_image(...))``."""
        return cls(
            image,
            working_dir=working_dir,
            allowed_commands=allowed_commands,
            temp_base_dir=Path(temp_base_dir) if temp_base_dir else None,
            env_vars=env_vars,
            shell_timeout=shell_timeout,
        )

    @classmethod
    def from_dockerfile(
        cls,
        dockerfile: Path | str,
        *,
        context: Path | str | None = None,
        working_dir: str = DEFAULT_WORKING_DIR,
        allowed_commands: list[str] | None = None,
        temp_base_dir: Path | str | None = None,
        env_vars: list[str] | None = None,
        shell_timeout: float = SHELL_TIMEOUT,
    ) -> Self:
        """Deprecated: ``ShellToolProvider(DockerExecEnv.from_dockerfile(...))``."""
        return cls(
            dockerfile,
            is_dockerfile=True,
            dockerfile_context=Path(context) if context else None,
            working_dir=working_dir,
            allowed_commands=allowed_commands,
            temp_base_dir=Path(temp_base_dir) if temp_base_dir else None,
            env_vars=env_vars,
            shell_timeout=shell_timeout,
        )
