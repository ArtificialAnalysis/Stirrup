"""Deprecated: use ``ShellToolProvider(E2BExecEnv(...))``."""

from contextlib import AbstractAsyncContextManager

from stirrup.constants import SANDBOX_REQUEST_TIMEOUT, SANDBOX_TIMEOUT
from stirrup.exec_env.e2b import E2B_WORKING_DIR, E2BExecEnv, _quote_argv_for_shell, make_create_gate

from .base import SHELL_TIMEOUT, LegacyCodeExecToolProvider

__all__ = ["E2B_WORKING_DIR", "E2BCodeExecToolProvider", "_quote_argv_for_shell", "make_create_gate"]


class E2BCodeExecToolProvider(LegacyCodeExecToolProvider):
    """Deprecated: ``ShellToolProvider(E2BExecEnv(...))``."""

    def __init__(
        self,
        *,
        timeout: int = SANDBOX_TIMEOUT,
        request_timeout: int = SANDBOX_REQUEST_TIMEOUT,
        template: str | None = None,
        allowed_commands: list[str] | None = None,
        create_gate: AbstractAsyncContextManager[object] | None = None,
        sandbox_kwargs: dict | None = None,
        shell_timeout: float = SHELL_TIMEOUT,
    ) -> None:
        super().__init__(
            E2BExecEnv(
                timeout=timeout,
                request_timeout=request_timeout,
                template=template,
                create_gate=create_gate,
                sandbox_kwargs=sandbox_kwargs,
                default_timeout=shell_timeout,
            ),
            allowed_commands=allowed_commands,
        )
