"""Shell tools over an ExecEnv: the layer that talks to Stirrup.

``ShellToolProvider`` turns an ``ExecEnv`` into the blocking ``code_exec`` tool.
Model-facing policy lives here, not in the environment: the command allowlist,
the absolute-path guard for non-isolated environments, the timeout the model
gets, and the XML result format.

``ExecEnvToolProvider`` is the protocol the Agent uses to find a provider's
environment, and to share it with a subagent.
"""

import copy
import logging
import re
import shlex
from abc import abstractmethod
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, Field

from stirrup.core.models import Tool, ToolProvider, ToolResult, ToolUseCountMetadata
from stirrup.exec_env.base import CommandResult, ExecEnv
from stirrup.utils.text import truncate_msg

logger = logging.getLogger(__name__)

LOCAL_CODE_EXEC_DESCRIPTION = (
    "Execute a shell command in the execution environment. Returns exit code, stdout, and stderr as XML. "
    "Use `uv` to manage packages."
)
"""The code_exec description ``default_tools()`` uses with ``LocalExecEnv``."""

MAX_LENGTH_SHELL_STDOUT = 20_000
MAX_LENGTH_SHELL_STDERR = 20_000


# Reason a command is rejected by the allowlist; each key maps to advice below.
RejectionReason = Literal["empty_command", "no_pattern_match", "shell_syntax", "shell_assignment"]

# Shell operator characters: separators, pipes, redirects, subshell parens,
# backticks, and newline. Appearing unquoted, they mean the command expects a
# shell — but allowlisted commands run without one, so we reject rather than
# pass the operator through as a do-nothing literal argument.
_SHELL_PUNCTUATION = ";<>|&()`\n"

# Advice shown to the model for each rejection reason.
_COMMAND_NOT_ALLOWED_ADVICE: dict[RejectionReason, str] = {
    "empty_command": "The command is empty.",
    "no_pattern_match": (
        "The command does not match any allowlist pattern. Patterns are matched "
        "against the parsed command, so quoting does not affect matching."
    ),
    "shell_syntax": (
        "Allowlisted commands run without a shell. Shell syntax such as ;, &&, |, "
        "redirects, $(...), backticks, or multiple lines is not supported. Run one "
        "command with literal arguments, and quote any argument that is itself an "
        "operator character (e.g. -exec ... ';')."
    ),
    "shell_assignment": (
        "Assignment prefixes such as NAME=value are not supported. Run the command without the leading assignment."
    ),
}


def _contains_unquoted_shell_operator(cmd: str) -> bool:
    """Return whether cmd contains shell punctuation outside quotes or escapes.

    ``shlex.split`` validates and parses the command, but its result no longer
    records which characters were quoted. This scan keeps only that missing
    source-level fact; it does not try to parse or execute shell syntax.
    """
    quote: str | None = None
    escaped = False

    for char in cmd:
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif char in {"'", '"'}:
            if quote is None:
                quote = char
            elif char == quote:
                quote = None
        elif quote is None and char in _SHELL_PUNCTUATION:
            return True

    return False


class CodeExecutionParams(BaseModel):
    """Shell command to execute in the execution environment."""

    cmd: Annotated[
        str,
        Field(
            description=(
                "Shell command to execute (bash syntax). "
                "IMPORTANT: Use only relative paths. Do not use absolute paths "
                "(starting with / or ~) or reference directories outside the working directory."
            )
        ),
    ]


def format_result(result: CommandResult) -> ToolResult[ToolUseCountMetadata]:
    """Format a CommandResult as XML ToolResult (shared by all backends)."""
    if result.error_kind:
        # Error case
        content = (
            f"<shell_results>"
            f"\n<error_kind>{result.error_kind}</error_kind>"
            f"\n<details>{truncate_msg(result.stderr, MAX_LENGTH_SHELL_STDERR)}</details>"
        )
        if result.advice:
            content += f"\n<advice>{result.advice}</advice>"
        content += "\n</shell_results>"
    else:
        # Success case
        content = (
            f"<shell_results>"
            f"\n<exit_code>{result.exit_code}</exit_code>"
            f"\n<stdout>{truncate_msg(result.stdout, MAX_LENGTH_SHELL_STDOUT)}</stdout>"
            f"\n<stderr>{truncate_msg(result.stderr, MAX_LENGTH_SHELL_STDERR)}</stderr>"
            f"\n</shell_results>"
        )
    return ToolResult(content=content, metadata=ToolUseCountMetadata())


@runtime_checkable
class ExecEnvToolProvider(Protocol):
    """A tool provider whose tools act on one ExecEnv.

    The provider owns its environment: entering the provider enters the
    environment, and exiting it exits the environment. ``bind`` returns a copy
    that borrows another, already-entered environment instead, which is how a
    subagent shares its parent's environment.

    An Agent allows one ExecEnvToolProvider, and exposes its environment to
    other tools (view_image, finish) and to file transfer.
    """

    @property
    @abstractmethod
    def exec_env(self) -> ExecEnv:
        """The environment this provider's tools act on."""
        ...

    @abstractmethod
    def bind(self, exec_env: ExecEnv) -> Self:
        """Return a copy with the same configuration that borrows ``exec_env``.

        The copy does not enter or exit ``exec_env``; its owner does. A provider
        that keeps mutable per-instance state (such as a table of running
        processes) must give the copy its own, not share it through a shallow copy.
        """
        ...

    @property
    def allowed_commands(self) -> tuple[str, ...] | None:
        """The regex patterns every command must match, or None for no allowlist.

        A sub-agent that shares its parent's environment may only bind its own
        provider if this is the parent's allowlist or a subset of it.
        """
        return None

    @abstractmethod
    async def __aenter__(self) -> Tool | list[Tool]:
        """Enter the environment if owned, and return the tools."""
        ...

    @abstractmethod
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Release the tools' resources, then exit the environment if owned."""
        ...


class ShellToolProvider(ToolProvider, ExecEnvToolProvider):
    """The blocking ``code_exec`` tool: run a command, wait for it, return exit code, stdout and stderr.

    With an allowlist, each command is parsed with shlex, matched against the
    patterns, and run without a shell: arguments are passed literally, and
    shell syntax such as pipes, redirects and expansions is rejected. Without
    an allowlist, commands run through bash.

    Usage:
        agent = Agent(
            client=client,
            name="assistant",
            tools=[ShellToolProvider(DockerExecEnv.from_image("python:3.12-slim"))],
        )

    Standalone:
        async with ShellToolProvider(LocalExecEnv()) as tool:
            ...
    """

    def __init__(
        self,
        exec_env: ExecEnv,
        *,
        allowed_commands: list[str] | None = None,
        timeout: float | None = None,
        guard_absolute_paths: bool | None = None,
        name: str = "code_exec",
        description: str | None = None,
    ) -> None:
        """Configure the tool.

        Args:
            exec_env: Environment to run commands in. Entered and exited with this provider.
            allowed_commands: Optional regex patterns, matched from the start of
                the parsed command. When set, commands run without a shell and
                shell syntax is rejected. When None, commands run through bash.
            timeout: Per-command timeout in seconds. None uses the environment's default.
            guard_absolute_paths: Reject commands that reference absolute host
                paths. None turns it on when the environment is not isolated.
            name: Tool name.
            description: Tool description. None uses a generic one.
        """
        self._exec_env = exec_env
        self._owns_env = True
        self._allowed_commands = allowed_commands
        self._compiled_allowed: list[re.Pattern[str]] | None = (
            [re.compile(p) for p in allowed_commands] if allowed_commands is not None else None
        )
        self._timeout = timeout
        self._guard_absolute_paths = guard_absolute_paths
        self._name = name
        self._description = (
            description
            or "Execute a shell command in the execution environment. Returns exit code, stdout, and stderr as XML."
        )

    @property
    def exec_env(self) -> ExecEnv:
        """The environment commands run in."""
        return self._exec_env

    @property
    def allowed_commands(self) -> tuple[str, ...] | None:
        """The allowlist patterns, or None when commands run through bash unrestricted."""
        return tuple(self._allowed_commands) if self._allowed_commands is not None else None

    def bind(self, exec_env: ExecEnv) -> Self:
        """Return a copy that runs in ``exec_env`` without entering or exiting it."""
        bound = copy.copy(self)
        bound._exec_env = exec_env  # noqa: SLF001
        bound._owns_env = False  # noqa: SLF001
        return bound

    async def __aenter__(self) -> Tool[CodeExecutionParams, ToolUseCountMetadata]:
        """Enter the environment if owned, and return the code_exec tool."""
        if self._owns_env:
            await self._exec_env.__aenter__()
        return self.get_code_exec_tool()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Exit the environment if owned."""
        if self._owns_env:
            await self._exec_env.__aexit__(exc_type, exc_val, exc_tb)

    def _guards_absolute_paths(self) -> bool:
        if self._guard_absolute_paths is not None:
            return self._guard_absolute_paths
        return not self._exec_env.isolated

    def _prepare_command(self, cmd: str) -> tuple[list[str] | None, CommandResult | None]:
        """Check cmd against the allowlist and parse it for execution.

        Returns ``(argv, rejection)``, where at most one side is set:

        - ``(None, None)``: no allowlist configured. Run ``cmd`` through a
          shell as usual.
        - ``(None, rejection)``: the command was rejected. Return the rejection.
        - ``(argv, None)``: the command is allowed. Execute ``argv`` directly,
          with no shell involved.

        Patterns are matched against ``shlex.join(argv)`` — the canonical form
        of what will actually run — so quoting tricks cannot make a pattern see
        a different command than the one executed.
        """
        if self._compiled_allowed is None:
            return None, None
        try:
            argv = shlex.split(cmd)
        except ValueError:
            return None, self._rejection(cmd, "shell_syntax")
        if not argv:
            return None, self._rejection(cmd, "empty_command")
        if _contains_unquoted_shell_operator(cmd):
            return None, self._rejection(cmd, "shell_syntax")
        if "=" in argv[0]:
            return None, self._rejection(cmd, "shell_assignment")
        canonical = shlex.join(argv)
        if not any(p.match(canonical) for p in self._compiled_allowed):
            return None, self._rejection(cmd, "no_pattern_match")
        return argv, None

    def _rejection(self, cmd: str, reason: RejectionReason) -> CommandResult:
        """Build the CommandResult for an allowlist rejection."""
        logger.debug("command rejected (%s): %r", reason, cmd)
        return CommandResult(
            exit_code=1,
            stdout="",
            stderr=f"Command not allowed: '{cmd}'",
            error_kind="command_not_allowed",
            advice=_COMMAND_NOT_ALLOWED_ADVICE[reason],
        )

    def _check_absolute_paths(self, argv: list[str] | None, cmd: str) -> CommandResult | None:
        """Check if a command references absolute paths that escape the temp directory.

        Args:
            argv: Parsed arguments when an allowlist is configured, else None.
            cmd: Raw command, run through Bash when there is no allowlist.

        Returns:
            CommandResult with error if absolute paths detected, None otherwise.

        Note:
            On by default only for environments that are not isolated, since
            absolute paths are harmless inside a sandbox.
        """
        # argv is what actually runs, so the patterns must see it rather than
        # the raw string: quoting inside a path (``/et''c/passwd``) survives in
        # the string but not in the parsed argument. Home-directory spellings
        # are only expanded by Bash, so they are checked on that path alone.
        absolute_patterns = [
            r"/(?:home|Users|tmp|var|etc)/",  # /home/, /Users/, /tmp/, etc.
        ]
        if argv is None:
            absolute_patterns += [
                r"~/",  # ~/path - home directory shortcut
                r"\$HOME/",  # $HOME/path
                r"\$\{HOME\}/",  # ${HOME}/path
            ]
        for target in argv if argv is not None else [cmd]:
            if any(re.search(pattern, target) for pattern in absolute_patterns):
                return CommandResult(
                    exit_code=1,
                    stdout="",
                    stderr=(
                        "Command appears to use absolute paths which could write outside "
                        "the execution environment. Use relative paths instead."
                    ),
                    error_kind="absolute_path_detected",
                    advice=(
                        "Use relative paths (e.g., './output.txt' instead of '~/output.txt'). "
                        "For full filesystem access, use a sandboxed environment such as DockerExecEnv or E2BExecEnv."
                    ),
                )
        return None

    async def run_command(self, cmd: str, *, timeout: float | None = None) -> CommandResult:
        """Apply this provider's policy to ``cmd``, then run it in the environment.

        This is what the code_exec tool runs. The allowlist and the
        absolute-path guard apply; a rejected command returns its rejection
        without running.

        Args:
            cmd: Command as the model wrote it.
            timeout: Timeout in seconds. None uses this provider's timeout, then
                the environment's default.
        """
        argv, rejection = self._prepare_command(cmd)
        if rejection is not None:
            return rejection
        if self._guards_absolute_paths():
            absolute_path_error = self._check_absolute_paths(argv, cmd)
            if absolute_path_error is not None:
                return absolute_path_error
        return await self._exec_env.run_command(
            argv if argv is not None else cmd,
            timeout=timeout if timeout is not None else self._timeout,
        )

    def get_code_exec_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Tool[CodeExecutionParams, ToolUseCountMetadata]:
        """Build the code_exec tool.

        Args:
            name: Tool name. None uses the provider's name.
            description: Tool description. None uses the provider's description.
        """

        async def executor(params: CodeExecutionParams) -> ToolResult[ToolUseCountMetadata]:
            return format_result(await self.run_command(params.cmd))

        return Tool[CodeExecutionParams, ToolUseCountMetadata](
            name=name or self._name,
            description=description or self._description,
            parameters=CodeExecutionParams,
            executor=executor,
        )
