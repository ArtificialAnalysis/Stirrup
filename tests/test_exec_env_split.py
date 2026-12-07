"""Tests for the ExecEnv / ShellToolProvider split."""

import json
import stat
from pathlib import Path
from typing import Self

import pytest

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core.agent import Agent, SubAgentParams
from stirrup.core.models import AssistantMessage, TextBlock, TokenUsage, Tool, ToolCall, ToolResult
from stirrup.exec_env import (
    CommandResult,
    ExecEnv,
    LocalExecEnv,
    ProcessRunner,
    ShellProcessRunner,
    get_process_runner,
    save_output_files,
    upload_files,
)
from stirrup.tools.finish import SIMPLE_FINISH_TOOL
from stirrup.tools.shell import CodeExecutionParams, ExecEnvToolProvider, ShellToolProvider
from tests.test_agent import UNVALIDATED_FINISH_TOOL, MockLLMClient


class _RecordingEnv(ExecEnv):
    """An isolated in-memory env that records lifecycle calls and commands."""

    def __init__(self) -> None:
        self.enters = 0
        self.exits = 0
        self.commands: list[str | list[str]] = []

    async def __aenter__(self) -> Self:
        self.enters += 1
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.exits += 1

    async def run_command(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,  # noqa: ARG002
        workdir: str | None = None,  # noqa: ARG002
    ) -> CommandResult:
        self.commands.append(cmd)
        return CommandResult(exit_code=0, stdout="ok", stderr="")

    async def read_file_bytes(self, path: str) -> bytes:
        raise FileNotFoundError(path)

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        pass

    async def file_exists(self, path: str) -> bool:  # noqa: ARG002
        return False

    async def is_directory(self, path: str) -> bool:  # noqa: ARG002
        return False

    async def list_files(self, path: str) -> list[str]:  # noqa: ARG002
        return []


def _finish_message() -> AssistantMessage:
    return AssistantMessage(
        blocks=[
            TextBlock(text="Done"),
            ToolCall(
                name=DEFAULT_FINISH_TOOL_NAME,
                arguments=json.dumps({"reason": "done", "paths": []}),
                tool_call_id="call_finish",
            ),
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )


class TestExecEnvProtocol:
    def test_protocol_defaults(self) -> None:
        env = _RecordingEnv()
        assert isinstance(env, ExecEnv)
        assert env.isolated
        assert env.host_path("x") is None
        assert env.output_source_roots() == ()

    def test_process_runner_defaults_to_shell(self) -> None:
        env = _RecordingEnv()
        assert env.process_runner() is None
        assert LocalExecEnv().process_runner() is None
        runner = get_process_runner(env)
        assert isinstance(runner, ShellProcessRunner)
        assert isinstance(runner, ProcessRunner)
        assert runner.exec_env is env

    def test_native_process_runner_is_preferred(self) -> None:
        native = ShellProcessRunner(_RecordingEnv())

        class _NativeEnv(_RecordingEnv):
            def process_runner(self) -> ProcessRunner:
                return native

        assert get_process_runner(_NativeEnv()) is native

    def test_local_env_is_not_isolated(self) -> None:
        assert not LocalExecEnv().isolated

    async def test_local_run_command_argv_runs_without_shell(self) -> None:
        async with LocalExecEnv() as env:
            result = await env.run_command(["echo", "$HOME;", "x"])
        assert result.stdout == "$HOME; x\n"

    async def test_local_run_command_workdir(self) -> None:
        async with LocalExecEnv() as env:
            await env.write_file_bytes("sub/f.txt", b"")
            result = await env.run_command("ls", workdir="sub")
            with pytest.raises(ValueError, match="outside execution environment"):
                await env.run_command("ls", workdir="../..")
        assert result.stdout == "f.txt\n"

    async def test_host_backed_transfers_keep_modes(self, tmp_path: Path) -> None:
        script = tmp_path / "src" / "run.sh"
        script.parent.mkdir()
        script.write_text("echo hi")
        script.chmod(0o755)
        async with LocalExecEnv() as env:
            uploaded = await upload_files(env, script.parent)
            assert [f.dest_path for f in uploaded.uploaded] == ["src/run.sh"]
            assert (await env.run_command("./src/run.sh")).stdout == "hi\n"
            saved = await save_output_files(env, ["src/run.sh"], tmp_path / "out")
        assert saved.failed == {}
        assert stat.S_IMODE((tmp_path / "out" / "src" / "run.sh").stat().st_mode) == 0o755


class TestShellToolProvider:
    async def test_owns_env_lifecycle(self) -> None:
        env = _RecordingEnv()
        provider = ShellToolProvider(env)
        assert isinstance(provider, ExecEnvToolProvider)
        async with provider as tool:
            assert isinstance(tool, Tool)
            assert env.enters == 1
        assert env.exits == 1

    async def test_bound_copy_borrows_env(self) -> None:
        owner_env, other_env = _RecordingEnv(), _RecordingEnv()
        provider = ShellToolProvider(owner_env, allowed_commands=[r"^echo"])
        bound = provider.bind(other_env)
        async with bound as tool:
            assert isinstance(tool, Tool)
            execution = tool.executor(CodeExecutionParams(cmd="echo hi"))
            assert not isinstance(execution, ToolResult)
            result = await execution
        assert isinstance(result, ToolResult)
        assert other_env.enters == other_env.exits == 0
        assert other_env.commands == [["echo", "hi"]]
        assert bound.exec_env is other_env
        assert provider.exec_env is owner_env

    async def test_absolute_path_guard_follows_isolation(self) -> None:
        isolated = ShellToolProvider(_RecordingEnv())
        assert (await isolated.run_command("cat /etc/hosts")).error_kind is None

        local = ShellToolProvider(LocalExecEnv())
        assert (await local.run_command("cat /etc/hosts")).error_kind == "absolute_path_detected"

        forced = ShellToolProvider(_RecordingEnv(), guard_absolute_paths=True)
        assert (await forced.run_command("cat /etc/hosts")).error_kind == "absolute_path_detected"

    async def test_allowlist_rejects_shell_syntax(self) -> None:
        env = _RecordingEnv()
        provider = ShellToolProvider(env, allowed_commands=[r"^echo"])
        result = await provider.run_command("echo hi; rm -rf .")
        assert result.error_kind == "command_not_allowed"
        assert env.commands == []


class _TwoToolShell(ShellToolProvider):
    """Stands in for a provider that exposes more than code_exec (e.g. a background shell)."""

    async def __aenter__(self) -> list[Tool]:  # ty: ignore[invalid-method-override]
        code_exec = await super().__aenter__()
        process_control = self.get_code_exec_tool(name="process_control")
        return [code_exec, process_control]


class TestSubagentSharing:
    async def _run_shared_subagent(self, subagent_tools: list) -> tuple[set[str], _RecordingEnv]:
        env = _RecordingEnv()
        subagent_client = MockLLMClient([_finish_message()])
        subagent = Agent(
            client=subagent_client,
            name="shared-worker",
            tools=subagent_tools,
            finish_tool=UNVALIDATED_FINISH_TOOL,
            share_parent_exec_env=True,
        )
        subagent_tool = subagent.to_tool()
        parent = Agent(
            client=MockLLMClient([]),
            name="parent",
            tools=[_TwoToolShell(env), subagent_tool],
            finish_tool=SIMPLE_FINISH_TOOL,
        )
        async with parent.session():
            execution = subagent_tool.executor(SubAgentParams(task="work", input_files=[]))
            assert not isinstance(execution, ToolResult)
            await execution
            assert env.enters == 1
            assert env.exits == 0
        assert env.exits == 1
        return set(subagent_client.tools_seen[0]), env

    async def test_subagent_without_provider_inherits_parents_tools(self) -> None:
        tools, _ = await self._run_shared_subagent([])
        assert {"code_exec", "process_control"} <= tools

    async def test_subagent_with_own_provider_keeps_its_tool_style(self) -> None:
        tools, _ = await self._run_shared_subagent([ShellToolProvider(_RecordingEnv())])
        assert "code_exec" in tools
        assert "process_control" not in tools
