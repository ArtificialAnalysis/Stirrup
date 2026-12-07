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
    ProcessHandle,
    ProcessOutput,
    ProcessRunner,
    ProcessState,
    ShellProcessRunner,
    get_process_runner,
    save_output_files,
    upload_files,
)
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider
from stirrup.tools.finish import SIMPLE_FINISH_TOOL
from stirrup.tools.shell import CodeExecutionParams, ExecEnvToolProvider, ShellToolProvider
from tests.test_agent import UNVALIDATED_FINISH_TOOL, MockLLMClient


class _RecordingEnv(ExecEnv):
    """An isolated in-memory env that records lifecycle calls and commands."""

    def __init__(self) -> None:
        self.enters = 0
        self.exits = 0
        self.commands: list[str | list[str]] = []
        self.timeouts: list[float | None] = []

    async def __aenter__(self) -> Self:
        self.enters += 1
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.exits += 1

    async def run_command(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,  # noqa: ARG002
    ) -> CommandResult:
        self.commands.append(cmd)
        self.timeouts.append(timeout)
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
        with pytest.raises(NotImplementedError, match="native runner"):
            get_process_runner(env)
        with pytest.raises(NotImplementedError):
            ShellProcessRunner(env)

    def test_native_process_runner_is_preferred(self) -> None:
        native = _FakeRunner()
        assert isinstance(native, ProcessRunner)

        class _NativeEnv(_RecordingEnv):
            def process_runner(self) -> ProcessRunner:
                return native

        assert get_process_runner(_NativeEnv()) is native

    def test_local_env_is_not_isolated(self) -> None:
        assert not LocalExecEnv().isolated

    async def test_isolated_defaults_to_false_for_host_backed_envs(self, tmp_path: Path) -> None:
        class _HostBacked(_RecordingEnv):
            def host_path(self, path: str) -> Path:
                return tmp_path / path

        class _Broken(_RecordingEnv):
            def host_path(self, path: str) -> Path:  # noqa: ARG002
                raise RuntimeError("not started")

        assert not _HostBacked().isolated
        assert not _Broken().isolated
        assert _RecordingEnv().isolated
        assert ShellToolProvider(_HostBacked())._guards_absolute_paths()  # noqa: SLF001

    def test_docker_env_is_isolated(self) -> None:
        pytest.importorskip("docker")
        from stirrup.exec_env.docker import DockerExecEnv

        assert DockerExecEnv.from_image("python:3.12-slim").isolated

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


def _skills_tree(root: Path) -> Path:
    skills = root / "skills"
    (skills / "pdf").mkdir(parents=True)
    (skills / "pdf" / "SKILL.md").write_text("pdf")
    (skills / "top.txt").write_text("top")
    return skills


class TestTransfers:
    async def test_dest_dir_layout_matches_between_host_and_cross_env_paths(self, tmp_path: Path) -> None:
        skills = _skills_tree(tmp_path)
        async with LocalExecEnv() as parent, LocalExecEnv() as child, LocalExecEnv() as direct:
            await upload_files(parent, skills)
            host = await upload_files(direct, skills, dest_dir="skills")
            cross = await upload_files(child, "skills", source=parent, dest_dir="skills")
            for env in (direct, child):
                assert await env.file_exists("skills/pdf/SKILL.md")
                assert await env.file_exists("skills/top.txt")
                assert not await env.is_directory("skills/skills")
        assert sorted(f.dest_path for f in host.uploaded) == ["skills/pdf/SKILL.md", "skills/top.txt"]
        assert sorted(f.dest_path for f in cross.uploaded) == ["skills/pdf/SKILL.md", "skills/top.txt"]

    async def test_cross_env_upload_keeps_directory_name_and_reports_missing(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        (data / "sub").mkdir(parents=True)
        (data / "a.txt").write_text("a")
        (data / "sub" / "b.txt").write_text("b")
        async with LocalExecEnv() as parent, LocalExecEnv() as child:
            await upload_files(parent, data)
            result = await upload_files(child, "data", "missing.txt", source=parent)
            assert await child.read_file_bytes("data/sub/b.txt") == b"b"
        assert sorted(f.dest_path for f in result.uploaded) == ["data/a.txt", "data/sub/b.txt"]
        assert list(result.failed) == ["missing.txt"]

    async def test_save_prepares_once_and_records_unexpected_errors(self, tmp_path: Path) -> None:
        class _Flaky(LocalExecEnv):
            def __init__(self) -> None:
                super().__init__()
                self.prepared: list[list[str]] = []

            async def prepare_output_sources(self, source_paths: list[str]) -> None:
                self.prepared.append(source_paths)

            async def resolve_output_source(self, source_path: str) -> str:
                if source_path == "locked.txt":
                    raise PermissionError("Permission denied")
                return await super().resolve_output_source(source_path)

        async with _Flaky() as env:
            for name in ("a.txt", "locked.txt", "b.txt"):
                await env.write_file_bytes(name, b"x")
            result = await save_output_files(env, ["a.txt", "locked.txt", "b.txt", "a.txt"], tmp_path / "out")
        assert env.prepared == [["a.txt", "locked.txt", "b.txt"]]
        assert sorted(f.source_path for f in result.saved) == ["a.txt", "b.txt"]
        assert "Permission denied" in result.failed["locked.txt"]


class _FakeRunner(ProcessRunner):
    async def start(self, cmd: str, *, workdir: str | None = None) -> ProcessHandle:
        raise NotImplementedError

    async def state(self, handle: ProcessHandle) -> ProcessState:
        raise NotImplementedError

    async def read_output(self, handle: ProcessHandle, *, since: int) -> ProcessOutput:
        raise NotImplementedError

    async def terminate(self, handle: ProcessHandle) -> None:
        raise NotImplementedError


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

    async def test_timeout_is_forwarded(self) -> None:
        env = _RecordingEnv()
        await ShellToolProvider(env, timeout=7).run_command("ls")
        await ShellToolProvider(env, timeout=7).run_command("ls", timeout=2)
        await ShellToolProvider(env).run_command("ls")
        assert env.timeouts == [7, 2, None]

    def test_agent_warns_only_for_envs_that_are_not_isolated(self) -> None:
        def warnings_for(env: ExecEnv) -> list[str]:
            agent = Agent(client=MockLLMClient([]), name="a", tools=[ShellToolProvider(env)])
            return [w for w in agent._collect_warnings() if "local filesystem" in w]  # noqa: SLF001

        assert len(warnings_for(LocalExecEnv())) == 1
        assert warnings_for(_RecordingEnv()) == []

    def test_legacy_shim_forwards_writes_to_the_env(self) -> None:
        with pytest.warns(DeprecationWarning):
            provider = LocalCodeExecToolProvider()
        provider._default_timeout = 1  # noqa: SLF001
        provider._timeout = 5  # noqa: SLF001
        assert provider.exec_env._default_timeout == 1  # noqa: SLF001  # ty: ignore[unresolved-attribute]
        assert "_default_timeout" not in vars(provider)
        assert vars(provider)["_timeout"] == 5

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


def _code_exec_message(cmd: str, call_id: str) -> AssistantMessage:
    return AssistantMessage(
        blocks=[ToolCall(name="code_exec", arguments=json.dumps({"cmd": cmd}), tool_call_id=call_id)],
        token_usage=TokenUsage(input=10, answer=5),
    )


class TestSubagentSharing:
    async def _run_shared_subagent(
        self,
        subagent_tools: list,
        *,
        parent_allowed: list[str] | None = None,
        subagent_turns: list[AssistantMessage] | None = None,
    ) -> tuple[set[str], _RecordingEnv]:
        env = _RecordingEnv()
        subagent_client = MockLLMClient([*(subagent_turns or []), _finish_message()])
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
            tools=[_TwoToolShell(env, allowed_commands=parent_allowed), subagent_tool],
            finish_tool=SIMPLE_FINISH_TOOL,
        )
        async with parent.session():
            execution = subagent_tool.executor(SubAgentParams(task="work", input_files=[]))
            assert not isinstance(execution, ToolResult)
            await execution
            assert env.enters == 1
            assert env.exits == 0
        assert env.exits == 1
        return set(subagent_client.tools_seen[0]) if subagent_client.tools_seen else set(), env

    async def test_subagent_without_provider_inherits_parents_tools(self) -> None:
        tools, _ = await self._run_shared_subagent([])
        assert {"code_exec", "process_control"} <= tools

    async def test_subagent_with_own_provider_keeps_its_tool_style(self) -> None:
        tools, _ = await self._run_shared_subagent([ShellToolProvider(_RecordingEnv())])
        assert "code_exec" in tools
        assert "process_control" not in tools

    async def test_subagent_runs_in_parent_env_with_its_own_stricter_allowlist(self) -> None:
        own_env = _RecordingEnv()
        _, env = await self._run_shared_subagent(
            [ShellToolProvider(own_env, allowed_commands=[r"^echo"])],
            parent_allowed=[r"^echo", r"^ls"],
            subagent_turns=[_code_exec_message("ls", "call_ls"), _code_exec_message("echo hi", "call_echo")],
        )
        assert own_env.enters == own_env.exits == 0
        assert own_env.commands == []
        assert env.commands == [["echo", "hi"]]

    @pytest.mark.parametrize("child_allowed", [None, [r"^echo", r"^rm"]])
    async def test_subagent_cannot_loosen_parents_allowlist(self, child_allowed: list[str] | None) -> None:
        env, own_env = _RecordingEnv(), _RecordingEnv()
        subagent = Agent(
            client=MockLLMClient([_finish_message()]),
            name="shared-worker",
            tools=[ShellToolProvider(own_env, allowed_commands=child_allowed)],
            finish_tool=UNVALIDATED_FINISH_TOOL,
            share_parent_exec_env=True,
        )
        subagent_tool = subagent.to_tool()
        parent = Agent(
            client=MockLLMClient([]),
            name="parent",
            tools=[ShellToolProvider(env, allowed_commands=[r"^echo"]), subagent_tool],
            finish_tool=SIMPLE_FINISH_TOOL,
        )
        async with parent.session():
            execution = subagent_tool.executor(SubAgentParams(task="work", input_files=[]))
            assert not isinstance(execution, ToolResult)
            result = await execution
        assert isinstance(result, ToolResult)
        assert not result.success
        assert "allows more commands than the parent's" in str(result.content)
        assert own_env.enters == 0
        assert env.commands == []
