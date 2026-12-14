"""Tests for agent core functionality."""

import json
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image
from pydantic import BaseModel

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core.agent import Agent, SubAgentParams
from stirrup.core.cache import (
    CacheState,
    deserialize_messages,
)
from stirrup.core.exceptions import CompactionRequiredError, ContextOverflowError, OutputTokenLimitError
from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    EmptyParams,
    ImageContentBlock,
    LLMClient,
    ReasoningBlock,
    SignedReasoningBlock,
    SubAgentMetadata,
    SummaryMessage,
    SystemMessage,
    TextBlock,
    TokenUsage,
    Tool,
    ToolCall,
    ToolMessage,
    ToolResult,
    TurnWarningMessage,
    UserMessage,
    joined_text,
)
from stirrup.prompts import MESSAGE_SUMMARIZER
from stirrup.tools import default_tools
from stirrup.tools.finish import SIMPLE_FINISH_TOOL, FinishParams


class MockLLMClient(LLMClient):
    """Mock LLM client for testing. context_window_tokens matches max_tokens unless given."""

    def __init__(
        self,
        responses: Sequence[AssistantMessage | Exception],
        max_tokens: int = 100_000,
        context_window_tokens: int | None = None,
    ) -> None:
        self.responses = list(responses)
        self.call_count = 0
        self._context_window_tokens = max_tokens if context_window_tokens is None else context_window_tokens
        self.tools_seen: list[dict[str, Tool]] = []

    @property
    def model_slug(self) -> str:
        return "mock-model"

    @property
    def context_window_tokens(self) -> int:
        return self._context_window_tokens

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:  # noqa: ARG002
        self.tools_seen.append(tools)
        response = self.responses[self.call_count]
        self.call_count += 1
        if isinstance(response, Exception):
            raise response
        return response


async def _finish_without_file_validation(params: FinishParams) -> ToolResult[None]:
    return ToolResult(content=params.reason)


UNVALIDATED_FINISH_TOOL = Tool[FinishParams, None](
    name=DEFAULT_FINISH_TOOL_NAME,
    description="Finish without validating declared paths.",
    parameters=FinishParams,
    executor=_finish_without_file_validation,
)


class RecordingParams(BaseModel):
    label: str


def recording_tool(name: str, executions: list[str], *, success: bool = True) -> Tool[RecordingParams, None]:
    def record(params: RecordingParams) -> ToolResult:
        executions.append(params.label)
        return ToolResult(content=params.label, success=success)

    return Tool[RecordingParams, None](
        name=name,
        description="Record an execution label",
        parameters=RecordingParams,
        executor=record,
    )


def _sample_png_block() -> ImageContentBlock:
    img = Image.new("RGB", (1, 1), color=(255, 0, 0))
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return ImageContentBlock(data=buffer.getvalue())


async def test_agent_basic_finish() -> None:
    """Test agent completes successfully when finish tool is called."""
    # Create mock responses
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="I'll finish now"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Task completed successfully", "paths": []}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
            request_start_time=100.0,
            request_end_time=100.4,
        )
    ]

    # Create agent with mock client
    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    # Run agent with session context
    async with agent.session() as session:
        finish_params, message_history, run_metadata = await session.run(
            [
                SystemMessage(content="Test system message"),
                UserMessage(content="Test task"),
            ]
        )

    # Assertions
    assert finish_params is not None
    assert isinstance(finish_params, FinishParams)
    assert finish_params.reason == "Task completed successfully"
    assert isinstance(run_metadata, dict)
    # Agent's own token usage metadata should be present
    assert "token_usage" in run_metadata
    assert len(message_history) == 1  # One turn
    assert client.call_count == 1


async def test_output_limit_does_not_control_context_summarization() -> None:
    responses = [
        AssistantMessage(blocks=[TextBlock(text="Working")], token_usage=TokenUsage(input=700, answer=100)),
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": []}',
                    tool_call_id="finish",
                ),
            ],
            token_usage=TokenUsage(),
        ),
    ]
    client = MockLLMClient(responses, max_tokens=100, context_window_tokens=64_000)
    agent = Agent(
        client=client,
        name="separate-budget-agent",
        max_turns=2,
        tools=[],
        context_summarization_cutoff=0.7,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, _history, _metadata = await session.run("complete the task")

    assert finish_params is not None
    assert client.call_count == 2


@pytest.mark.parametrize("context_window_tokens", [0, True, 64_000.0])
def test_agent_rejects_context_window_that_is_not_a_positive_int(context_window_tokens: int | float) -> None:
    client = MockLLMClient([], max_tokens=1_000, context_window_tokens=context_window_tokens)  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="context_window_tokens must be a positive int"):
        Agent(client=client, name="invalid-context-agent", tools=[])


async def test_output_token_limit_surfaces_without_agent_retry_or_recovery() -> None:
    error = OutputTokenLimitError(model_slug="mock-model", max_tokens=100, provider_reason="length")
    client = MockLLMClient(
        [error, AssistantMessage(blocks=[TextBlock(text="unused")], token_usage=TokenUsage())],
        max_tokens=100,
    )
    agent = Agent(client=client, name="output-limit-agent", tools=[])

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(OutputTokenLimitError) as exc_info:
            await session.run("complete the task")

    assert exc_info.value is error
    assert client.call_count == 1


async def test_finish_runs_last_however_the_provider_ordered_the_calls(tmp_path: Path) -> None:
    """The finish call ends the turn, so it executes after every ordinary call in that turn.

    The finish tool validates that its declared file exists, the way SIMPLE_FINISH_TOOL does: the
    provider put the finish first, so executing calls in array order would fail it on a file the
    same turn goes on to write.
    """
    executions: list[str] = []

    class PathParams(BaseModel):
        name: str

    def write_file(params: PathParams) -> ToolResult:
        (tmp_path / params.name).write_text("report")
        executions.append(params.name)
        return ToolResult(content=f"Wrote {params.name}")

    def finish(params: PathParams) -> ToolResult:
        executions.append("finish")
        if not (tmp_path / params.name).exists():
            return ToolResult(content=f"File does not exist: {params.name}", success=False)
        return ToolResult(content="Done")

    def path_tool(name: str, executor: Callable[[PathParams], ToolResult]) -> Tool[PathParams, None]:
        return Tool[PathParams, None](
            name=name,
            description=name,
            parameters=PathParams,
            executor=executor,
        )

    response = AssistantMessage(
        blocks=[
            TextBlock(text="Finish first, but the other work must still happen"),
            ToolCall(name="finish", arguments='{"name": "report.md"}', tool_call_id="call_finish"),
            ToolCall(name="write_file", arguments='{"name": "report.md"}', tool_call_id="call_report"),
            ToolCall(name="write_file", arguments='{"name": "notes.md"}', tool_call_id="call_notes"),
        ],
        token_usage=TokenUsage(),
    )
    agent = Agent(
        client=MockLLMClient([response]),
        name="test-agent",
        tools=[path_tool("write_file", write_file)],
        finish_tool=path_tool("finish", finish),
        run_sync_in_thread=False,
    )

    _, tool_messages, finish_params = await agent.step([UserMessage(content="Test task")], {})

    assert executions == ["report.md", "notes.md", "finish"]
    assert finish_params == PathParams(name="report.md")
    # Every call is answered exactly once, so the history stays 1:1 with the assistant message.
    assert [message.tool_call_id for message in tool_messages] == ["call_report", "call_notes", "call_finish"]
    assert all(message.success for message in tool_messages)


@pytest.mark.parametrize(
    ("finish_arguments", "finish_succeeds", "expected_executions"),
    [
        pytest.param("{}", True, ["ordinary"], id="invalid-arguments"),
        pytest.param('{"label": "finish"}', False, ["ordinary", "finish"], id="unsuccessful"),
    ],
)
async def test_unsuccessful_finish_does_not_terminate_the_run(
    finish_arguments: str,
    finish_succeeds: bool,
    expected_executions: list[str],
) -> None:
    executions: list[str] = []
    record = recording_tool("record", executions)
    finish = recording_tool("finish", executions, success=finish_succeeds)
    response = AssistantMessage(
        blocks=[
            TextBlock(text="Attempt a finish that will not succeed"),
            ToolCall(name="finish", arguments=finish_arguments, tool_call_id="call_finish"),
            ToolCall(name="record", arguments='{"label": "ordinary"}', tool_call_id="call_ordinary"),
        ],
        token_usage=TokenUsage(),
    )
    agent = Agent(
        client=MockLLMClient([response]),
        name="test-agent",
        tools=[record],
        finish_tool=finish,
        run_sync_in_thread=False,
    )

    _, tool_messages, finish_params = await agent.step([UserMessage(content="Test task")], {})

    assert executions == expected_executions
    assert finish_params is None
    assert [message.tool_call_id for message in tool_messages] == ["call_ordinary", "call_finish"]
    assert [message.success for message in tool_messages] == [True, False]


@pytest.mark.parametrize("arguments", ["", "   "], ids=["empty", "whitespace"])
async def test_finish_without_arguments_completes_the_run(arguments: str) -> None:
    # Clients coerce a missing arguments field to "".
    class DefaultedParams(BaseModel):
        reason: str = "task complete"

    def finish(params: DefaultedParams) -> ToolResult:
        return ToolResult(content=params.reason)

    response = AssistantMessage(
        blocks=[
            TextBlock(text="Done"),
            ToolCall(name="finish", arguments=arguments, tool_call_id="call_finish"),
        ],
        token_usage=TokenUsage(),
    )
    agent = Agent(
        client=MockLLMClient([response]),
        name="test-agent",
        tools=[],
        finish_tool=Tool[DefaultedParams, None](
            name="finish",
            description="Finish with defaulted parameters",
            parameters=DefaultedParams,
            executor=finish,
        ),
        run_sync_in_thread=False,
    )

    _, tool_messages, finish_params = await agent.step([UserMessage(content="Test task")], {})

    assert finish_params == DefaultedParams(reason="task complete")
    assert [message.success for message in tool_messages] == [True]


async def test_agent_max_turns() -> None:
    """Test agent stops after max_turns is reached."""
    # Create mock responses (never calls finish)
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text=f"Turn {i}"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        )
        for i in range(5)
    ]

    # Create agent with mock client
    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=3,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    # Run agent with session context
    async with agent.session() as session:
        finish_params, _message_history, run_metadata = await session.run(
            [
                SystemMessage(content="Test system message"),
                UserMessage(content="Test task"),
            ]
        )

    # Assertions
    assert finish_params is None  # Did not finish
    assert client.call_count == 3  # Ran max_turns times
    assert isinstance(run_metadata, dict)
    # Agent's own token usage metadata should be present
    assert "token_usage" in run_metadata


async def test_context_overflow_unwinds_one_turn_summarizes_and_retries() -> None:
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="First step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Second step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
        AssistantMessage(
            blocks=[TextBlock(text="Summary of the work so far.")],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Recovered"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Recovered", "paths": []}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    assert finish_params is not None
    assert finish_params.reason == "Recovered"
    assert client.call_count == 5
    [summary] = [msg for msg in history[-1] if isinstance(msg, SummaryMessage)]
    assert summary.trigger == "token_overflow"
    assistant_contents = [
        joined_text(msg.blocks) for group in history for msg in group if isinstance(msg, AssistantMessage)
    ]
    assert "First step" in assistant_contents
    assert "Second step" not in assistant_contents


async def test_context_overflow_removes_unwound_turn_metadata() -> None:
    class MarkerParams(BaseModel):
        value: str

    class MarkerMetadata(BaseModel):
        value: str

    def marker_executor(params: MarkerParams) -> ToolResult[MarkerMetadata]:
        return ToolResult(content=params.value, metadata=MarkerMetadata(value=params.value))

    marker_tool = Tool[MarkerParams, MarkerMetadata](
        name="marker",
        description="Return marker metadata",
        parameters=MarkerParams,
        executor=marker_executor,
    )

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="First step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Second step"),
                ToolCall(name="marker", arguments='{"value": "dropped"}', tool_call_id="call_marker"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
        AssistantMessage(
            blocks=[TextBlock(text="Summary of the work so far.")],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Recovered"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Recovered", "paths": []}',
                    tool_call_id="call_finish",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, history, run_metadata = await session.run([UserMessage(content="Test task")])

    assert finish_params is not None
    assert "marker" not in run_metadata
    assert not any(msg.name == "marker" for group in history for msg in group if isinstance(msg, ToolMessage))


async def test_context_overflow_turn_count_uses_surviving_progress() -> None:
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="First step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Second step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
        AssistantMessage(
            blocks=[TextBlock(text="Summary of the work so far.")],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Recovered second step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Finished after recovery", "paths": []}',
                    tool_call_id="call_finish",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=3,
        turns_remaining_warning_threshold=0,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    assistant_contents = [
        joined_text(msg.blocks) for group in history for msg in group if isinstance(msg, AssistantMessage)
    ]

    assert finish_params is not None
    assert finish_params.reason == "Finished after recovery"
    assert assistant_contents == ["First step", "Recovered second step", "Done"]


class HugeToolOutputClient(LLMClient):
    """Overflows on any request carrying the huge tool output; the model keeps asking for it."""

    def __init__(self) -> None:
        self.call_count = 0

    @property
    def model_slug(self) -> str:
        return "huge-output-model"

    @property
    def context_window_tokens(self) -> int:
        return 1_000_000

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:  # noqa: ARG002
        self.call_count += 1
        if self.call_count > 20:
            raise RuntimeError("agent kept retrying the same overflow")
        if any(isinstance(msg, ToolMessage) and msg.content == "HUGE" for msg in messages):
            raise ContextOverflowError("too much context")
        last = messages[-1]
        if (
            isinstance(last, UserMessage)
            and isinstance(last.content, str)
            and last.content.startswith(MESSAGE_SUMMARIZER)
        ):
            return _text_response("Summary of the work so far.")
        if self.call_count == 1:
            return _text_response("Planning")
        return AssistantMessage(
            blocks=[ToolCall(name="read_huge", arguments="{}", tool_call_id=f"call_{self.call_count}")],
            token_usage=TokenUsage(input=100, answer=50),
        )


async def test_context_overflow_from_an_oversized_tool_output_stops_instead_of_looping() -> None:
    client = HugeToolOutputClient()
    read_huge = Tool[EmptyParams, None](
        name="read_huge",
        description="Read a huge file",
        parameters=EmptyParams,
        executor=lambda _params: ToolResult(content="HUGE"),
    )
    agent = Agent(client=client, name="test-agent", max_turns=30, tools=[read_huge], finish_tool=SIMPLE_FINISH_TOOL)

    with pytest.raises(ContextOverflowError, match="summarized context"):
        async with agent.session(cache_on_interrupt=False) as session:
            await session.run([UserMessage(content="Do the task")])

    assert client.call_count < 10


async def test_cache_state_preserves_run_metadata_by_turn() -> None:
    state = CacheState(
        msgs=[UserMessage(content="Test task")],
        full_msg_history=[],
        run_metadata_by_turn={"assistant-id": {"marker": [{"value": "kept"}]}},
        task_hash="task",
    )

    data = state.to_dict()
    restored = CacheState.from_dict(data)

    assert "run_metadata" not in data
    assert restored.run_metadata_by_turn == {"assistant-id": {"marker": [{"value": "kept"}]}}


async def test_v01_cache_state_preserves_aggregate_run_metadata() -> None:
    restored = CacheState.from_dict(
        {
            "msgs": [{"role": "user", "kind": "user", "content": "task"}],
            "full_msg_history": [],
            "turn": 2,
            "run_metadata": {"search": [{"queries": 1}]},
            "task_hash": "legacy-task",
        }
    )

    assert restored.run_metadata_by_turn == {"__legacy__": {"search": [{"queries": 1}]}}


def _v01_idless_tool_history() -> list[dict[str, object]]:
    return [
        {
            "id": "assistant-1",
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"name": "first", "arguments": "{}", "tool_call_id": None},
                {"name": "second", "arguments": "{}", "tool_call_id": None},
            ],
        },
        {"role": "tool", "content": "one", "name": "first", "tool_call_id": None},
        {"role": "tool", "content": "two", "name": "second", "tool_call_id": None},
    ]


def test_v01_idless_tool_history_is_correlated() -> None:
    messages = deserialize_messages(_v01_idless_tool_history())

    assistant = messages[0]
    assert isinstance(assistant, AssistantMessage)
    calls = [block for block in assistant.blocks if isinstance(block, ToolCall)]
    results = [message for message in messages if isinstance(message, ToolMessage)]
    assert [call.tool_call_id for call in calls] == [result.tool_call_id for result in results]
    assert all(not call.has_provider_tool_call_id for call in calls)


def test_transitional_blocks_with_empty_tool_calls_correlate_idless_result() -> None:
    history: list[dict[str, object]] = [
        {
            "id": "assistant-1",
            "role": "assistant",
            "blocks": [
                {
                    "kind": "tool_call",
                    "name": "lookup",
                    "arguments": "{}",
                    "tool_call_id": None,
                }
            ],
            "tool_calls": [],
        },
        {"role": "tool", "content": "done", "name": "lookup", "tool_call_id": None},
    ]

    assistant, result = deserialize_messages(history)

    assert isinstance(assistant, AssistantMessage)
    assert isinstance(result, ToolMessage)
    [call] = [block for block in assistant.blocks if isinstance(block, ToolCall)]
    assert call.tool_call_id == result.tool_call_id
    assert not call.has_provider_tool_call_id


def test_v01_idless_tool_history_upgrade_is_shared_by_subagent_metadata() -> None:
    metadata = SubAgentMetadata.model_validate({"message_history": [_v01_idless_tool_history()], "run_metadata": {}})

    assistant = metadata.message_history[0][0]
    assert isinstance(assistant, AssistantMessage)
    [call, second_call] = [block for block in assistant.blocks if isinstance(block, ToolCall)]
    first_result, second_result = metadata.message_history[0][1:]
    assert isinstance(first_result, ToolMessage)
    assert isinstance(second_result, ToolMessage)
    assert (call.tool_call_id, second_call.tool_call_id) == (
        first_result.tool_call_id,
        second_result.tool_call_id,
    )


def test_v01_history_adds_assistant_id() -> None:
    history: list[dict[str, object]] = [
        {"role": "user", "kind": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "lookup", "arguments": "{}", "tool_call_id": None}],
            "token_usage": {"input": 2, "output": 1, "reasoning": 0},
        },
        {"role": "tool", "content": "done", "name": "lookup", "tool_call_id": None},
    ]

    with pytest.warns(DeprecationWarning, match="'output' field is deprecated"):
        messages = deserialize_messages(history)

    assert type(messages[0]) is UserMessage
    assistant = messages[1]
    result = messages[2]
    assert isinstance(assistant, AssistantMessage)
    assert isinstance(result, ToolMessage)
    [call] = [block for block in assistant.blocks if isinstance(block, ToolCall)]
    assert assistant.id
    assert call.tool_call_id == result.tool_call_id


def test_untagged_user_cache_raises_informative_error() -> None:
    with pytest.raises(
        ValueError,
        match="Cannot load a cached user message without the required 'kind' discriminator",
    ):
        CacheState.from_dict(
            {
                "msgs": [{"role": "user", "content": "task"}],
                "full_msg_history": [],
                "task_hash": "legacy-task",
            }
        )


@pytest.mark.parametrize(
    "history",
    [
        [{"role": "tool", "content": "orphan", "tool_call_id": None}],
        [
            {
                "id": "assistant-1",
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "expected", "arguments": "{}", "tool_call_id": None}],
            },
            {"role": "tool", "content": "result", "name": "different", "tool_call_id": None},
        ],
    ],
)
def test_v01_uncorrelatable_tool_result_raises(history: list[dict[str, object]]) -> None:
    with pytest.raises(ValueError, match="Cannot correlate"):
        deserialize_messages(history)


async def test_cache_state_preserves_special_user_message_types() -> None:
    state = CacheState(
        msgs=[
            SummaryMessage(content="Summary", replaced_ids=["turn-1", "turn-2"], trigger="image_count"),
            TurnWarningMessage(content="One turn left"),
            UserMessage(content="Regular user message"),
        ],
        full_msg_history=[],
        run_metadata_by_turn={},
        task_hash="task",
    )

    restored = CacheState.from_dict(state.to_dict())

    assert isinstance(restored.msgs[0], SummaryMessage)
    assert restored.msgs[0].replaced_ids == ["turn-1", "turn-2"]
    assert restored.msgs[0].trigger == "image_count"
    assert isinstance(restored.msgs[1], TurnWarningMessage)
    assert type(restored.msgs[2]) is UserMessage


async def test_cache_round_trips_block_based_assistant_message() -> None:
    """A blocks-native assistant turn — every reasoning kind, opaque, media, and a
    signed tool call — survives cache serialize/deserialize bit-for-bit."""
    from stirrup.core.cache import deserialize_message, serialize_message
    from stirrup.core.models import (
        EncryptedReasoningBlock,
        OpaqueBlock,
        ReasoningRefBlock,
        RedactedReasoningBlock,
        TextBlock,
    )

    message = AssistantMessage(
        id="turn-1",
        blocks=[
            SignedReasoningBlock(signature="sig-1", content="signed thinking"),
            RedactedReasoningBlock(data="redacted-token"),
            ReasoningRefBlock(id="rs_1", content="private", summary=["summary"]),
            EncryptedReasoningBlock(
                id="rs_2",
                encrypted_content="zdr-payload",
                content="private",
                summary=["summary"],
            ),
            ReasoningBlock(content="in-band thinking"),
            TextBlock(text="the answer"),
            OpaqueBlock(data='{"type": "provider_marker"}'),
            _sample_png_block(),
            ToolCall(signature="tc-sig", name="search", arguments='{"q": 1}', tool_call_id="call-1"),
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )

    restored = deserialize_message(serialize_message(message))

    assert restored == message


async def test_context_overflow_at_original_prompt_raises() -> None:
    client = MockLLMClient([ContextOverflowError("too much context")])
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="original prompt"):
            await session.run([UserMessage(content="Test task")])


async def test_context_overflow_does_not_unwind_first_turn_after_initial_prompt() -> None:
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="First step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="original prompt"):
            await session.run([UserMessage(content="Test task")])

    assert client.call_count == 2


async def test_context_overflow_does_not_unwind_existing_summary() -> None:
    responses = [
        ContextOverflowError("first overflow"),
        ContextOverflowError("second overflow"),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="summarized context"):
            await session.run(
                [
                    UserMessage(content="Test task"),
                    SummaryMessage(content="Summary already accepted by the model"),
                    UserMessage(content="Got it, thanks!"),
                    AssistantMessage(
                        blocks=[
                            TextBlock(text="Post-summary work"),
                        ],
                        token_usage=TokenUsage(input=100, answer=50),
                    ),
                ]
            )

    assert client.call_count == 1


async def test_context_overflow_recovery_can_be_disabled() -> None:
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="Working"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        recover_from_context_overflow=False,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="recovery is disabled"):
            await session.run([UserMessage(content="Test task")])


async def test_agent_tool_execution() -> None:
    """Test agent executes custom tools correctly."""

    class EchoParams(BaseModel):
        message: str

    def echo_executor(params: EchoParams) -> ToolResult:
        return ToolResult(content=f"Echo: {params.message}")

    echo_tool = Tool[EchoParams, None](
        name="echo",
        description="Echo a message",
        parameters=EchoParams,
        executor=echo_executor,
    )

    # Create mock responses
    responses = [
        # First turn: call echo tool
        AssistantMessage(
            blocks=[
                TextBlock(text="I'll echo your message"),
                ToolCall(
                    name="echo",
                    arguments='{"message": "Hello"}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        # Second turn: finish
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Echoed successfully", "paths": []}',
                    tool_call_id="call_2",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    # Create agent with mock client
    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[echo_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    # Run agent with session context
    async with agent.session() as session:
        finish_params, message_history, run_metadata = await session.run(
            [
                SystemMessage(content="Test system message"),
                UserMessage(content="Echo 'Hello'"),
            ]
        )

    # Assertions
    assert finish_params is not None
    assert finish_params.reason == "Echoed successfully"
    assert client.call_count == 2
    # Check that run metadata tracks called tools
    assert "echo" in run_metadata
    assert isinstance(run_metadata["echo"], list)
    # Agent's own token usage metadata should be present
    assert "token_usage" in run_metadata
    # Check that tool was executed
    messages = message_history[0]
    tool_messages: list[ToolMessage] = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2  # Echo tool + finish tool
    # Find the echo tool message
    echo_messages = [m for m in tool_messages if m.name == "echo"]
    assert len(echo_messages) == 1
    assert "Echo: Hello" in echo_messages[0].content


async def test_run_tool_preserves_image_content() -> None:
    """Test run_tool preserves image blocks returned by tools."""

    class EmptyParams(BaseModel):
        pass

    image_block = _sample_png_block()

    def image_executor(_params: EmptyParams) -> ToolResult:
        return ToolResult(content=[image_block])

    image_tool = Tool[EmptyParams, None](
        name="image_tool",
        description="Return an image",
        parameters=EmptyParams,
        executor=image_executor,
    )

    client = MockLLMClient([])
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=1,
        tools=[image_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    tool_call = ToolCall.from_provider(provider_id=None, name="image_tool", arguments="{}")
    async with agent.session() as session:
        tool_message = await session.run_tool(
            tool_call,
            run_metadata={},
        )

    assert tool_message.tool_call_id == tool_call.tool_call_id
    assert isinstance(tool_message.content, list)
    assert len(tool_message.content) == 1
    assert isinstance(tool_message.content[0], ImageContentBlock)
    assert tool_message.content[0].mime_type == "image/png"


async def test_agent_invalid_tool_call() -> None:
    """Test agent handles invalid tool calls gracefully."""
    # Create mock responses
    responses = [
        # Call non-existent tool
        AssistantMessage(
            blocks=[
                TextBlock(text="I'll call a tool"),
                ToolCall(
                    name="nonexistent_tool",
                    arguments='{"param": "value"}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        # Then finish
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Handled error", "paths": []}',
                    tool_call_id="call_2",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    # Create agent with mock client
    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    # Run agent with session context
    async with agent.session() as session:
        finish_params, message_history, run_metadata = await session.run(
            [
                SystemMessage(content="Test system message"),
                UserMessage(content="Test task"),
            ]
        )

    # Assertions
    assert finish_params is not None
    assert finish_params.reason == "Handled error"
    # Nonexistent tool should still be tracked (with empty metadata list)
    assert "nonexistent_tool" in run_metadata
    # Agent's own token usage metadata should be present
    assert "token_usage" in run_metadata
    # Check that tool error message was returned
    messages = message_history[0]
    tool_messages: list[ToolMessage] = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2  # Error message + finish tool
    # Find the error tool message
    error_messages = [m for m in tool_messages if m.name == "nonexistent_tool"]
    assert len(error_messages) == 1
    assert "not a valid tool" in error_messages[0].content


async def test_agent_finish_tool_validation() -> None:
    """Test agent only terminates on valid finish tool calls."""
    from stirrup.core.models import ToolUseCountMetadata

    class CustomFinishParams(BaseModel):
        reason: str
        status: str

    # Custom finish tool that validates status before allowing termination
    def custom_finish_executor(params: CustomFinishParams) -> ToolResult[ToolUseCountMetadata]:
        is_valid = params.status == "complete"
        return ToolResult(
            content=params.reason,
            success=is_valid,
            metadata=ToolUseCountMetadata(),
        )

    custom_finish_tool = Tool[CustomFinishParams, ToolUseCountMetadata](
        name=DEFAULT_FINISH_TOOL_NAME,
        description="Finish with status validation",
        parameters=CustomFinishParams,
        executor=custom_finish_executor,
    )

    # Create mock responses
    responses = [
        # First: invalid finish (status != "complete")
        AssistantMessage(
            blocks=[
                TextBlock(text="Trying to finish"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Not ready", "status": "pending"}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        # Second: valid finish (status == "complete")
        AssistantMessage(
            blocks=[
                TextBlock(text="Now finishing"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Task done", "status": "complete"}',
                    tool_call_id="call_2",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=custom_finish_tool,
    )

    async with agent.session() as session:
        finish_params, _, _ = await session.run([UserMessage(content="Test task")])

    # Agent should have taken 2 turns (invalid finish + valid finish)
    assert client.call_count == 2
    assert finish_params is not None
    assert finish_params.reason == "Task done"
    assert finish_params.status == "complete"


async def test_agent_accepts_multiple_finish_tools() -> None:
    """Test agent terminates when any configured finish tool succeeds."""

    class SubmitFilesParams(BaseModel):
        reason: str
        paths: list[str]

    class FinishWithoutFilesParams(BaseModel):
        reason: str

    def submit_files_executor(params: SubmitFilesParams) -> ToolResult:
        return ToolResult(content=params.reason, success=bool(params.paths))

    def finish_without_files_executor(params: FinishWithoutFilesParams) -> ToolResult:
        return ToolResult(content=params.reason, success=True)

    submit_files_tool = Tool[SubmitFilesParams, None](
        name="submit_files",
        description="Finish the task and submit created files",
        parameters=SubmitFilesParams,
        executor=submit_files_executor,
    )
    finish_without_files_tool = Tool[FinishWithoutFilesParams, None](
        name="finish_without_files",
        description="Finish the task without submitting files",
        parameters=FinishWithoutFilesParams,
        executor=finish_without_files_executor,
    )

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="No files to submit"),
                ToolCall(
                    name="finish_without_files",
                    arguments='{"reason": "Task completed without files"}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        )
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=[submit_files_tool, finish_without_files_tool],
    )

    async with agent.session() as session:
        finish_params, _, run_metadata = await session.run([UserMessage(content="Test task")])

    assert finish_params is not None
    assert isinstance(finish_params, FinishWithoutFilesParams)
    assert finish_params.reason == "Task completed without files"
    assert client.call_count == 1
    assert set(agent.finish_tools) == {"submit_files", "finish_without_files"}
    assert set(client.tools_seen[0]) == {"submit_files", "finish_without_files"}
    assert "finish_without_files" in run_metadata


async def test_finish_tool_property_requires_single_finish_tool() -> None:
    """Test finish_tool property is only valid when one finish tool is configured."""

    class SubmitFilesParams(BaseModel):
        reason: str
        paths: list[str]

    class FinishWithoutFilesParams(BaseModel):
        reason: str

    submit_files_tool = Tool[SubmitFilesParams, None](
        name="submit_files",
        description="Finish the task and submit created files",
        parameters=SubmitFilesParams,
        executor=lambda params: ToolResult(content=params.reason),
    )
    finish_without_files_tool = Tool[FinishWithoutFilesParams, None](
        name="finish_without_files",
        description="Finish the task without submitting files",
        parameters=FinishWithoutFilesParams,
        executor=lambda params: ToolResult(content=params.reason),
    )

    agent = Agent(
        client=MockLLMClient([]),
        name="test-agent",
        tools=[],
        finish_tool=[submit_files_tool, finish_without_files_tool],
    )

    with pytest.raises(ValueError, match="multiple finish tools"):
        _ = agent.finish_tool


async def test_agent_continues_after_failed_finish_tool_from_multiple_finish_tools() -> None:
    """Test a failed finish tool call does not terminate when multiple finish tools are configured."""

    class SubmitFilesParams(BaseModel):
        reason: str
        paths: list[str]

    class FinishWithoutFilesParams(BaseModel):
        reason: str

    def submit_files_executor(params: SubmitFilesParams) -> ToolResult:
        return ToolResult(content=params.reason, success=bool(params.paths))

    def finish_without_files_executor(params: FinishWithoutFilesParams) -> ToolResult:
        return ToolResult(content=params.reason, success=True)

    submit_files_tool = Tool[SubmitFilesParams, None](
        name="submit_files",
        description="Finish the task and submit created files",
        parameters=SubmitFilesParams,
        executor=submit_files_executor,
    )
    finish_without_files_tool = Tool[FinishWithoutFilesParams, None](
        name="finish_without_files",
        description="Finish the task without submitting files",
        parameters=FinishWithoutFilesParams,
        executor=finish_without_files_executor,
    )

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="Trying to submit without files"),
                ToolCall(
                    name="submit_files",
                    arguments='{"reason": "No files yet", "paths": []}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Finishing without files"),
                ToolCall(
                    name="finish_without_files",
                    arguments='{"reason": "No files needed"}',
                    tool_call_id="call_2",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=[submit_files_tool, finish_without_files_tool],
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    assert client.call_count == 2
    assert finish_params is not None
    assert isinstance(finish_params, FinishWithoutFilesParams)
    assert finish_params.reason == "No files needed"

    tool_messages = [msg for group in history for msg in group if isinstance(msg, ToolMessage)]
    assert len([msg for msg in tool_messages if msg.name == "submit_files" and not msg.success]) == 1


async def test_multiple_finish_tool_calls_in_one_turn_all_rejected() -> None:
    """When multiple finish tools are called in one turn, all are rejected without executing.

    The ordinary calls in that turn still run, and the agent must not terminate; the model gets
    another chance to finish with a single call.
    """
    executions: list[str] = []
    record = recording_tool("record", executions)

    class FinishAParams(BaseModel):
        reason: str

    class FinishBParams(BaseModel):
        reason: str

    def finish_a_executor(params: FinishAParams) -> ToolResult:
        executions.append("finish_a")
        return ToolResult(content=params.reason, success=True)

    def finish_b_executor(params: FinishBParams) -> ToolResult:
        executions.append("finish_b")
        return ToolResult(content=params.reason, success=True)

    finish_a = Tool[FinishAParams, None](
        name="finish_a",
        description="Finish variant A",
        parameters=FinishAParams,
        executor=finish_a_executor,
    )
    finish_b = Tool[FinishBParams, None](
        name="finish_b",
        description="Finish variant B",
        parameters=FinishBParams,
        executor=finish_b_executor,
    )

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="Calling both finish tools at once"),
                ToolCall(name="finish_a", arguments='{"reason": "first"}', tool_call_id="call_1"),
                ToolCall(name="finish_b", arguments='{"reason": "second"}', tool_call_id="call_2"),
                ToolCall(name="record", arguments='{"label": "ordinary"}', tool_call_id="call_ordinary"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Retrying with a single finish call"),
                ToolCall(name="finish_a", arguments='{"reason": "settled"}', tool_call_id="call_3"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[record],
        finish_tool=[finish_a, finish_b],
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    # Neither finish tool was executed in turn 1, but the ordinary call still ran.
    assert executions == ["ordinary", "finish_a"]
    assert client.call_count == 2
    assert finish_params is not None
    assert isinstance(finish_params, FinishAParams)
    assert finish_params.reason == "settled"

    tool_messages = [msg for group in history for msg in group if isinstance(msg, ToolMessage)]
    rejected = [msg for msg in tool_messages if not msg.success and "multiple finish tools" in str(msg.content)]
    assert {msg.name for msg in rejected} == {"finish_a", "finish_b"}


async def test_tools_finish_tool_name_collision_raises_at_init() -> None:
    """Agent init raises if a tool in `tools` shares a name with a finish tool."""

    class DummyParams(BaseModel):
        x: str

    colliding_tool = Tool[DummyParams, None](
        name="finish_a",
        description="Not actually a finish tool",
        parameters=DummyParams,
        executor=lambda params: ToolResult(content=params.x),
    )
    finish_a = Tool[DummyParams, None](
        name="finish_a",
        description="Real finish tool",
        parameters=DummyParams,
        executor=lambda params: ToolResult(content=params.x, success=True),
    )

    with pytest.raises(ValueError, match="collides with a finish tool"):
        Agent(
            client=MockLLMClient([]),
            name="test-agent",
            tools=[colliding_tool],
            finish_tool=finish_a,
        )


async def test_finish_tool_validates_file_paths() -> None:
    """Test that SIMPLE_FINISH_TOOL rejects non-existent file paths."""
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    # Create mock responses
    responses = [
        # First: finish with non-existent file path
        AssistantMessage(
            blocks=[
                TextBlock(text="Finishing with fake file"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Done", "paths": ["nonexistent.txt"]}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        # Second: finish with empty paths (should succeed)
        AssistantMessage(
            blocks=[
                TextBlock(text="Finishing properly"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Actually done", "paths": []}',
                    tool_call_id="call_2",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[LocalCodeExecToolProvider()],
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    # Agent should have taken 2 turns (failed finish + successful finish)
    assert client.call_count == 2
    assert finish_params is not None
    assert finish_params.reason == "Actually done"

    # First finish should have failed with error about missing file
    tool_messages = [msg for group in history for msg in group if isinstance(msg, ToolMessage)]
    assert any("nonexistent.txt" in str(msg.content) and not msg.success for msg in tool_messages)


async def test_no_successive_assistant_messages() -> None:
    """Test agent adds continue message to avoid successive assistant messages."""
    responses = [
        # First: assistant message without tool calls
        AssistantMessage(
            blocks=[
                TextBlock(text="Let me think about this"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        # Second: finish after continue
        AssistantMessage(
            blocks=[
                TextBlock(text="Now I'll finish"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Task completed", "paths": []}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=30,  # Use default max_turns so warning threshold won't be hit
        turns_remaining_warning_threshold=5,  # Only warn in last 5 turns
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, message_history, _ = await session.run([UserMessage(content="Test task")])

    # Verify finish params
    assert finish_params is not None
    assert finish_params.reason == "Task completed"
    assert client.call_count == 2

    # Verify "Please continue the task" message was added after first assistant message
    messages = message_history[0]
    continue_messages = [m for m in messages if isinstance(m, UserMessage) and m.content == "Please continue the task"]
    assert len(continue_messages) == 1


async def test_allow_successive_assistant_messages() -> None:
    """Test agent allows successive assistant messages when flag is enabled."""
    responses = [
        # First: assistant message without tool calls
        AssistantMessage(
            blocks=[
                TextBlock(text="Let me think about this"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        # Second: another assistant message without continue prompt
        AssistantMessage(
            blocks=[
                TextBlock(text="Now I'll finish"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Task completed", "paths": []}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=30,
        turns_remaining_warning_threshold=5,
        block_successive_assistant_messages=False,  # Disable blocking
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, message_history, _ = await session.run([UserMessage(content="Test task")])

    # Verify finish params
    assert finish_params is not None
    assert finish_params.reason == "Task completed"
    assert client.call_count == 2

    # Verify NO "Please continue the task" message was added
    messages = message_history[0]
    continue_messages = [m for m in messages if isinstance(m, UserMessage) and m.content == "Please continue the task"]
    assert len(continue_messages) == 0


@pytest.mark.parametrize(
    ("max_turns", "max_cumulative_output_tokens", "expected_calls", "expected_warnings", "finishes"),
    [
        (30, None, 3, [], True),
        (30, 1_000, 2, ["You have 400 output tokens remaining"], False),
        (3, 1_000, 2, ["You have 2 turns and 400 output tokens remaining"], False),
        (2, 1_000, 2, ["This is the last turn. Please finish the task by calling a finish tool."], False),
    ],
)
async def test_max_cumulative_output_tokens_warns_then_stops(
    max_turns: int,
    max_cumulative_output_tokens: int | None,
    expected_calls: int,
    expected_warnings: list[str],
    finishes: bool,
) -> None:
    """Output tokens count reasoning; one warning covers whichever limits are near, except tokens on the last turn."""
    working = TokenUsage(input=100, answer=300, reasoning=300)
    responses = [
        AssistantMessage(blocks=[TextBlock(text="Working")], token_usage=working),
        AssistantMessage(blocks=[TextBlock(text="Still working")], token_usage=working),
        AssistantMessage(
            blocks=[
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Task completed", "paths": []}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]
    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=max_turns,
        max_cumulative_output_tokens=max_cumulative_output_tokens,
        output_tokens_remaining_warning_threshold=500,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    assert (finish_params is not None) == finishes
    assert client.call_count == expected_calls
    warnings = [str(m.content) for group in history for m in group if isinstance(m, TurnWarningMessage)]
    assert len(warnings) == len(expected_warnings)
    assert all(w.startswith(e) for w, e in zip(warnings, expected_warnings, strict=True))


async def test_summarize_history_has_one_summary_per_trajectory() -> None:
    """Test that each sub-trajectory in history contains at most one SummaryMessage.

    Simulates an agent run where summarization triggers twice. Verifies:
    - history[0] (pre-first-summary) has 0 SummaryMessages
    - history[1] (post-first-summary) has exactly 1 SummaryMessage
    - history[2] (post-second-summary, final) has exactly 1 SummaryMessage
    """
    # max_tokens=1000 and cutoff=0.3 means summarization triggers when
    # token_usage.total >= 300. Turns without tool calls also trigger
    # "Please continue" messages from block_successive_assistant_messages.

    responses = [
        # Turn 1: high token usage triggers first summarization
        AssistantMessage(
            blocks=[TextBlock(text="Working on it")],
            token_usage=TokenUsage(input=250, answer=100),  # total=350 >= 300
        ),
        # First summarization generate call
        AssistantMessage(
            blocks=[
                TextBlock(text="First summary of progress."),
            ],
            token_usage=TokenUsage(input=200, answer=50),
        ),
        # Turn 2: high token usage triggers second summarization
        AssistantMessage(
            blocks=[TextBlock(text="Continuing work")],
            token_usage=TokenUsage(input=250, answer=100),  # total=350 >= 300
        ),
        # Second summarization generate call
        AssistantMessage(
            blocks=[
                TextBlock(text="Second summary of progress."),
            ],
            token_usage=TokenUsage(input=200, answer=50),
        ),
        # Turn 3: finish
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Completed", "paths": []}',
                    tool_call_id="call_finish",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses, max_tokens=1000)

    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=10,
        turns_remaining_warning_threshold=2,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.3,
    )

    async with agent.session() as session:
        _finish_params, history, _ = await session.run(
            [SystemMessage(content="System prompt"), UserMessage(content="Do the task")]
        )

    # Should have 3 sub-trajectories: pre-summary, post-1st-summary, post-2nd-summary (final)
    assert len(history) == 3

    # history[0]: original conversation before first summarization — no summaries
    summaries_0 = [m for m in history[0] if isinstance(m, SummaryMessage)]
    assert len(summaries_0) == 0

    # history[1]: after first summarization — exactly 1 SummaryMessage
    summaries_1 = [m for m in history[1] if isinstance(m, SummaryMessage)]
    assert len(summaries_1) == 1

    # history[2]: after second summarization — exactly 1 SummaryMessage (not 2)
    summaries_2 = [m for m in history[2] if isinstance(m, SummaryMessage)]
    assert len(summaries_2) == 1

    # The summary content should be different between history[1] and history[2]
    assert summaries_1[0].content != summaries_2[0].content
    assert summaries_1[0].trigger == summaries_2[0].trigger == "token_threshold"


async def test_summarization_context_overflow_unwinds_and_retries() -> None:
    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="First step"),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Second step"),
            ],
            token_usage=TokenUsage(input=250, answer=100),
        ),
        ContextOverflowError("summary context overflow"),
        AssistantMessage(
            blocks=[
                TextBlock(text="Recovered summary."),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Completed", "paths": []}',
                    tool_call_id="call_finish",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses, max_tokens=1000)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.3,
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run(
            [SystemMessage(content="System prompt"), UserMessage(content="Do the task")]
        )

    assert finish_params is not None
    assert finish_params.reason == "Completed"
    assert client.call_count == 5
    assert any(isinstance(msg, SummaryMessage) for msg in history[-1])


def _tool_call_only_response() -> AssistantMessage:
    return AssistantMessage(
        blocks=[ToolCall(name="some_tool", arguments="{}", tool_call_id="call_no_text")],
        token_usage=TokenUsage(input=200, answer=50),
    )


async def test_summarizer_tool_call_only_escalates_to_toolless_retry() -> None:
    """A summarizer that answers with only tool calls is retried, finally without tools."""
    responses = [
        AssistantMessage(
            blocks=[TextBlock(text="Working on it")],
            token_usage=TokenUsage(input=250, answer=100),
        ),
        _tool_call_only_response(),
        _tool_call_only_response(),
        AssistantMessage(
            blocks=[TextBlock(text="Summary at last.")],
            token_usage=TokenUsage(input=200, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Completed", "paths": []}',
                    tool_call_id="call_finish",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses, max_tokens=1000)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.3,
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run(
            [SystemMessage(content="System prompt"), UserMessage(content="Do the task")]
        )

    assert finish_params is not None
    assert finish_params.reason == "Completed"
    # Calls: turn 1, three summarizer attempts, finish turn.
    assert client.call_count == 5
    # The first two summarizer attempts keep the active tools; the last withholds them.
    assert client.tools_seen[1] == client.tools_seen[0]
    assert client.tools_seen[2] == client.tools_seen[0]
    assert client.tools_seen[3] == {}
    assert any(isinstance(msg, SummaryMessage) for msg in history[-1])


async def test_summarizer_tool_call_only_exhausts_retries_and_raises() -> None:
    responses = [
        AssistantMessage(
            blocks=[TextBlock(text="Working on it")],
            token_usage=TokenUsage(input=250, answer=100),
        ),
        _tool_call_only_response(),
        _tool_call_only_response(),
        _tool_call_only_response(),
    ]

    client = MockLLMClient(responses, max_tokens=1000)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.3,
    )

    with pytest.raises(RuntimeError, match="no text blocks"):
        async with agent.session() as session:
            await session.run([SystemMessage(content="System prompt"), UserMessage(content="Do the task")])


def _text_response(text: str, *, input_tokens: int = 100) -> AssistantMessage:
    return AssistantMessage(blocks=[TextBlock(text=text)], token_usage=TokenUsage(input=input_tokens, answer=50))


def _finish_response() -> AssistantMessage:
    return AssistantMessage(
        blocks=[
            ToolCall(
                name=DEFAULT_FINISH_TOOL_NAME,
                arguments='{"reason": "Completed", "paths": []}',
                tool_call_id="call_finish",
            ),
        ],
        token_usage=TokenUsage(input=100, answer=50),
    )


def _image_task() -> list[ChatMessage]:
    return [SystemMessage(content="System prompt"), UserMessage(content=["Do the task", _sample_png_block()])]


class ImageLimitClient(LLMClient):
    """Rejects any request carrying more than ``limit`` images; otherwise screenshots until done."""

    def __init__(self, *, limit: int, screenshots: int) -> None:
        self.limit = limit
        self.screenshots = screenshots
        self.taken = 0
        self.rejected = 0
        self.summary_image_counts: list[int] = []

    @property
    def model_slug(self) -> str:
        return "image-limit-model"

    @property
    def context_window_tokens(self) -> int:
        return 1_000_000

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:  # noqa: ARG002
        images = _image_count(messages)
        if images > self.limit:
            self.rejected += 1
            raise CompactionRequiredError(
                f"request contains {images} images, exceeding the maximum of {self.limit}", reason="image_count"
            )
        last = messages[-1]
        if (
            isinstance(last, UserMessage)
            and isinstance(last.content, str)
            and last.content.startswith(MESSAGE_SUMMARIZER)
        ):
            self.summary_image_counts.append(images)
            return _text_response("Took screenshots of the page.")
        if self.taken < self.screenshots:
            self.taken += 1
            return AssistantMessage(
                blocks=[ToolCall(name="screenshot", arguments="{}", tool_call_id=f"call_{self.taken}")],
                token_usage=TokenUsage(input=100, answer=50),
            )
        return _finish_response()


def _image_count(messages: list[ChatMessage]) -> int:
    return sum(
        isinstance(block, ImageContentBlock)
        for msg in messages
        if isinstance(msg, UserMessage | ToolMessage) and isinstance(msg.content, list)
        for block in msg.content
    )


def _screenshot_tool() -> Tool[EmptyParams, None]:
    return Tool[EmptyParams, None](
        name="screenshot",
        description="Take a screenshot",
        parameters=EmptyParams,
        executor=lambda _params: ToolResult(content=["screenshot", _sample_png_block()]),
    )


async def test_image_limit_rejections_compact_and_the_run_finishes() -> None:
    client = ImageLimitClient(limit=3, screenshots=6)
    agent = Agent(
        client=client, name="test-agent", max_turns=30, tools=[_screenshot_tool()], finish_tool=SIMPLE_FINISH_TOOL
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run(_image_task())

    assert finish_params is not None
    assert client.rejected > 0
    # Each summary was written from accepted history, with its images.
    assert client.summary_image_counts
    assert all(0 < count <= client.limit for count in client.summary_image_counts)
    assert len(history) == len(client.summary_image_counts) + 1
    triggers = [msg.trigger for messages in history for msg in messages if isinstance(msg, SummaryMessage)]
    assert triggers == ["image_count"] * len(client.summary_image_counts)


async def test_compaction_required_with_no_turn_to_drop_propagates_the_original_error() -> None:
    client = MockLLMClient(
        [_text_response("First step"), CompactionRequiredError("too many images", reason="image_count")]
    )
    agent = Agent(client=client, name="test-agent", max_turns=5, tools=[], finish_tool=SIMPLE_FINISH_TOOL)

    with pytest.raises(CompactionRequiredError, match="too many images"):
        async with agent.session() as session:
            await session.run(_image_task())

    assert client.call_count == 2


async def test_compaction_required_after_compacting_propagates() -> None:
    client = MockLLMClient(
        [
            _text_response("First step"),
            _text_response("Second step"),
            CompactionRequiredError("request too large", reason="request_size"),
            _text_response("Summary of the work so far."),
            CompactionRequiredError("still too large", reason="request_size"),
        ]
    )
    agent = Agent(client=client, name="test-agent", max_turns=5, tools=[], finish_tool=SIMPLE_FINISH_TOOL)

    with pytest.raises(CompactionRequiredError, match="still too large"):
        async with agent.session() as session:
            await session.run(_image_task())


async def test_shared_subagent_normalizes_absolute_local_output_and_rejects_directory() -> None:
    """A shared sub-agent reports a usable relative path and never endorses a directory."""
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    subagent_client = MockLLMClient([])
    subagent = Agent(
        client=subagent_client,
        name="shared-worker",
        tools=[LocalCodeExecToolProvider()],
        finish_tool=UNVALIDATED_FINISH_TOOL,
        share_parent_exec_env=True,
    )
    subagent_tool = subagent.to_tool()
    parent_provider = LocalCodeExecToolProvider()
    parent = Agent(
        client=MockLLMClient([]),
        name="parent",
        tools=[parent_provider, subagent_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with parent.session():
        await parent_provider.write_file_bytes("report.txt", b"report")
        assert parent_provider.temp_dir is not None
        (parent_provider.temp_dir / "artifacts").mkdir()
        absolute_report = str(parent_provider.temp_dir / "report.txt")
        subagent_client.responses.append(
            AssistantMessage(
                blocks=[
                    TextBlock(text="Done"),
                    ToolCall(
                        name=DEFAULT_FINISH_TOOL_NAME,
                        arguments=json.dumps({"reason": "done", "paths": [absolute_report, "artifacts"]}),
                        tool_call_id="call_finish",
                    ),
                ],
                token_usage=TokenUsage(input=100, answer=50),
            )
        )
        execution = subagent_tool.executor(SubAgentParams(task="produce outputs", input_files=[]))
        assert not isinstance(execution, ToolResult)
        result = await execution

    assert isinstance(result.content, str)
    assert "Files available in your environment: ['report.txt']" in result.content
    assert absolute_report not in result.content.split("Files available in your environment:", 1)[1]
    failed_outputs = result.content.split("Files that FAILED to transfer to your environment", 1)[1]
    assert "'artifacts':" in failed_outputs


@pytest.mark.docker
async def test_shared_docker_subagent_repairs_and_validates_absolute_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared Docker outputs are repaired, normalized, and still constrained to regular files."""
    pytest.importorskip("docker")

    from stirrup.tools.code_backends.base import CommandResult
    from stirrup.tools.code_backends.docker import DEFAULT_WORKING_DIR, DockerCodeExecToolProvider

    mock_docker_client = MagicMock()
    mock_container = MagicMock()
    mock_container.short_id = "abc123"
    mock_docker_client.containers.run.return_value = mock_container

    declared_file = f"{DEFAULT_WORKING_DIR}/root-owned/report.txt"
    declared_directory = f"{DEFAULT_WORKING_DIR}/artifacts"
    traversal = f"{DEFAULT_WORKING_DIR}/nested/../escape.txt"
    subagent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    blocks=[
                        TextBlock(text="Done"),
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments=json.dumps(
                                {"reason": "done", "paths": [declared_file, declared_directory, traversal]}
                            ),
                            tool_call_id="call_finish",
                        ),
                    ],
                    token_usage=TokenUsage(input=100, answer=50),
                )
            ]
        ),
        name="shared-docker-worker",
        tools=[DockerCodeExecToolProvider.from_image("python:3.12-slim")],
        finish_tool=UNVALIDATED_FINISH_TOOL,
        share_parent_exec_env=True,
    )
    subagent_tool = subagent.to_tool()
    parent_provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)
    parent = Agent(
        client=MockLLMClient([]),
        name="docker-parent",
        tools=[parent_provider, subagent_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    with (
        patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
        patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
    ):
        mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

        async with parent.session():
            assert parent_provider.temp_dir is not None
            locked_parent = parent_provider.temp_dir / "root-owned"
            locked_parent.mkdir()
            (locked_parent / "report.txt").write_bytes(b"report")
            locked_parent.chmod(0)
            (parent_provider.temp_dir / "artifacts").mkdir()

            async def repair_access(cmd: str, *, timeout: int | None = None) -> CommandResult:  # noqa: ARG001
                locked_parent.chmod(0o700)
                return CommandResult(exit_code=0, stdout="", stderr="")

            monkeypatch.setattr(parent_provider, "_run_command_unchecked", repair_access)
            execution = subagent_tool.executor(SubAgentParams(task="produce outputs", input_files=[]))
            assert not isinstance(execution, ToolResult)
            result = await execution

    assert isinstance(result.content, str)
    available_outputs = result.content.split("Files available in your environment:", 1)[1]
    assert "['root-owned/report.txt']" in available_outputs
    assert declared_file not in available_outputs
    failed_outputs = result.content.split("Files that FAILED to transfer to your environment", 1)[1]
    assert f"'{declared_directory}':" in failed_outputs
    assert f"'{traversal}': 'Output source path contains traversal" in result.content


async def test_owned_subagent_without_parent_reports_declared_output_failure() -> None:
    """A directly invoked owned sub-agent cannot silently drop declared outputs."""
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": ["report.txt"]}',
                    tool_call_id="call_finish",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]
    subagent = Agent(
        client=MockLLMClient(responses),
        name="owned-worker",
        tools=[LocalCodeExecToolProvider()],
        finish_tool=UNVALIDATED_FINISH_TOOL,
    )

    execution = subagent.to_tool().executor(SubAgentParams(task="produce output", input_files=[]))
    assert not isinstance(execution, ToolResult)
    result = await execution

    assert "Files available in your environment" not in result.content
    assert "Files that FAILED to transfer to your environment" in result.content
    assert "No parent execution environment is available for transfer" in result.content


async def test_root_agent_saves_declared_outputs_and_records_failures(tmp_path: Path) -> None:
    """Output transfer runs at session exit: saved files land in output_dir and
    failures are recorded on last_output_files_result, not silently dropped.

    The failing path exists at finish time (so the finish tool accepts it) but
    uses a traversal spelling that the transfer rejects — the seam where
    failure surfacing actually matters.
    """
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="Done"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": ["real.txt", "nested/../sneaky.txt"]}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
            request_start_time=100.0,
            request_end_time=100.4,
        )
    ]

    provider = LocalCodeExecToolProvider()
    agent = Agent(
        client=MockLLMClient(responses),
        name="test-agent",
        max_turns=3,
        tools=[provider],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    output_dir = tmp_path / "outputs"
    async with agent.session(output_dir=output_dir) as session:
        await provider.write_file_bytes("real.txt", b"data")
        await provider.write_file_bytes("sneaky.txt", b"sneaky")
        await provider.write_file_bytes("nested/anchor.txt", b"")
        finish_params, _, _ = await session.run([SystemMessage(content="sys"), UserMessage(content="task")])

    assert finish_params is not None
    assert (output_dir / "real.txt").read_bytes() == b"data"
    assert not (output_dir / "sneaky.txt").exists()

    result = session.last_output_files_result
    assert result is not None
    assert [saved.source_path for saved in result.saved] == ["real.txt"]
    assert "traversal" in result.failed["nested/../sneaky.txt"]


async def test_root_session_resets_stale_output_result(tmp_path: Path) -> None:
    """A later root run with no declared outputs must not expose the previous
    run's last_output_files_result."""
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    responses = [
        AssistantMessage(
            blocks=[
                TextBlock(text="first"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": ["real.txt"]}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            blocks=[
                TextBlock(text="second"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": []}',
                    tool_call_id="call_2",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    provider = LocalCodeExecToolProvider()
    agent = Agent(
        client=MockLLMClient(responses),
        name="test-agent",
        max_turns=3,
        tools=[provider],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    output_dir = tmp_path / "outputs"

    async with agent.session(output_dir=output_dir) as session:
        await provider.write_file_bytes("real.txt", b"data")
        await session.run([SystemMessage(content="sys"), UserMessage(content="task")])
    completed_session = session
    completed_result = session.last_output_files_result
    assert completed_result is not None

    async with agent.session(output_dir=output_dir) as session:
        await session.run([SystemMessage(content="sys"), UserMessage(content="task")])
    assert session.last_output_files_result is None
    assert completed_session.last_output_files_result is completed_result


async def test_failed_reused_session_does_not_export_previous_finish_paths(tmp_path: Path) -> None:
    """Only finish parameters produced by the current session may drive output saving."""
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    responses: list[AssistantMessage | Exception] = [
        AssistantMessage(
            blocks=[
                TextBlock(text="first"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": ["report.txt"]}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        RuntimeError("second session failed before finish"),
    ]
    provider = LocalCodeExecToolProvider()
    agent = Agent(
        client=MockLLMClient(responses),
        name="test-agent",
        max_turns=3,
        tools=[provider],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    output_dir = tmp_path / "outputs"

    async with agent.session(output_dir=output_dir, cache_on_interrupt=False) as session:
        await provider.write_file_bytes("report.txt", b"first")
        await session.run([SystemMessage(content="sys"), UserMessage(content="first")])

    with pytest.raises(RuntimeError, match="failed before finish"):
        async with agent.session(output_dir=output_dir, cache_on_interrupt=False) as failed_session:
            await provider.write_file_bytes("report.txt", b"second")
            await failed_session.run([SystemMessage(content="sys"), UserMessage(content="second")])

    assert (output_dir / "report.txt").read_bytes() == b"first"
    assert failed_session.last_output_files_result is None


async def test_failed_second_run_in_same_session_does_not_reuse_first_finish(tmp_path: Path) -> None:
    """Each run must replace the session's pending finish state before doing work."""
    from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

    responses: list[AssistantMessage | Exception] = [
        AssistantMessage(
            blocks=[
                TextBlock(text="first"),
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "done", "paths": ["report.txt"]}',
                    tool_call_id="call_1",
                ),
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        RuntimeError("second run failed before finish"),
    ]
    provider = LocalCodeExecToolProvider()
    agent = Agent(
        client=MockLLMClient(responses),
        name="test-agent",
        max_turns=3,
        tools=[provider],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    output_dir = tmp_path / "outputs"

    with pytest.raises(RuntimeError, match="failed before finish"):
        async with agent.session(output_dir=output_dir, cache_on_interrupt=False) as session:
            await provider.write_file_bytes("report.txt", b"data")
            await session.run([SystemMessage(content="sys"), UserMessage(content="first")])
            await session.run([SystemMessage(content="sys"), UserMessage(content="second")])

    assert not (output_dir / "report.txt").exists()
    assert session.last_output_files_result is None


def test_default_tools_returns_fresh_instances() -> None:
    """Each call must build new providers so concurrent sessions never share one."""
    first = default_tools()
    second = default_tools()

    assert [type(tool) for tool in first] == [type(tool) for tool in second]
    assert all(a is not b for a, b in zip(first, second, strict=True))


def test_agents_do_not_share_default_tool_instances() -> None:
    """The default path must not hand two Agents the same providers.

    Providers hold per-session state, so a shared instance lets one session's teardown
    destroy another's execution environment.
    """
    first = Agent(client=MockLLMClient([]), name="first")
    second = Agent(client=MockLLMClient([]), name="second")

    assert [type(tool) for tool in first._tools] == [type(tool) for tool in second._tools]  # noqa: SLF001
    assert all(a is not b for a, b in zip(first._tools, second._tools, strict=True))  # noqa: SLF001


async def test_reused_agent_session_does_not_overwrite_second_task_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exiting a session must clear cached run state so a later session cannot overwrite another task's cache."""
    from stirrup.core.cache import CacheManager, compute_task_hash

    monkeypatch.setattr("stirrup.core.cache.DEFAULT_CACHE_DIR", tmp_path)

    cache_manager = CacheManager(cache_base_dir=tmp_path)
    task2_prompt = "second cached task"
    task2_hash = compute_task_hash(task2_prompt)
    task2_state = CacheState(
        msgs=[
            UserMessage(content=task2_prompt),
            AssistantMessage(
                blocks=[TextBlock(text="task 2 progress")],
                token_usage=TokenUsage(input=20, answer=10),
            ),
        ],
        full_msg_history=[],
        task_hash=task2_hash,
        agent_name="reused-agent",
    )
    cache_manager.save_state(task2_hash, task2_state)

    agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    blocks=[TextBlock(text="task 1 step")],
                    token_usage=TokenUsage(input=10, answer=5),
                ),
            ]
        ),
        name="reused-agent",
        max_turns=1,
        tools=[],
    )

    # Session 1 stops at max_turns without finishing, leaving cache for task 1
    async with agent.session(cache_on_interrupt=True) as session:
        finish_params, _, _ = await session.run("first task")
        assert finish_params is None

    assert agent._current_task_hash is None  # noqa: SLF001
    assert agent._current_run_state is None  # noqa: SLF001

    # Session 2 resumes task 2, which is already at max_turns and exits before entering the loop
    async with agent.session(resume=True, cache_on_interrupt=True) as session:
        finish_params, _, _ = await session.run(task2_prompt)
        assert finish_params is None

    restored_task2 = cache_manager.load_state(task2_hash)
    assert restored_task2 is not None
    assert restored_task2.task_hash == task2_hash
    assert restored_task2.msgs[0].content == task2_prompt


async def test_second_run_in_same_session_does_not_overwrite_second_task_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Starting a new run() in the same session must clear the previous run's cached state."""
    from stirrup.core.cache import CacheManager, compute_task_hash

    monkeypatch.setattr("stirrup.core.cache.DEFAULT_CACHE_DIR", tmp_path)

    cache_manager = CacheManager(cache_base_dir=tmp_path)
    task2_prompt = "second cached task in same session"
    task2_hash = compute_task_hash(task2_prompt)
    task2_state = CacheState(
        msgs=[
            UserMessage(content=task2_prompt),
            AssistantMessage(
                blocks=[TextBlock(text="task 2 progress")],
                token_usage=TokenUsage(input=20, answer=10),
            ),
        ],
        full_msg_history=[],
        task_hash=task2_hash,
        agent_name="same-session-agent",
    )
    cache_manager.save_state(task2_hash, task2_state)

    agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    blocks=[
                        TextBlock(text="finished task 1"),
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments='{"reason": "done", "paths": []}',
                            tool_call_id="call_1",
                        ),
                    ],
                    token_usage=TokenUsage(input=10, answer=5),
                ),
            ]
        ),
        name="same-session-agent",
        max_turns=1,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(resume=True, clear_cache_on_success=False, cache_on_interrupt=True) as session:
        first_finish, _, _ = await session.run("first task")
        assert first_finish is not None
        second_finish, _, _ = await session.run(task2_prompt)
        assert second_finish is None

    restored_task2 = cache_manager.load_state(task2_hash)
    assert restored_task2 is not None
    assert restored_task2.task_hash == task2_hash
    assert restored_task2.msgs[0].content == task2_prompt
