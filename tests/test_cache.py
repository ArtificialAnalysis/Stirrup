"""Unit tests for CacheManager persistence and metadata inspection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stirrup.core.cache import CacheManager, CacheState
from stirrup.core.models import (
    AssistantMessage,
    SummaryMessage,
    TextBlock,
    TokenUsage,
    ToolMessage,
    UserMessage,
)


def _assistant_msg(text: str) -> AssistantMessage:
    return AssistantMessage(
        blocks=[TextBlock(text=text)],
        token_usage=TokenUsage(input=10, answer=5),
    )


def test_save_state_serialization_failure_preserves_existing_state(tmp_path: Path) -> None:
    """A failed JSON dump must not truncate or corrupt an existing valid state.json."""
    cache_manager = CacheManager(cache_base_dir=tmp_path)
    task_hash = "valid_task"

    valid_state = CacheState(
        msgs=[UserMessage(content="do work"), _assistant_msg("progress")],
        full_msg_history=[],
        task_hash=task_hash,
        agent_name="worker",
    )
    cache_manager.save_state(task_hash, valid_state)

    bad_state = CacheState(
        msgs=[UserMessage(content="do work"), _assistant_msg("progress")],
        full_msg_history=[],
        run_metadata_by_turn={"turn-1": {"custom": [Path("/tmp/not-json-serializable")]}},
        task_hash=task_hash,
        agent_name="worker",
    )

    with pytest.raises(TypeError):
        cache_manager.save_state(task_hash, bad_state)

    restored = cache_manager.load_state(task_hash)
    assert restored is not None
    assert restored.task_hash == task_hash
    assert restored.agent_name == "worker"
    assert len(restored.msgs) == 2
    assert not (tmp_path / task_hash / "state.json.tmp").exists()


def test_save_state_to_dict_failure_preserves_existing_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception in state.to_dict() must leave an existing state.json untouched."""
    cache_manager = CacheManager(cache_base_dir=tmp_path)
    task_hash = "existing_task"

    valid_state = CacheState(
        msgs=[UserMessage(content="keep me")],
        full_msg_history=[],
        task_hash=task_hash,
        agent_name="worker",
    )
    cache_manager.save_state(task_hash, valid_state)

    def _failing_to_dict(_self: CacheState) -> dict:
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(CacheState, "to_dict", _failing_to_dict)

    with pytest.raises(RuntimeError, match="serialization failed"):
        cache_manager.save_state(task_hash, valid_state)

    restored = cache_manager.load_state(task_hash)
    assert restored is not None
    assert restored.task_hash == task_hash
    assert len(restored.msgs) == 1
    assert not (tmp_path / task_hash / "state.json.tmp").exists()


def test_get_cache_info_derives_turn_count_from_history(tmp_path: Path) -> None:
    """get_cache_info() should report accepted assistant turns across history and active msgs."""
    cache_manager = CacheManager(cache_base_dir=tmp_path)

    multi_turn_state = CacheState(
        full_msg_history=[
            [
                UserMessage(content="task"),
                _assistant_msg("turn 1"),
                ToolMessage(content="out 1", tool_call_id="c1", name="tool"),
                _assistant_msg("turn 2"),
            ]
        ],
        msgs=[
            SummaryMessage(content="summary"),
            _assistant_msg("turn 3"),
            UserMessage(content="continue"),
        ],
        task_hash="multi_turn",
        agent_name="researcher",
    )
    cache_manager.save_state("multi_turn", multi_turn_state)

    info = cache_manager.get_cache_info("multi_turn")
    assert info is not None
    assert info["task_hash"] == "multi_turn"
    assert info["turn"] == 3
    assert info["agent_name"] == "researcher"
    assert info["has_files"] is False

    turn_zero_state = CacheState(
        full_msg_history=[],
        msgs=[UserMessage(content="fresh")],
        task_hash="turn_zero",
        agent_name="researcher",
    )
    cache_manager.save_state("turn_zero", turn_zero_state)

    zero_info = cache_manager.get_cache_info("turn_zero")
    assert zero_info is not None
    assert zero_info["turn"] == 0


def test_get_cache_info_supports_legacy_turn_and_rejects_non_dict(tmp_path: Path) -> None:
    """get_cache_info() preserves legacy v0.1 turn fallback and handles malformed non-dict JSON."""
    cache_manager = CacheManager(cache_base_dir=tmp_path)

    legacy_dir = tmp_path / "legacy_task"
    legacy_dir.mkdir()
    (legacy_dir / "state.json").write_text(
        json.dumps(
            {
                "msgs": [{"role": "user", "kind": "user", "content": "task"}],
                "full_msg_history": [],
                "turn": 2,
                "task_hash": "legacy_task",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "agent_name": "legacy",
            }
        ),
        encoding="utf-8",
    )

    legacy_info = cache_manager.get_cache_info("legacy_task")
    assert legacy_info is not None
    assert legacy_info["turn"] == 2

    malformed_dir = tmp_path / "malformed"
    malformed_dir.mkdir()
    (malformed_dir / "state.json").write_text("[]", encoding="utf-8")
    assert cache_manager.get_cache_info("malformed") is None
