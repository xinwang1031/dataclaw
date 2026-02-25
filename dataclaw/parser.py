"""Parse Claude Code and Codex session JSONL files into structured conversations."""

import dataclasses
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .anonymizer import Anonymizer
from .secrets import redact_text

logger = logging.getLogger(__name__)

CLAUDE_SOURCE = "claude"
CODEX_SOURCE = "codex"
OPENCLAW_SOURCE = "openclaw"

CLAUDE_DIR = Path.home() / ".claude"
PROJECTS_DIR = CLAUDE_DIR / "projects"

CODEX_DIR = Path.home() / ".codex"
CODEX_SESSIONS_DIR = CODEX_DIR / "sessions"
CODEX_ARCHIVED_DIR = CODEX_DIR / "archived_sessions"
UNKNOWN_CODEX_CWD = "<unknown-cwd>"

OPENCLAW_DIR = Path.home() / ".openclaw" / "agents" / "main" / "sessions"

_CODEX_PROJECT_INDEX: dict[str, list[Path]] = {}
_OPENCLAW_PROJECT_INDEX: dict[str, list[Path]] = {}


def _iter_jsonl(filepath: Path):
    """Yield parsed JSON objects from a JSONL file, skipping blank/malformed lines."""
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def discover_projects() -> list[dict]:
    """Discover Claude Code, Codex, and OpenClaw projects with session counts."""
    projects = _discover_claude_projects()
    projects.extend(_discover_codex_projects())
    projects.extend(_discover_openclaw_projects())
    return sorted(projects, key=lambda p: (p["display_name"], p["source"]))


def _discover_claude_projects() -> list[dict]:
    if not PROJECTS_DIR.exists():
        return []

    projects = []
    for project_dir in sorted(PROJECTS_DIR.iterdir()):
        if not project_dir.is_dir():
            continue
        sessions = list(project_dir.glob("*.jsonl"))
        if not sessions:
            continue
        projects.append(
            {
                "dir_name": project_dir.name,
                "display_name": _build_project_name(project_dir.name),
                "session_count": len(sessions),
                "total_size_bytes": sum(f.stat().st_size for f in sessions),
                "source": CLAUDE_SOURCE,
            }
        )
    return projects


def _discover_codex_projects() -> list[dict]:
    index = _get_codex_project_index(refresh=True)
    projects = []
    for cwd, session_files in sorted(index.items()):
        if not session_files:
            continue
        projects.append(
            {
                "dir_name": cwd,
                "display_name": _build_codex_project_name(cwd),
                "session_count": len(session_files),
                "total_size_bytes": sum(f.stat().st_size for f in session_files),
                "source": CODEX_SOURCE,
            }
        )
    return projects


def _discover_openclaw_projects() -> list[dict]:
    index = _get_openclaw_project_index(refresh=True)
    projects = []
    for cwd, session_files in sorted(index.items()):
        if not session_files:
            continue
        projects.append(
            {
                "dir_name": cwd,
                "display_name": _build_openclaw_project_name(cwd),
                "session_count": len(session_files),
                "total_size_bytes": sum(f.stat().st_size for f in session_files),
                "source": OPENCLAW_SOURCE,
            }
        )
    return projects


def parse_project_sessions(
    project_dir_name: str,
    anonymizer: Anonymizer,
    include_thinking: bool = True,
    source: str = CLAUDE_SOURCE,
) -> list[dict]:
    """Parse all sessions for a project into structured dicts."""
    if source == CODEX_SOURCE:
        index = _get_codex_project_index()
        session_files = index.get(project_dir_name, [])
        sessions = []
        for session_file in session_files:
            parsed = _parse_codex_session_file(
                session_file,
                anonymizer=anonymizer,
                include_thinking=include_thinking,
                target_cwd=project_dir_name,
            )
            if parsed and parsed["messages"]:
                parsed["project"] = _build_codex_project_name(project_dir_name)
                parsed["source"] = CODEX_SOURCE
                sessions.append(parsed)
        return sessions

    if source == OPENCLAW_SOURCE:
        index = _get_openclaw_project_index()
        session_files = index.get(project_dir_name, [])
        sessions = []
        for session_file in session_files:
            parsed = _parse_openclaw_session_file(
                session_file,
                anonymizer=anonymizer,
                include_thinking=include_thinking,
            )
            if parsed and parsed["messages"]:
                parsed["project"] = _build_openclaw_project_name(project_dir_name)
                parsed["source"] = OPENCLAW_SOURCE
                sessions.append(parsed)
        return sessions

    project_path = PROJECTS_DIR / project_dir_name
    if not project_path.exists():
        return []

    sessions = []
    for session_file in sorted(project_path.glob("*.jsonl")):
        parsed = _parse_claude_session_file(session_file, anonymizer, include_thinking)
        if parsed and parsed["messages"]:
            parsed["project"] = _build_project_name(project_dir_name)
            parsed["source"] = CLAUDE_SOURCE
            sessions.append(parsed)
    return sessions


def _make_stats() -> dict[str, int]:
    return {
        "user_messages": 0,
        "assistant_messages": 0,
        "tool_uses": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }


def _make_session_result(
    metadata: dict[str, Any], messages: list[dict[str, Any]], stats: dict[str, int],
) -> dict[str, Any] | None:
    if not messages:
        return None
    # Strip internal IDs (tool_use_id, call_id) from tool_uses before export
    for msg in messages:
        for tu in msg.get("tool_uses", []):
            tu.pop("tool_use_id", None)
            tu.pop("call_id", None)
    return {
        "session_id": metadata["session_id"],
        "model": metadata["model"],
        "git_branch": metadata["git_branch"],
        "start_time": metadata["start_time"],
        "end_time": metadata["end_time"],
        "messages": messages,
        "stats": stats,
    }


def _parse_claude_session_file(
    filepath: Path, anonymizer: Anonymizer, include_thinking: bool = True
) -> dict | None:
    messages: list[dict[str, Any]] = []
    metadata = {
        "session_id": filepath.stem,
        "cwd": None,
        "git_branch": None,
        "claude_version": None,
        "model": None,
        "start_time": None,
        "end_time": None,
    }
    stats = _make_stats()

    try:
        for entry in _iter_jsonl(filepath):
            _process_entry(entry, messages, metadata, stats, anonymizer, include_thinking)
    except OSError:
        return None

    return _make_session_result(metadata, messages, stats)


def _parse_session_file(
    filepath: Path, anonymizer: Anonymizer, include_thinking: bool = True
) -> dict | None:
    """Backward-compatible alias for the Claude parser used by tests."""
    return _parse_claude_session_file(filepath, anonymizer, include_thinking)


@dataclasses.dataclass
class _CodexParseState:
    messages: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    stats: dict[str, int] = dataclasses.field(default_factory=_make_stats)
    pending_tool_uses: list[dict[str, str | None]] = dataclasses.field(default_factory=list)
    pending_thinking: list[str] = dataclasses.field(default_factory=list)
    raw_cwd: str = UNKNOWN_CODEX_CWD
    max_input_tokens: int = 0
    max_output_tokens: int = 0


def _parse_codex_session_file(
    filepath: Path,
    anonymizer: Anonymizer,
    include_thinking: bool,
    target_cwd: str,
) -> dict | None:
    state = _CodexParseState(
        metadata={
            "session_id": filepath.stem,
            "cwd": None,
            "git_branch": None,
            "model": None,
            "start_time": None,
            "end_time": None,
            "model_provider": None,
        },
    )

    try:
        for entry in _iter_jsonl(filepath):
            timestamp = _normalize_timestamp(entry.get("timestamp"))
            entry_type = entry.get("type")

            if entry_type == "session_meta":
                _handle_codex_session_meta(state, entry, filepath, anonymizer)
            elif entry_type == "turn_context":
                _handle_codex_turn_context(state, entry, anonymizer)
            elif entry_type == "response_item":
                _handle_codex_response_item(state, entry, anonymizer, include_thinking)
            elif entry_type == "event_msg":
                payload = entry.get("payload", {})
                event_type = payload.get("type")
                if event_type == "token_count":
                    _handle_codex_token_count(state, payload)
                elif event_type == "agent_reasoning" and include_thinking:
                    thinking = payload.get("text")
                    if isinstance(thinking, str) and thinking.strip():
                        state.pending_thinking.append(anonymizer.text(thinking.strip()))
                elif event_type == "user_message":
                    _handle_codex_user_message(state, payload, timestamp, anonymizer)
                elif event_type == "agent_message":
                    _handle_codex_agent_message(state, payload, timestamp, anonymizer, include_thinking)
    except OSError:
        return None

    state.stats["input_tokens"] = state.max_input_tokens
    state.stats["output_tokens"] = state.max_output_tokens

    if state.raw_cwd != target_cwd:
        return None

    _flush_codex_pending(state, timestamp=state.metadata["end_time"])

    if state.metadata["model"] is None:
        model_provider = state.metadata.get("model_provider")
        if isinstance(model_provider, str) and model_provider.strip():
            state.metadata["model"] = f"{model_provider}-codex"
        else:
            state.metadata["model"] = "codex-unknown"

    return _make_session_result(state.metadata, state.messages, state.stats)


def _handle_codex_session_meta(
    state: _CodexParseState, entry: dict[str, Any], filepath: Path,
    anonymizer: Anonymizer,
) -> None:
    payload = entry.get("payload", {})
    session_cwd = payload.get("cwd")
    if isinstance(session_cwd, str) and session_cwd.strip():
        state.raw_cwd = session_cwd
        if state.metadata["cwd"] is None:
            state.metadata["cwd"] = anonymizer.path(session_cwd)
    if state.metadata["session_id"] == filepath.stem:
        state.metadata["session_id"] = payload.get("id", state.metadata["session_id"])
    if state.metadata["model_provider"] is None:
        state.metadata["model_provider"] = payload.get("model_provider")
    git_info = payload.get("git", {})
    if isinstance(git_info, dict) and state.metadata["git_branch"] is None:
        state.metadata["git_branch"] = git_info.get("branch")


def _handle_codex_turn_context(
    state: _CodexParseState, entry: dict[str, Any], anonymizer: Anonymizer,
) -> None:
    payload = entry.get("payload", {})
    session_cwd = payload.get("cwd")
    if isinstance(session_cwd, str) and session_cwd.strip():
        state.raw_cwd = session_cwd
        if state.metadata["cwd"] is None:
            state.metadata["cwd"] = anonymizer.path(session_cwd)
    if state.metadata["model"] is None:
        model_name = payload.get("model")
        if isinstance(model_name, str) and model_name.strip():
            state.metadata["model"] = model_name


def _handle_codex_response_item(
    state: _CodexParseState, entry: dict[str, Any], anonymizer: Anonymizer,
    include_thinking: bool,
) -> None:
    payload = entry.get("payload", {})
    item_type = payload.get("type")
    if item_type == "function_call":
        tool_name = payload.get("name")
        call_id = payload.get("call_id")
        args_data = _parse_codex_tool_arguments(payload.get("arguments"))
        state.pending_tool_uses.append(
            {
                "tool": tool_name,
                "call_id": call_id,
                "input": _summarize_tool_input(tool_name, args_data, anonymizer),
            }
        )
    elif item_type == "function_call_output":
        call_id = payload.get("call_id")
        output = payload.get("output", "")
        if isinstance(output, str):
            output = _redact_and_truncate_output(output, anonymizer)
        else:
            output = _redact_and_truncate_output(str(output), anonymizer)
        # Match to pending tool_use by call_id
        matched = False
        for tu in state.pending_tool_uses:
            if tu.get("call_id") == call_id:
                tu["output"] = output
                matched = True
                break
        if not matched:
            # Also check already-flushed messages
            for msg in reversed(state.messages):
                if msg.get("role") == "assistant":
                    for tu in msg.get("tool_uses", []):
                        if tu.get("call_id") == call_id:
                            tu["output"] = output
                            matched = True
                            break
                    if matched:
                        break
    elif item_type == "reasoning" and include_thinking:
        for summary in payload.get("summary", []):
            if not isinstance(summary, dict):
                continue
            text = summary.get("text")
            if isinstance(text, str) and text.strip():
                state.pending_thinking.append(anonymizer.text(text.strip()))


def _handle_codex_token_count(state: _CodexParseState, payload: dict[str, Any]) -> None:
    info = payload.get("info", {})
    if isinstance(info, dict):
        total_usage = info.get("total_token_usage", {})
        if isinstance(total_usage, dict):
            input_tokens = _safe_int(total_usage.get("input_tokens"))
            cached_tokens = _safe_int(total_usage.get("cached_input_tokens"))
            output_tokens = _safe_int(total_usage.get("output_tokens"))
            state.max_input_tokens = max(state.max_input_tokens, input_tokens + cached_tokens)
            state.max_output_tokens = max(state.max_output_tokens, output_tokens)


def _handle_codex_user_message(
    state: _CodexParseState, payload: dict[str, Any],
    timestamp: str | None, anonymizer: Anonymizer,
) -> None:
    _flush_codex_pending(state, timestamp)
    content = payload.get("message")
    if isinstance(content, str) and content.strip():
        state.messages.append(
            {
                "role": "user",
                "content": anonymizer.text(content.strip()),
                "timestamp": timestamp,
            }
        )
        state.stats["user_messages"] += 1
        _update_time_bounds(state.metadata, timestamp)


def _handle_codex_agent_message(
    state: _CodexParseState, payload: dict[str, Any],
    timestamp: str | None, anonymizer: Anonymizer, include_thinking: bool,
) -> None:
    content = payload.get("message")
    msg: dict[str, Any] = {"role": "assistant"}
    if isinstance(content, str) and content.strip():
        msg["content"] = anonymizer.text(content.strip())
    if state.pending_thinking and include_thinking:
        msg["thinking"] = "\n\n".join(state.pending_thinking)
    if state.pending_tool_uses:
        msg["tool_uses"] = list(state.pending_tool_uses)

    if len(msg) > 1:
        msg["timestamp"] = timestamp
        state.messages.append(msg)
        state.stats["assistant_messages"] += 1
        state.stats["tool_uses"] += len(msg.get("tool_uses", []))
        _update_time_bounds(state.metadata, timestamp)

    state.pending_tool_uses.clear()
    state.pending_thinking.clear()


def _flush_codex_pending(state: _CodexParseState, timestamp: str | None) -> None:
    if not state.pending_tool_uses and not state.pending_thinking:
        return

    msg: dict[str, Any] = {"role": "assistant", "timestamp": timestamp}
    if state.pending_thinking:
        msg["thinking"] = "\n\n".join(state.pending_thinking)
    if state.pending_tool_uses:
        msg["tool_uses"] = list(state.pending_tool_uses)

    state.messages.append(msg)
    state.stats["assistant_messages"] += 1
    state.stats["tool_uses"] += len(msg.get("tool_uses", []))
    _update_time_bounds(state.metadata, timestamp)

    state.pending_tool_uses.clear()
    state.pending_thinking.clear()


def _parse_codex_tool_arguments(arguments: Any) -> Any:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
        return parsed
    return arguments


def _update_time_bounds(metadata: dict[str, Any], timestamp: str | None) -> None:
    if timestamp is None:
        return
    if metadata["start_time"] is None:
        metadata["start_time"] = timestamp
    metadata["end_time"] = timestamp


def _safe_int(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    return 0


def _get_codex_project_index(refresh: bool = False) -> dict[str, list[Path]]:
    global _CODEX_PROJECT_INDEX
    if refresh or not _CODEX_PROJECT_INDEX:
        _CODEX_PROJECT_INDEX = _build_codex_project_index()
    return _CODEX_PROJECT_INDEX


def _build_codex_project_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for session_file in _iter_codex_session_files():
        cwd = _extract_codex_cwd(session_file) or UNKNOWN_CODEX_CWD
        index.setdefault(cwd, []).append(session_file)
    return index


def _iter_codex_session_files() -> list[Path]:
    files: list[Path] = []
    if CODEX_SESSIONS_DIR.exists():
        files.extend(sorted(CODEX_SESSIONS_DIR.rglob("*.jsonl")))
    if CODEX_ARCHIVED_DIR.exists():
        files.extend(sorted(CODEX_ARCHIVED_DIR.glob("*.jsonl")))
    return files


def _extract_codex_cwd(session_file: Path) -> str | None:
    try:
        for entry in _iter_jsonl(session_file):
            if entry.get("type") in ("session_meta", "turn_context"):
                cwd = entry.get("payload", {}).get("cwd")
                if isinstance(cwd, str) and cwd.strip():
                    return cwd
    except OSError:
        return None
    return None


def _build_codex_project_name(cwd: str) -> str:
    if cwd == UNKNOWN_CODEX_CWD:
        return "codex:unknown"
    return f"codex:{Path(cwd).name or cwd}"


def _build_openclaw_project_name(cwd: str) -> str:
    if cwd == UNKNOWN_CODEX_CWD:
        return "openclaw:unknown"
    return f"openclaw:{Path(cwd).name or cwd}"


def _get_openclaw_project_index(refresh: bool = False) -> dict[str, list[Path]]:
    global _OPENCLAW_PROJECT_INDEX
    if refresh or not _OPENCLAW_PROJECT_INDEX:
        _OPENCLAW_PROJECT_INDEX = _build_openclaw_project_index()
    return _OPENCLAW_PROJECT_INDEX


def _build_openclaw_project_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    if not OPENCLAW_DIR.exists():
        return index
    for session_file in sorted(OPENCLAW_DIR.glob("*.jsonl")):
        cwd = _extract_openclaw_cwd(session_file) or UNKNOWN_CODEX_CWD
        index.setdefault(cwd, []).append(session_file)
    return index


def _extract_openclaw_cwd(session_file: Path) -> str | None:
    try:
        for entry in _iter_jsonl(session_file):
            if entry.get("type") == "session":
                cwd = entry.get("cwd")
                if isinstance(cwd, str) and cwd.strip():
                    return cwd
    except OSError:
        return None
    return None


def _parse_openclaw_session_file(
    filepath: Path,
    anonymizer: Anonymizer,
    include_thinking: bool = True,
) -> dict | None:
    """Parse an OpenClaw session JSONL file into a structured dict.

    OpenClaw JSONL format:
    - type:"session" — session header with id, cwd
    - type:"model_change" — model info with provider, modelId
    - type:"message" + role:"user" — user messages
    - type:"message" + role:"assistant" — assistant messages with toolCall blocks
    - type:"message" + role:"toolResult" — tool outputs matched by toolCallId
    - type:"compaction", "thinking_level_change", "custom" — skipped
    """
    messages: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "session_id": filepath.stem,
        "cwd": None,
        "git_branch": None,
        "model": None,
        "start_time": None,
        "end_time": None,
    }
    stats = _make_stats()

    # Track pending tool_uses for matching toolResult messages
    # Maps toolCallId → tool_use dict in messages
    tool_call_index: dict[str, dict[str, Any]] = {}

    try:
        for entry in _iter_jsonl(filepath):
            entry_type = entry.get("type")
            timestamp = _normalize_timestamp(entry.get("timestamp"))

            if entry_type == "session":
                # Session header
                metadata["session_id"] = entry.get("id", metadata["session_id"])
                cwd = entry.get("cwd")
                if isinstance(cwd, str) and cwd.strip() and metadata["cwd"] is None:
                    metadata["cwd"] = anonymizer.path(cwd)

            elif entry_type == "model_change":
                if metadata["model"] is None:
                    model_id = entry.get("modelId")
                    if isinstance(model_id, str) and model_id.strip():
                        metadata["model"] = model_id

            elif entry_type == "message":
                msg_data = entry.get("message", {})
                role = msg_data.get("role")

                if role == "user":
                    _handle_openclaw_user_message(
                        msg_data, messages, metadata, stats,
                        anonymizer, timestamp,
                    )
                elif role == "assistant":
                    _handle_openclaw_assistant_message(
                        msg_data, messages, metadata, stats,
                        anonymizer, include_thinking, timestamp,
                        tool_call_index,
                    )
                elif role == "toolResult":
                    _handle_openclaw_tool_result(
                        msg_data, messages, tool_call_index,
                        anonymizer, timestamp, metadata,
                    )
            # Skip: compaction, thinking_level_change, custom, etc.
    except OSError:
        return None

    return _make_session_result(metadata, messages, stats)


def _handle_openclaw_user_message(
    msg_data: dict[str, Any],
    messages: list[dict[str, Any]],
    metadata: dict[str, Any],
    stats: dict[str, int],
    anonymizer: Anonymizer,
    timestamp: str | None,
) -> None:
    """Handle an OpenClaw user message."""
    content = msg_data.get("content", [])
    if isinstance(content, list):
        text_parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        text = "\n".join(text_parts)
    elif isinstance(content, str):
        text = content
    else:
        return

    if not text or not text.strip():
        return

    messages.append({
        "role": "user",
        "content": anonymizer.text(text),
        "timestamp": timestamp,
    })
    stats["user_messages"] += 1
    _update_time_bounds(metadata, timestamp)


def _handle_openclaw_assistant_message(
    msg_data: dict[str, Any],
    messages: list[dict[str, Any]],
    metadata: dict[str, Any],
    stats: dict[str, int],
    anonymizer: Anonymizer,
    include_thinking: bool,
    timestamp: str | None,
    tool_call_index: dict[str, dict[str, Any]],
) -> None:
    """Handle an OpenClaw assistant message."""
    content_blocks = msg_data.get("content", [])
    if not isinstance(content_blocks, list):
        return

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_uses: list[dict[str, Any]] = []

    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")

        if block_type == "text":
            text = block.get("text", "").strip()
            if text:
                text_parts.append(anonymizer.text(text))
        elif block_type == "thinking" and include_thinking:
            thinking = block.get("thinking", "").strip()
            if thinking:
                thinking_parts.append(anonymizer.text(thinking))
        elif block_type == "toolCall":
            tool_call_id = block.get("id")
            tool_name = block.get("name")
            args_data = block.get("arguments", {})
            if isinstance(args_data, str):
                try:
                    args_data = json.loads(args_data)
                except json.JSONDecodeError:
                    pass
            tu: dict[str, Any] = {
                "tool": tool_name,
                "tool_use_id": tool_call_id,
                "input": _summarize_tool_input(tool_name, args_data, anonymizer),
            }
            tool_uses.append(tu)
            if tool_call_id:
                tool_call_index[tool_call_id] = tu

    if not text_parts and not tool_uses and not thinking_parts:
        return

    msg: dict[str, Any] = {"role": "assistant"}
    if text_parts:
        msg["content"] = "\n\n".join(text_parts)
    if thinking_parts:
        msg["thinking"] = "\n\n".join(thinking_parts)
    if tool_uses:
        msg["tool_uses"] = tool_uses
    msg["timestamp"] = timestamp

    messages.append(msg)
    stats["assistant_messages"] += 1
    stats["tool_uses"] += len(tool_uses)

    # Extract usage
    usage = msg_data.get("usage", {})
    if isinstance(usage, dict):
        stats["input_tokens"] += _safe_int(usage.get("input")) + _safe_int(usage.get("cacheRead"))
        stats["output_tokens"] += _safe_int(usage.get("output"))

    # Extract model
    model = msg_data.get("model")
    if isinstance(model, str) and model.strip() and metadata["model"] is None:
        metadata["model"] = model

    _update_time_bounds(metadata, timestamp)


def _handle_openclaw_tool_result(
    msg_data: dict[str, Any],
    messages: list[dict[str, Any]],
    tool_call_index: dict[str, dict[str, Any]],
    anonymizer: Anonymizer,
    timestamp: str | None,
    metadata: dict[str, Any],
) -> None:
    """Handle an OpenClaw toolResult message — attach output to the matching tool_use."""
    tool_call_id = msg_data.get("toolCallId")
    content = msg_data.get("content", [])
    is_error = msg_data.get("isError", False)

    # Extract text from content
    if isinstance(content, list):
        text_parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        output_text = "\n".join(text_parts)
    elif isinstance(content, str):
        output_text = content
    else:
        output_text = str(content)

    output_text = _redact_and_truncate_output(output_text, anonymizer)

    # Match to tool_use by toolCallId
    if tool_call_id and tool_call_id in tool_call_index:
        tool_call_index[tool_call_id]["output"] = output_text
        if is_error:
            tool_call_index[tool_call_id]["is_error"] = True
    else:
        # Fallback: attach to last assistant message's last tool_use without output
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("tool_uses"):
                for tu in msg["tool_uses"]:
                    if "output" not in tu:
                        tu["output"] = output_text
                        if is_error:
                            tu["is_error"] = True
                        break
                break

    _update_time_bounds(metadata, timestamp)


def _process_entry(
    entry: dict[str, Any],
    messages: list[dict[str, Any]],
    metadata: dict[str, Any],
    stats: dict[str, int],
    anonymizer: Anonymizer,
    include_thinking: bool,
) -> None:
    entry_type = entry.get("type")

    if metadata["cwd"] is None and entry.get("cwd"):
        metadata["cwd"] = anonymizer.path(entry["cwd"])
        metadata["git_branch"] = entry.get("gitBranch")
        metadata["claude_version"] = entry.get("version")
        metadata["session_id"] = entry.get("sessionId", metadata["session_id"])

    timestamp = _normalize_timestamp(entry.get("timestamp"))

    if entry_type == "user":
        # Check for tool_result blocks first
        tool_results = _extract_tool_results(entry, anonymizer)
        if tool_results:
            # Attach tool outputs to the most recent assistant message's tool_uses
            _attach_tool_results(messages, tool_results)
            _update_time_bounds(metadata, timestamp)

        content = _extract_user_content(entry, anonymizer)
        if content is not None:
            messages.append({"role": "user", "content": content, "timestamp": timestamp})
            stats["user_messages"] += 1
            _update_time_bounds(metadata, timestamp)

    elif entry_type == "assistant":
        msg = _extract_assistant_content(entry, anonymizer, include_thinking)
        if msg:
            if metadata["model"] is None:
                metadata["model"] = entry.get("message", {}).get("model")
            usage = entry.get("message", {}).get("usage", {})
            stats["input_tokens"] += usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0)
            stats["output_tokens"] += usage.get("output_tokens", 0)
            stats["tool_uses"] += len(msg.get("tool_uses", []))
            msg["timestamp"] = timestamp
            messages.append(msg)
            stats["assistant_messages"] += 1
            _update_time_bounds(metadata, timestamp)


def _extract_user_content(entry: dict[str, Any], anonymizer: Anonymizer) -> str | None:
    msg_data = entry.get("message", {})
    content = msg_data.get("content", "")
    if isinstance(content, list):
        text_parts = [b.get("text", "") for b in content if b.get("type") == "text"]
        content = "\n".join(text_parts)
    if not content or not content.strip():
        return None
    return anonymizer.text(content)


def _extract_tool_results(entry: dict[str, Any], anonymizer: Anonymizer) -> list[dict[str, Any]]:
    """Extract tool_result blocks from a user entry (Claude Code format).

    In the Claude Messages API, tool results are sent as user messages with
    content blocks of type "tool_result". Each block contains:
    - tool_use_id: references the preceding tool_use
    - content: the tool output (string or list of content blocks)
    - is_error: optional boolean indicating an error result
    """
    msg_data = entry.get("message", {})
    content = msg_data.get("content", "")
    if not isinstance(content, list):
        return []

    results = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") != "tool_result":
            continue
        tool_use_id = block.get("tool_use_id")
        is_error = block.get("is_error", False)
        raw_content = block.get("content", "")

        # Content can be a string or a list of content blocks
        if isinstance(raw_content, list):
            text_parts = []
            for sub in raw_content:
                if isinstance(sub, dict) and sub.get("type") == "text":
                    text_parts.append(sub.get("text", ""))
            output_text = "\n".join(text_parts)
        else:
            output_text = str(raw_content)

        output_text = _redact_and_truncate_output(output_text, anonymizer)

        results.append({
            "tool_use_id": tool_use_id,
            "output": output_text,
            "is_error": is_error,
        })
    return results


def _extract_assistant_content(
    entry: dict[str, Any], anonymizer: Anonymizer, include_thinking: bool,
) -> dict[str, Any] | None:
    msg_data = entry.get("message", {})
    content_blocks = msg_data.get("content", [])
    if not isinstance(content_blocks, list):
        return None

    text_parts = []
    thinking_parts = []
    tool_uses = []

    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text", "").strip()
            if text:
                text_parts.append(anonymizer.text(text))
        elif block_type == "thinking" and include_thinking:
            thinking = block.get("thinking", "").strip()
            if thinking:
                thinking_parts.append(anonymizer.text(thinking))
        elif block_type == "tool_use":
            tool_uses.append({
                "tool": block.get("name"),
                "tool_use_id": block.get("id"),
                "input": _summarize_tool_input(block.get("name"), block.get("input", {}), anonymizer),
            })

    if not text_parts and not tool_uses and not thinking_parts:
        return None

    msg = {"role": "assistant"}
    if text_parts:
        msg["content"] = "\n\n".join(text_parts)
    if thinking_parts:
        msg["thinking"] = "\n\n".join(thinking_parts)
    if tool_uses:
        msg["tool_uses"] = tool_uses
    return msg


MAX_TOOL_INPUT_LENGTH = 300
MAX_TOOL_OUTPUT_LENGTH = 2000


def _redact_and_truncate(text: str, anonymizer: Anonymizer) -> str:
    """Redact secrets BEFORE truncating to avoid partial secret leaks."""
    text, _ = redact_text(text)
    return anonymizer.text(text[:MAX_TOOL_INPUT_LENGTH])


def _redact_and_truncate_output(text: str, anonymizer: Anonymizer) -> str:
    """Redact secrets in tool output BEFORE truncating."""
    text, _ = redact_text(text)
    return anonymizer.text(text[:MAX_TOOL_OUTPUT_LENGTH])


def _attach_tool_results(
    messages: list[dict[str, Any]], tool_results: list[dict[str, Any]]
) -> None:
    """Match tool_result blocks to preceding tool_use entries by tool_use_id."""
    if not messages or not tool_results:
        return

    # Build a lookup of tool_use_id → tool_use dict from recent assistant messages
    id_to_tool: dict[str, dict] = {}
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        for tu in msg.get("tool_uses", []):
            tid = tu.get("tool_use_id")
            if tid:
                id_to_tool[tid] = tu
        # Only look back to the most recent assistant message with tool_uses
        if id_to_tool:
            break

    for result in tool_results:
        tid = result.get("tool_use_id")
        if tid and tid in id_to_tool:
            id_to_tool[tid]["output"] = result["output"]
            if result.get("is_error"):
                id_to_tool[tid]["is_error"] = True
        elif messages:
            # Fallback: if we can't match by ID, append to last assistant msg
            for msg in reversed(messages):
                if msg.get("role") == "assistant" and msg.get("tool_uses"):
                    # Attach to last tool_use without output
                    for tu in msg["tool_uses"]:
                        if "output" not in tu:
                            tu["output"] = result["output"]
                            if result.get("is_error"):
                                tu["is_error"] = True
                            break
                    break


def _summarize_file_path(d: dict, a: Anonymizer) -> str:
    return a.path(d.get("file_path", d.get("path", "")))


def _summarize_write(d: dict, a: Anonymizer) -> str:
    return f"{a.path(d.get('file_path', d.get('path', '')))} ({len(d.get('content', ''))} chars)"


def _summarize_bash(d: dict, a: Anonymizer) -> str:
    return _redact_and_truncate(d.get("command", ""), a)


def _summarize_grep(d: dict, a: Anonymizer) -> str:
    pattern, _ = redact_text(d.get("pattern", ""))
    return f"pattern={a.text(pattern)} path={a.path(d.get('path', ''))}"


def _summarize_glob(d: dict, a: Anonymizer) -> str:
    return f"pattern={a.text(d.get('pattern', ''))} path={a.path(d.get('path', ''))}"


_TOOL_SUMMARIZERS: dict[str, Any] = {
    "read": _summarize_file_path,
    "edit": _summarize_file_path,
    "write": _summarize_write,
    "bash": _summarize_bash,
    "exec": _summarize_bash,
    "grep": _summarize_grep,
    "glob": _summarize_glob,
    "task": lambda d, a: _redact_and_truncate(d.get("prompt", ""), a),
    "websearch": lambda d, _: d.get("query", ""),
    "web_search": lambda d, _: d.get("query", ""),
    "webfetch": lambda d, _: d.get("url", ""),
    "web_fetch": lambda d, _: d.get("url", ""),
}


def _summarize_tool_input(tool_name: str | None, input_data: Any, anonymizer: Anonymizer) -> str:
    """Summarize tool input for export."""
    if not isinstance(input_data, dict):
        return _redact_and_truncate(str(input_data), anonymizer)

    name = tool_name.lower() if tool_name else ""
    summarizer = _TOOL_SUMMARIZERS.get(name)
    if summarizer is not None:
        return summarizer(input_data, anonymizer)
    return _redact_and_truncate(str(input_data), anonymizer)


def _normalize_timestamp(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()
    return None


def _build_project_name(dir_name: str) -> str:
    """Convert a hyphen-encoded project dir name to a human-readable name.

    Examples: '-Users-alice-Documents-myapp' -> 'myapp'
              '-home-bob-project' -> 'project'
              'standalone' -> 'standalone'
    """
    path = dir_name.replace("-", "/")
    path = path.lstrip("/")
    parts = path.split("/")
    common_dirs = {"Documents", "Downloads", "Desktop"}

    if len(parts) >= 2 and parts[0] == "Users":
        if len(parts) >= 4 and parts[2] in common_dirs:
            meaningful = parts[3:]
        elif len(parts) >= 3 and parts[2] not in common_dirs:
            meaningful = parts[2:]
        else:
            meaningful = []
    elif len(parts) >= 2 and parts[0] == "home":
        meaningful = parts[2:] if len(parts) > 2 else []
    else:
        meaningful = parts

    if meaningful:
        segments = dir_name.lstrip("-").split("-")
        prefix_parts = len(parts) - len(meaningful)
        return "-".join(segments[prefix_parts:]) or dir_name
    else:
        if len(parts) >= 2 and parts[0] in ("Users", "home"):
            if len(parts) == 2:
                return "~home"
            if len(parts) == 3 and parts[2] in common_dirs:
                return f"~{parts[2]}"
        return dir_name.strip("-") or "unknown"
