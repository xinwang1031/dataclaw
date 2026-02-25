"""Tests for dataclaw.parser — JSONL parsing and project discovery."""

import json
from pathlib import Path

import pytest

from dataclaw.parser import (
    _attach_tool_results,
    _build_project_name,
    _extract_assistant_content,
    _extract_tool_results,
    _extract_user_content,
    _normalize_timestamp,
    _parse_openclaw_session_file,
    _parse_session_file,
    _process_entry,
    _summarize_tool_input,
    discover_projects,
    parse_project_sessions,
)


# --- _build_project_name ---


class TestBuildProjectName:
    def test_documents_prefix(self):
        assert _build_project_name("-Users-alice-Documents-myproject") == "myproject"

    def test_home_prefix(self):
        assert _build_project_name("-home-bob-project") == "project"

    def test_standalone(self):
        assert _build_project_name("standalone") == "standalone"

    def test_deep_documents_path(self):
        result = _build_project_name("-Users-alice-Documents-work-repo")
        assert result == "work-repo"

    def test_downloads_prefix(self):
        assert _build_project_name("-Users-alice-Downloads-thing") == "thing"

    def test_desktop_prefix(self):
        assert _build_project_name("-Users-alice-Desktop-stuff") == "stuff"

    def test_bare_home(self):
        # /Users/alice -> just username, no project
        assert _build_project_name("-Users-alice") == "~home"

    def test_users_common_dir_only(self):
        # /Users/alice/Documents (no project after common dir)
        assert _build_project_name("-Users-alice-Documents") == "~Documents"

    def test_home_bare(self):
        assert _build_project_name("-home-bob") == "~home"

    def test_non_common_dir(self):
        # /Users/alice/code/myproject
        result = _build_project_name("-Users-alice-code-myproject")
        assert result == "code-myproject"

    def test_empty_string(self):
        # Empty string: path="" -> parts=[""] -> meaningful=[""] -> returns ""
        result = _build_project_name("")
        assert result == ""

    def test_linux_deep_path(self):
        assert _build_project_name("-home-bob-projects-app") == "projects-app"

    def test_hyphens_preserved_in_project_name(self):
        result = _build_project_name("-Users-alice-Documents-my-cool-project")
        assert result == "my-cool-project"


# --- _normalize_timestamp ---


class TestNormalizeTimestamp:
    def test_none(self):
        assert _normalize_timestamp(None) is None

    def test_string_passthrough(self):
        ts = "2025-01-15T10:00:00+00:00"
        assert _normalize_timestamp(ts) == ts

    def test_int_ms_to_iso(self):
        # 1706000000000 ms = 2024-01-23T09:33:20+00:00
        result = _normalize_timestamp(1706000000000)
        assert result is not None
        assert "2024" in result
        assert "T" in result

    def test_float_ms_to_iso(self):
        result = _normalize_timestamp(1706000000000.0)
        assert result is not None
        assert "T" in result

    def test_other_type_returns_none(self):
        assert _normalize_timestamp([1, 2, 3]) is None
        assert _normalize_timestamp({"ts": 123}) is None


# --- _summarize_tool_input ---


class TestSummarizeToolInput:
    def test_read_tool(self, mock_anonymizer):
        result = _summarize_tool_input("Read", {"file_path": "/tmp/test.py"}, mock_anonymizer)
        assert "test.py" in result

    def test_write_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "Write", {"file_path": "/tmp/test.py", "content": "abc"}, mock_anonymizer,
        )
        assert "test.py" in result
        assert "3 chars" in result

    def test_bash_tool(self, mock_anonymizer):
        result = _summarize_tool_input("Bash", {"command": "ls -la"}, mock_anonymizer)
        assert "ls -la" in result

    def test_grep_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "Grep", {"pattern": "TODO", "path": "/tmp"}, mock_anonymizer,
        )
        assert "pattern=" in result
        assert "path=" in result

    def test_glob_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "Glob", {"pattern": "*.py", "path": "/tmp"}, mock_anonymizer,
        )
        assert "pattern=" in result

    def test_task_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "Task", {"prompt": "Search for bugs"}, mock_anonymizer,
        )
        assert "Search for bugs" in result

    def test_websearch_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "WebSearch", {"query": "python async"}, mock_anonymizer,
        )
        assert "python async" in result

    def test_webfetch_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "WebFetch", {"url": "https://example.com"}, mock_anonymizer,
        )
        assert "https://example.com" in result

    def test_unknown_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "CustomTool", {"foo": "bar"}, mock_anonymizer,
        )
        assert "foo" in result or "bar" in result

    def test_edit_tool(self, mock_anonymizer):
        result = _summarize_tool_input(
            "Edit", {"file_path": "/tmp/test.py"}, mock_anonymizer,
        )
        assert "test.py" in result

    def test_none_tool_name(self, mock_anonymizer):
        result = _summarize_tool_input(None, {"data": "value"}, mock_anonymizer)
        assert isinstance(result, str)

    def test_non_dict_input(self, mock_anonymizer):
        result = _summarize_tool_input("Read", "just a string", mock_anonymizer)
        assert isinstance(result, str)


# --- _extract_user_content ---


class TestExtractUserContent:
    def test_string_content(self, mock_anonymizer):
        entry = {"message": {"content": "Fix the bug"}}
        result = _extract_user_content(entry, mock_anonymizer)
        assert result == "Fix the bug"

    def test_list_content(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": "World"},
                ]
            }
        }
        result = _extract_user_content(entry, mock_anonymizer)
        assert "Hello" in result
        assert "World" in result

    def test_empty_content(self, mock_anonymizer):
        entry = {"message": {"content": ""}}
        assert _extract_user_content(entry, mock_anonymizer) is None

    def test_whitespace_content(self, mock_anonymizer):
        entry = {"message": {"content": "   \n  "}}
        assert _extract_user_content(entry, mock_anonymizer) is None

    def test_missing_message(self, mock_anonymizer):
        entry = {}
        assert _extract_user_content(entry, mock_anonymizer) is None


# --- _extract_assistant_content ---


class TestExtractAssistantContent:
    def test_text_blocks(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {"type": "text", "text": "Here's the fix."},
                ]
            }
        }
        result = _extract_assistant_content(entry, mock_anonymizer, include_thinking=True)
        assert result is not None
        assert result["content"] == "Here's the fix."

    def test_thinking_included(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "Let me think..."},
                    {"type": "text", "text": "Done."},
                ]
            }
        }
        result = _extract_assistant_content(entry, mock_anonymizer, include_thinking=True)
        assert "thinking" in result
        assert "Let me think..." in result["thinking"]

    def test_thinking_excluded(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "Let me think..."},
                    {"type": "text", "text": "Done."},
                ]
            }
        }
        result = _extract_assistant_content(entry, mock_anonymizer, include_thinking=False)
        assert "thinking" not in result

    def test_tool_uses(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "Read",
                        "input": {"file_path": "/tmp/test.py"},
                    },
                ]
            }
        }
        result = _extract_assistant_content(entry, mock_anonymizer, include_thinking=True)
        assert result is not None
        assert len(result["tool_uses"]) == 1
        assert result["tool_uses"][0]["tool"] == "Read"

    def test_empty_content(self, mock_anonymizer):
        entry = {"message": {"content": []}}
        assert _extract_assistant_content(entry, mock_anonymizer, True) is None

    def test_non_list_content(self, mock_anonymizer):
        entry = {"message": {"content": "just a string"}}
        assert _extract_assistant_content(entry, mock_anonymizer, True) is None

    def test_non_dict_block_skipped(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    "not a dict",
                    {"type": "text", "text": "Valid."},
                ]
            }
        }
        result = _extract_assistant_content(entry, mock_anonymizer, True)
        assert result is not None
        assert result["content"] == "Valid."


# --- _process_entry ---


class TestProcessEntry:
    def _run(self, entry, anonymizer, include_thinking=True):
        messages = []
        metadata = {
            "session_id": "test", "cwd": None, "git_branch": None,
            "claude_version": None, "model": None,
            "start_time": None, "end_time": None,
        }
        stats = {
            "user_messages": 0, "assistant_messages": 0,
            "tool_uses": 0, "input_tokens": 0, "output_tokens": 0,
        }
        _process_entry(entry, messages, metadata, stats, anonymizer, include_thinking)
        return messages, metadata, stats

    def test_user_entry(self, mock_anonymizer, sample_user_entry):
        msgs, meta, stats = self._run(sample_user_entry, mock_anonymizer)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        assert stats["user_messages"] == 1
        assert meta["git_branch"] == "main"

    def test_assistant_entry(self, mock_anonymizer, sample_assistant_entry):
        msgs, meta, stats = self._run(sample_assistant_entry, mock_anonymizer)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert stats["assistant_messages"] == 1
        assert stats["input_tokens"] > 0
        assert stats["output_tokens"] > 0

    def test_unknown_type(self, mock_anonymizer):
        entry = {"type": "system", "message": {}}
        msgs, _, _ = self._run(entry, mock_anonymizer)
        assert len(msgs) == 0

    def test_metadata_extraction(self, mock_anonymizer, sample_user_entry):
        _, meta, _ = self._run(sample_user_entry, mock_anonymizer)
        assert meta["cwd"] is not None
        assert meta["claude_version"] == "1.0.0"
        assert meta["start_time"] is not None


# --- _parse_session_file ---


class TestParseSessionFile:
    def test_valid_jsonl(self, tmp_path, mock_anonymizer):
        f = tmp_path / "session.jsonl"
        entries = [
            {"type": "user", "timestamp": 1706000000000,
             "message": {"content": "Hello"}, "cwd": "/tmp/proj"},
            {"type": "assistant", "timestamp": 1706000001000,
             "message": {
                 "model": "claude-sonnet-4-20250514",
                 "content": [{"type": "text", "text": "Hi there!"}],
                 "usage": {"input_tokens": 10, "output_tokens": 5},
             }},
        ]
        f.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
        result = _parse_session_file(f, mock_anonymizer)
        assert result is not None
        assert len(result["messages"]) == 2
        assert result["model"] == "claude-sonnet-4-20250514"

    def test_malformed_lines_skipped(self, tmp_path, mock_anonymizer):
        f = tmp_path / "session.jsonl"
        f.write_text(
            '{"type":"user","timestamp":1706000000000,"message":{"content":"Hello"},"cwd":"/tmp"}\n'
            "not valid json\n"
            '{"type":"assistant","timestamp":1706000001000,"message":{"model":"m","content":[{"type":"text","text":"Hi"}],"usage":{"input_tokens":1,"output_tokens":1}}}\n'
        )
        result = _parse_session_file(f, mock_anonymizer)
        assert result is not None
        assert len(result["messages"]) == 2

    def test_empty_file(self, tmp_path, mock_anonymizer):
        f = tmp_path / "session.jsonl"
        f.write_text("")
        result = _parse_session_file(f, mock_anonymizer)
        assert result is None

    def test_oserror_returns_none(self, tmp_path, mock_anonymizer):
        f = tmp_path / "nonexistent.jsonl"
        result = _parse_session_file(f, mock_anonymizer)
        assert result is None

    def test_blank_lines_skipped(self, tmp_path, mock_anonymizer):
        f = tmp_path / "session.jsonl"
        f.write_text(
            "\n\n"
            '{"type":"user","timestamp":1706000000000,"message":{"content":"Hi"},"cwd":"/tmp"}\n'
            "\n"
        )
        result = _parse_session_file(f, mock_anonymizer)
        assert result is not None
        assert len(result["messages"]) == 1


# --- discover_projects + parse_project_sessions ---


class TestDiscoverProjects:
    def _disable_codex(self, tmp_path, monkeypatch):
        monkeypatch.setattr("dataclaw.parser.CODEX_SESSIONS_DIR", tmp_path / "no-codex-sessions")
        monkeypatch.setattr("dataclaw.parser.CODEX_ARCHIVED_DIR", tmp_path / "no-codex-archived")
        monkeypatch.setattr("dataclaw.parser._CODEX_PROJECT_INDEX", {})
        monkeypatch.setattr("dataclaw.parser.OPENCLAW_DIR", tmp_path / "no-openclaw")
        monkeypatch.setattr("dataclaw.parser._OPENCLAW_PROJECT_INDEX", {})

    def test_with_projects(self, tmp_path, monkeypatch, mock_anonymizer):
        self._disable_codex(tmp_path, monkeypatch)
        projects_dir = tmp_path / "projects"
        proj = projects_dir / "-Users-alice-Documents-myapp"
        proj.mkdir(parents=True)

        # Write a valid session file
        session = proj / "abc-123.jsonl"
        session.write_text(
            '{"type":"user","timestamp":1706000000000,"message":{"content":"Hi"},"cwd":"/tmp"}\n'
            '{"type":"assistant","timestamp":1706000001000,"message":{"model":"m","content":[{"type":"text","text":"Hey"}],"usage":{"input_tokens":1,"output_tokens":1}}}\n'
        )

        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", projects_dir)
        projects = discover_projects()
        assert len(projects) == 1
        assert projects[0]["display_name"] == "myapp"
        assert projects[0]["session_count"] == 1

    def test_no_projects_dir(self, tmp_path, monkeypatch):
        self._disable_codex(tmp_path, monkeypatch)
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", tmp_path / "nonexistent")
        assert discover_projects() == []

    def test_empty_project_dir(self, tmp_path, monkeypatch):
        self._disable_codex(tmp_path, monkeypatch)
        projects_dir = tmp_path / "projects"
        proj = projects_dir / "empty-project"
        proj.mkdir(parents=True)
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", projects_dir)
        assert discover_projects() == []

    def test_parse_project_sessions(self, tmp_path, monkeypatch, mock_anonymizer):
        self._disable_codex(tmp_path, monkeypatch)
        projects_dir = tmp_path / "projects"
        proj = projects_dir / "test-project"
        proj.mkdir(parents=True)

        session = proj / "session1.jsonl"
        session.write_text(
            '{"type":"user","timestamp":1706000000000,"message":{"content":"Hello"},"cwd":"/tmp"}\n'
            '{"type":"assistant","timestamp":1706000001000,"message":{"model":"m","content":[{"type":"text","text":"Hi"}],"usage":{"input_tokens":1,"output_tokens":1}}}\n'
        )

        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", projects_dir)
        sessions = parse_project_sessions("test-project", mock_anonymizer)
        assert len(sessions) == 1
        assert sessions[0]["project"] == "test-project"

    def test_parse_nonexistent_project(self, tmp_path, monkeypatch, mock_anonymizer):
        self._disable_codex(tmp_path, monkeypatch)
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", tmp_path / "projects")
        assert parse_project_sessions("nope", mock_anonymizer) == []

    def test_discover_codex_projects(self, tmp_path, monkeypatch):
        projects_dir = tmp_path / "projects"
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", projects_dir / "nonexistent")
        monkeypatch.setattr("dataclaw.parser.OPENCLAW_DIR", tmp_path / "no-openclaw")
        monkeypatch.setattr("dataclaw.parser._OPENCLAW_PROJECT_INDEX", {})

        codex_sessions = tmp_path / "codex-sessions" / "2026" / "02" / "24"
        codex_sessions.mkdir(parents=True)
        session_file = codex_sessions / "rollout-1.jsonl"
        session_file.write_text(
            json.dumps(
                {
                    "timestamp": "2026-02-24T16:09:59.567Z",
                    "type": "session_meta",
                    "payload": {
                        "id": "session-1",
                        "cwd": "/Users/testuser/Documents/myrepo",
                        "model_provider": "openai",
                    },
                }
            ) + "\n"
        )

        monkeypatch.setattr("dataclaw.parser.CODEX_SESSIONS_DIR", tmp_path / "codex-sessions")
        monkeypatch.setattr("dataclaw.parser.CODEX_ARCHIVED_DIR", tmp_path / "codex-archived")
        monkeypatch.setattr("dataclaw.parser._CODEX_PROJECT_INDEX", {})

        projects = discover_projects()
        assert len(projects) == 1
        assert projects[0]["source"] == "codex"
        assert projects[0]["display_name"] == "codex:myrepo"

    def test_parse_codex_project_sessions(self, tmp_path, monkeypatch, mock_anonymizer):
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", tmp_path / "projects" / "nonexistent")
        monkeypatch.setattr("dataclaw.parser._CODEX_PROJECT_INDEX", {})

        codex_sessions = tmp_path / "codex-sessions" / "2026" / "02" / "24"
        codex_sessions.mkdir(parents=True)
        session_file = codex_sessions / "rollout-1.jsonl"
        lines = [
            {
                "timestamp": "2026-02-24T16:09:59.567Z",
                "type": "session_meta",
                "payload": {
                    "id": "session-1",
                    "cwd": "/Users/testuser/Documents/myrepo",
                    "model_provider": "openai",
                    "git": {"branch": "main"},
                },
            },
            {
                "timestamp": "2026-02-24T16:09:59.568Z",
                "type": "turn_context",
                "payload": {
                    "turn_id": "turn-1",
                    "cwd": "/Users/testuser/Documents/myrepo",
                    "model": "gpt-5.3-codex",
                },
            },
            {
                "timestamp": "2026-02-24T16:10:00.000Z",
                "type": "event_msg",
                "payload": {
                    "type": "user_message",
                    "message": "please list files",
                    "images": [],
                    "local_images": [],
                    "text_elements": [],
                },
            },
            {
                "timestamp": "2026-02-24T16:10:00.100Z",
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": "call-1",
                    "arguments": json.dumps({"cmd": "ls -la"}),
                },
            },
            {
                "timestamp": "2026-02-24T16:10:01.000Z",
                "type": "event_msg",
                "payload": {
                    "type": "agent_message",
                    "message": "I checked the directory.",
                },
            },
            {
                "timestamp": "2026-02-24T16:10:02.000Z",
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 120,
                            "cached_input_tokens": 30,
                            "output_tokens": 40,
                        }
                    },
                    "rate_limits": {},
                },
            },
        ]
        session_file.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

        monkeypatch.setattr("dataclaw.parser.CODEX_SESSIONS_DIR", tmp_path / "codex-sessions")
        monkeypatch.setattr("dataclaw.parser.CODEX_ARCHIVED_DIR", tmp_path / "codex-archived")

        sessions = parse_project_sessions(
            "/Users/testuser/Documents/myrepo",
            mock_anonymizer,
            source="codex",
        )
        assert len(sessions) == 1
        assert sessions[0]["project"] == "codex:myrepo"
        assert sessions[0]["model"] == "gpt-5.3-codex"
        assert sessions[0]["stats"]["input_tokens"] == 150
        assert sessions[0]["stats"]["output_tokens"] == 40
        assert sessions[0]["messages"][0]["role"] == "user"
        assert sessions[0]["messages"][1]["role"] == "assistant"
        assert sessions[0]["messages"][1]["tool_uses"][0]["tool"] == "exec_command"


# --- _extract_tool_results ---


class TestExtractToolResults:
    def test_single_tool_result(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-1",
                        "content": "file contents here",
                    }
                ]
            }
        }
        results = _extract_tool_results(entry, mock_anonymizer)
        assert len(results) == 1
        assert results[0]["tool_use_id"] == "tu-1"
        assert results[0]["output"] == "file contents here"
        assert results[0]["is_error"] is False

    def test_error_tool_result(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-2",
                        "content": "command failed with exit code 1",
                        "is_error": True,
                    }
                ]
            }
        }
        results = _extract_tool_results(entry, mock_anonymizer)
        assert len(results) == 1
        assert results[0]["is_error"] is True

    def test_list_content_blocks(self, mock_anonymizer):
        entry = {
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-3",
                        "content": [
                            {"type": "text", "text": "line 1"},
                            {"type": "text", "text": "line 2"},
                        ],
                    }
                ]
            }
        }
        results = _extract_tool_results(entry, mock_anonymizer)
        assert len(results) == 1
        assert "line 1" in results[0]["output"]
        assert "line 2" in results[0]["output"]

    def test_mixed_content_types(self, mock_anonymizer):
        """User entry with both text and tool_result blocks."""
        entry = {
            "message": {
                "content": [
                    {"type": "text", "text": "Some user text"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-4",
                        "content": "tool output",
                    },
                ]
            }
        }
        # _extract_user_content should get the text
        user_content = _extract_user_content(entry, mock_anonymizer)
        assert user_content == "Some user text"
        # _extract_tool_results should get the tool_result
        results = _extract_tool_results(entry, mock_anonymizer)
        assert len(results) == 1
        assert results[0]["output"] == "tool output"

    def test_no_tool_results(self, mock_anonymizer):
        entry = {"message": {"content": "just text"}}
        results = _extract_tool_results(entry, mock_anonymizer)
        assert results == []

    def test_empty_content_list(self, mock_anonymizer):
        entry = {"message": {"content": []}}
        results = _extract_tool_results(entry, mock_anonymizer)
        assert results == []


# --- _attach_tool_results ---


class TestAttachToolResults:
    def test_match_by_id(self):
        messages = [
            {
                "role": "assistant",
                "tool_uses": [
                    {"tool": "Read", "tool_use_id": "tu-1", "input": "file.py"},
                ],
            }
        ]
        tool_results = [{"tool_use_id": "tu-1", "output": "file content", "is_error": False}]
        _attach_tool_results(messages, tool_results)
        assert messages[0]["tool_uses"][0]["output"] == "file content"

    def test_error_flag(self):
        messages = [
            {
                "role": "assistant",
                "tool_uses": [
                    {"tool": "Bash", "tool_use_id": "tu-2", "input": "false"},
                ],
            }
        ]
        tool_results = [{"tool_use_id": "tu-2", "output": "exit 1", "is_error": True}]
        _attach_tool_results(messages, tool_results)
        assert messages[0]["tool_uses"][0]["is_error"] is True

    def test_no_match_fallback(self):
        messages = [
            {
                "role": "assistant",
                "tool_uses": [
                    {"tool": "Read", "tool_use_id": "tu-1", "input": "file.py"},
                ],
            }
        ]
        tool_results = [{"tool_use_id": "unknown", "output": "fallback output"}]
        _attach_tool_results(messages, tool_results)
        # Should fallback to first tool_use without output
        assert messages[0]["tool_uses"][0]["output"] == "fallback output"

    def test_empty_messages(self):
        # Should not crash
        _attach_tool_results([], [{"tool_use_id": "tu-1", "output": "x"}])

    def test_empty_results(self):
        messages = [{"role": "assistant", "tool_uses": [{"tool": "Read"}]}]
        _attach_tool_results(messages, [])
        assert "output" not in messages[0]["tool_uses"][0]


# --- Full Claude session with tool results ---


class TestClaudeSessionWithToolResults:
    def test_tool_output_attached(self, tmp_path, mock_anonymizer):
        """End-to-end: tool_use followed by tool_result should produce output in export."""
        f = tmp_path / "session.jsonl"
        entries = [
            {
                "type": "user",
                "timestamp": 1706000000000,
                "message": {"content": "Read the config file"},
                "cwd": "/tmp/proj",
            },
            {
                "type": "assistant",
                "timestamp": 1706000001000,
                "message": {
                    "model": "claude-sonnet-4-20250514",
                    "content": [
                        {"type": "text", "text": "I'll read the config file."},
                        {
                            "type": "tool_use",
                            "id": "toolu_abc123",
                            "name": "Read",
                            "input": {"file_path": "/tmp/proj/config.yaml"},
                        },
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                },
            },
            {
                "type": "user",
                "timestamp": 1706000002000,
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_abc123",
                            "content": "host: localhost\nport: 8080\ndebug: true",
                        }
                    ]
                },
            },
            {
                "type": "assistant",
                "timestamp": 1706000003000,
                "message": {
                    "model": "claude-sonnet-4-20250514",
                    "content": [
                        {"type": "text", "text": "The config file has debug mode enabled."},
                    ],
                    "usage": {"input_tokens": 200, "output_tokens": 30},
                },
            },
        ]
        f.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
        result = _parse_session_file(f, mock_anonymizer)
        assert result is not None
        assert len(result["messages"]) == 3  # user, assistant+tool, assistant

        # The assistant message should have tool output attached
        assistant_msg = result["messages"][1]
        assert assistant_msg["role"] == "assistant"
        assert len(assistant_msg["tool_uses"]) == 1
        assert "output" in assistant_msg["tool_uses"][0]
        assert "localhost" in assistant_msg["tool_uses"][0]["output"]
        # tool_use_id should be stripped from export
        assert "tool_use_id" not in assistant_msg["tool_uses"][0]

    def test_tool_result_only_entry_no_user_message(self, tmp_path, mock_anonymizer):
        """A user entry with ONLY tool_result (no text) should not create a user message."""
        f = tmp_path / "session.jsonl"
        entries = [
            {
                "type": "user",
                "timestamp": 1706000000000,
                "message": {"content": "Check the file"},
                "cwd": "/tmp/proj",
            },
            {
                "type": "assistant",
                "timestamp": 1706000001000,
                "message": {
                    "model": "claude-sonnet-4-20250514",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_xyz",
                            "name": "Read",
                            "input": {"file_path": "/tmp/proj/data.txt"},
                        },
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                },
            },
            {
                "type": "user",
                "timestamp": 1706000002000,
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_xyz",
                            "content": "some data content",
                        }
                    ]
                },
            },
        ]
        f.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
        result = _parse_session_file(f, mock_anonymizer)
        assert result is not None
        # Should have: user message, assistant message (with tool output)
        # The tool_result-only user entry should NOT create a separate user message
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][1]["role"] == "assistant"
        assert "output" in result["messages"][1]["tool_uses"][0]


# --- Codex session with function_call_output ---


class TestCodexSessionWithToolOutput:
    def test_function_call_output(self, tmp_path, monkeypatch, mock_anonymizer):
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", tmp_path / "nonexistent")
        monkeypatch.setattr("dataclaw.parser._CODEX_PROJECT_INDEX", {})

        codex_sessions = tmp_path / "codex-sessions" / "2026" / "02" / "24"
        codex_sessions.mkdir(parents=True)
        session_file = codex_sessions / "rollout-1.jsonl"
        lines = [
            {
                "timestamp": "2026-02-24T16:09:59.567Z",
                "type": "session_meta",
                "payload": {
                    "id": "session-1",
                    "cwd": "/Users/testuser/Documents/myrepo",
                    "model_provider": "openai",
                },
            },
            {
                "timestamp": "2026-02-24T16:10:00.000Z",
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "list files"},
            },
            {
                "timestamp": "2026-02-24T16:10:00.100Z",
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": "call-abc",
                    "arguments": json.dumps({"cmd": "ls"}),
                },
            },
            {
                "timestamp": "2026-02-24T16:10:00.500Z",
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call-abc",
                    "output": "file1.py\nfile2.py\nfile3.py",
                },
            },
            {
                "timestamp": "2026-02-24T16:10:01.000Z",
                "type": "event_msg",
                "payload": {"type": "agent_message", "message": "Found 3 files."},
            },
        ]
        session_file.write_text("\n".join(json.dumps(l) for l in lines) + "\n")

        monkeypatch.setattr("dataclaw.parser.CODEX_SESSIONS_DIR", tmp_path / "codex-sessions")
        monkeypatch.setattr("dataclaw.parser.CODEX_ARCHIVED_DIR", tmp_path / "codex-archived")

        sessions = parse_project_sessions(
            "/Users/testuser/Documents/myrepo",
            mock_anonymizer,
            source="codex",
        )
        assert len(sessions) == 1
        msgs = sessions[0]["messages"]
        # Find the assistant message with tool_uses
        tool_msg = next(m for m in msgs if m.get("tool_uses"))
        assert tool_msg["tool_uses"][0]["output"] == "file1.py\nfile2.py\nfile3.py"
        # call_id should be stripped from export
        assert "call_id" not in tool_msg["tool_uses"][0]


# --- OpenClaw session parsing ---


class TestOpenClawSessionParsing:
    """Tests for OpenClaw JSONL format parsing."""

    def _make_openclaw_session(self, entries: list[dict], tmp_path: Path) -> Path:
        """Write a list of entries as an OpenClaw JSONL file."""
        f = tmp_path / "session.jsonl"
        f.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
        return f

    def test_basic_conversation(self, tmp_path, mock_anonymizer):
        """Basic OpenClaw conversation: session header, model change, user, assistant."""
        entries = [
            {
                "type": "session",
                "version": 3,
                "id": "test-session-1",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/Users/testuser/Documents/myproject",
            },
            {
                "type": "model_change",
                "id": "mc-1",
                "timestamp": "2026-02-25T10:00:00.001Z",
                "provider": "anthropic",
                "modelId": "claude-opus-4-6",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello, help me fix a bug"}],
                    "timestamp": 1772014801000,
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:05.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "I'll help you fix that bug."},
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 100, "output": 50, "cacheRead": 20},
                    "stopReason": "stop",
                    "timestamp": 1772014805000,
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        assert result["session_id"] == "test-session-1"
        assert result["model"] == "claude-opus-4-6"
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"
        assert "fix a bug" in result["messages"][0]["content"]
        assert result["messages"][1]["role"] == "assistant"
        assert "fix that bug" in result["messages"][1]["content"]
        assert result["stats"]["user_messages"] == 1
        assert result["stats"]["assistant_messages"] == 1
        assert result["stats"]["input_tokens"] == 120  # input + cacheRead
        assert result["stats"]["output_tokens"] == 50

    def test_tool_call_and_result(self, tmp_path, mock_anonymizer):
        """Assistant uses a tool, and toolResult follows with output."""
        entries = [
            {
                "type": "session",
                "id": "test-session-2",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/Users/testuser/Documents/myproject",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Read the config file"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "I'll read the config file."},
                        {
                            "type": "toolCall",
                            "id": "tc-1",
                            "name": "read",
                            "arguments": {"path": "/Users/testuser/Documents/myproject/config.yaml"},
                        },
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 100, "output": 50},
                },
            },
            {
                "type": "message",
                "id": "m-3",
                "timestamp": "2026-02-25T10:00:03.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc-1",
                    "toolName": "read",
                    "content": [{"type": "text", "text": "host: localhost\nport: 8080"}],
                    "isError": False,
                    "timestamp": 1772014803000,
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        assert len(result["messages"]) == 2  # user + assistant
        assistant_msg = result["messages"][1]
        assert assistant_msg["role"] == "assistant"
        assert len(assistant_msg["tool_uses"]) == 1
        assert assistant_msg["tool_uses"][0]["tool"] == "read"
        assert "output" in assistant_msg["tool_uses"][0]
        assert "localhost" in assistant_msg["tool_uses"][0]["output"]
        # tool_use_id should be stripped by _make_session_result
        assert "tool_use_id" not in assistant_msg["tool_uses"][0]
        assert result["stats"]["tool_uses"] == 1

    def test_multiple_tool_calls(self, tmp_path, mock_anonymizer):
        """Assistant makes multiple tool calls, each gets a toolResult."""
        entries = [
            {
                "type": "session",
                "id": "test-session-3",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/tmp/proj",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Check both files"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "tc-1",
                            "name": "read",
                            "arguments": {"path": "/tmp/proj/a.py"},
                        },
                        {
                            "type": "toolCall",
                            "id": "tc-2",
                            "name": "read",
                            "arguments": {"path": "/tmp/proj/b.py"},
                        },
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 100, "output": 50},
                },
            },
            {
                "type": "message",
                "id": "m-3",
                "timestamp": "2026-02-25T10:00:03.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc-1",
                    "toolName": "read",
                    "content": [{"type": "text", "text": "content of a.py"}],
                },
            },
            {
                "type": "message",
                "id": "m-4",
                "timestamp": "2026-02-25T10:00:04.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc-2",
                    "toolName": "read",
                    "content": [{"type": "text", "text": "content of b.py"}],
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        assistant_msg = result["messages"][1]
        assert len(assistant_msg["tool_uses"]) == 2
        assert "a.py" in assistant_msg["tool_uses"][0]["output"]
        assert "b.py" in assistant_msg["tool_uses"][1]["output"]

    def test_error_tool_result(self, tmp_path, mock_anonymizer):
        """toolResult with isError=true sets is_error on the tool_use."""
        entries = [
            {
                "type": "session",
                "id": "test-session-4",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/tmp/proj",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Run command"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "tc-err",
                            "name": "exec",
                            "arguments": {"command": "false"},
                        },
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 50, "output": 20},
                },
            },
            {
                "type": "message",
                "id": "m-3",
                "timestamp": "2026-02-25T10:00:03.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc-err",
                    "toolName": "exec",
                    "content": [{"type": "text", "text": "Command failed with exit code 1"}],
                    "isError": True,
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        tu = result["messages"][1]["tool_uses"][0]
        assert tu["is_error"] is True
        assert "exit code 1" in tu["output"]

    def test_model_from_model_change(self, tmp_path, mock_anonymizer):
        """Model is extracted from model_change entry when not set in assistant message."""
        entries = [
            {
                "type": "session",
                "id": "test-session-5",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/tmp/proj",
            },
            {
                "type": "model_change",
                "id": "mc-1",
                "timestamp": "2026-02-25T10:00:00.001Z",
                "provider": "anthropic",
                "modelId": "claude-sonnet-4-20250514",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hi!"}],
                    "usage": {"input": 10, "output": 5},
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        assert result["model"] == "claude-sonnet-4-20250514"

    def test_skips_compaction_and_other_types(self, tmp_path, mock_anonymizer):
        """Compaction, thinking_level_change, custom entries are silently skipped."""
        entries = [
            {
                "type": "session",
                "id": "test-session-6",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/tmp/proj",
            },
            {
                "type": "thinking_level_change",
                "id": "tlc-1",
                "timestamp": "2026-02-25T10:00:00.001Z",
                "thinkingLevel": "off",
            },
            {
                "type": "custom",
                "customType": "model-snapshot",
                "data": {"timestamp": 123, "provider": "anthropic"},
                "id": "cs-1",
                "timestamp": "2026-02-25T10:00:00.002Z",
            },
            {
                "type": "compaction",
                "id": "comp-1",
                "timestamp": "2026-02-25T10:00:00.003Z",
                "summary": "Previous conversation summary...",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello after compaction"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hello!"}],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 10, "output": 5},
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        assert len(result["messages"]) == 2
        assert result["messages"][0]["content"] == "Hello after compaction"

    def test_empty_file(self, tmp_path, mock_anonymizer):
        """Empty file returns None."""
        f = tmp_path / "empty.jsonl"
        f.write_text("")
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is None

    def test_oserror_returns_none(self, tmp_path, mock_anonymizer):
        """Nonexistent file returns None."""
        f = tmp_path / "nonexistent.jsonl"
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is None

    def test_tool_result_string_content(self, tmp_path, mock_anonymizer):
        """toolResult with string content (not list) is handled."""
        entries = [
            {
                "type": "session",
                "id": "test-session-7",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/tmp/proj",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Do something"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "tc-str",
                            "name": "exec",
                            "arguments": {"command": "echo hi"},
                        },
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 50, "output": 20},
                },
            },
            {
                "type": "message",
                "id": "m-3",
                "timestamp": "2026-02-25T10:00:03.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc-str",
                    "toolName": "exec",
                    "content": "hi from string content",
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        tu = result["messages"][1]["tool_uses"][0]
        assert "hi from string content" in tu["output"]

    def test_exec_tool_summarization(self, tmp_path, mock_anonymizer):
        """OpenClaw 'exec' tool with command arg gets summarized correctly."""
        entries = [
            {
                "type": "session",
                "id": "test-session-8",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/tmp/proj",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "List files"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "tc-exec",
                            "name": "exec",
                            "arguments": {"command": "ls -la /tmp/proj"},
                        },
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 50, "output": 20},
                },
            },
        ]
        f = self._make_openclaw_session(entries, tmp_path)
        result = _parse_openclaw_session_file(f, mock_anonymizer)
        assert result is not None
        # exec maps to bash summarizer which uses the command field
        tu = result["messages"][1]["tool_uses"][0]
        assert tu["tool"] == "exec"
        # The input should contain the command
        assert isinstance(tu["input"], str)


# --- OpenClaw project discovery ---


class TestOpenClawDiscovery:
    def _disable_other_sources(self, tmp_path, monkeypatch):
        monkeypatch.setattr("dataclaw.parser.PROJECTS_DIR", tmp_path / "no-claude")
        monkeypatch.setattr("dataclaw.parser.CODEX_SESSIONS_DIR", tmp_path / "no-codex-sessions")
        monkeypatch.setattr("dataclaw.parser.CODEX_ARCHIVED_DIR", tmp_path / "no-codex-archived")
        monkeypatch.setattr("dataclaw.parser._CODEX_PROJECT_INDEX", {})
        monkeypatch.setattr("dataclaw.parser._OPENCLAW_PROJECT_INDEX", {})

    def test_discover_openclaw_projects(self, tmp_path, monkeypatch):
        self._disable_other_sources(tmp_path, monkeypatch)

        sessions_dir = tmp_path / "openclaw-sessions"
        sessions_dir.mkdir(parents=True)

        # Write a valid OpenClaw session
        session_file = sessions_dir / "abc-123.jsonl"
        session_file.write_text(
            json.dumps({
                "type": "session",
                "id": "abc-123",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/Users/testuser/Documents/myproject",
            })
            + "\n"
            + json.dumps({
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello"}],
                },
            })
            + "\n"
        )

        monkeypatch.setattr("dataclaw.parser.OPENCLAW_DIR", sessions_dir)

        projects = discover_projects()
        assert len(projects) == 1
        assert projects[0]["source"] == "openclaw"
        assert projects[0]["display_name"] == "openclaw:myproject"
        assert projects[0]["session_count"] == 1

    def test_discover_no_openclaw_dir(self, tmp_path, monkeypatch):
        self._disable_other_sources(tmp_path, monkeypatch)
        monkeypatch.setattr("dataclaw.parser.OPENCLAW_DIR", tmp_path / "nonexistent")
        projects = discover_projects()
        assert len(projects) == 0

    def test_parse_openclaw_project_sessions(self, tmp_path, monkeypatch, mock_anonymizer):
        self._disable_other_sources(tmp_path, monkeypatch)

        sessions_dir = tmp_path / "openclaw-sessions"
        sessions_dir.mkdir(parents=True)

        session_file = sessions_dir / "abc-123.jsonl"
        lines = [
            {
                "type": "session",
                "id": "abc-123",
                "timestamp": "2026-02-25T10:00:00.000Z",
                "cwd": "/Users/testuser/Documents/myproject",
            },
            {
                "type": "model_change",
                "id": "mc-1",
                "timestamp": "2026-02-25T10:00:00.001Z",
                "provider": "anthropic",
                "modelId": "claude-opus-4-6",
            },
            {
                "type": "message",
                "id": "m-1",
                "timestamp": "2026-02-25T10:00:01.000Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello from OpenClaw"}],
                },
            },
            {
                "type": "message",
                "id": "m-2",
                "timestamp": "2026-02-25T10:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Hello! I'm running on OpenClaw."},
                        {
                            "type": "toolCall",
                            "id": "tc-1",
                            "name": "read",
                            "arguments": {"path": "/Users/testuser/Documents/myproject/README.md"},
                        },
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 100, "output": 60, "cacheRead": 0, "cacheWrite": 500},
                },
            },
            {
                "type": "message",
                "id": "m-3",
                "timestamp": "2026-02-25T10:00:03.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc-1",
                    "toolName": "read",
                    "content": [{"type": "text", "text": "# My Project\nA cool project."}],
                    "isError": False,
                },
            },
            {
                "type": "message",
                "id": "m-4",
                "timestamp": "2026-02-25T10:00:04.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "The project README says it's a cool project."},
                    ],
                    "model": "claude-opus-4-6",
                    "usage": {"input": 200, "output": 30},
                },
            },
        ]
        session_file.write_text("\n".join(json.dumps(l) for l in lines) + "\n")

        monkeypatch.setattr("dataclaw.parser.OPENCLAW_DIR", sessions_dir)

        sessions = parse_project_sessions(
            "/Users/testuser/Documents/myproject",
            mock_anonymizer,
            source="openclaw",
        )
        assert len(sessions) == 1
        session = sessions[0]
        assert session["project"] == "openclaw:myproject"
        assert session["source"] == "openclaw"
        assert session["model"] == "claude-opus-4-6"
        assert session["session_id"] == "abc-123"

        msgs = session["messages"]
        assert len(msgs) == 3  # user, assistant+tool, assistant
        assert msgs[0]["role"] == "user"
        assert "OpenClaw" in msgs[0]["content"]

        # First assistant message has a tool_use with output
        assert msgs[1]["role"] == "assistant"
        assert len(msgs[1]["tool_uses"]) == 1
        assert msgs[1]["tool_uses"][0]["tool"] == "read"
        assert "cool project" in msgs[1]["tool_uses"][0]["output"]
        # tool_use_id should be stripped
        assert "tool_use_id" not in msgs[1]["tool_uses"][0]

        # Second assistant message
        assert msgs[2]["role"] == "assistant"
        assert "cool project" in msgs[2]["content"]

        # Stats
        assert session["stats"]["user_messages"] == 1
        assert session["stats"]["assistant_messages"] == 2
        assert session["stats"]["tool_uses"] == 1
        assert session["stats"]["input_tokens"] == 300  # 100 + 200
        assert session["stats"]["output_tokens"] == 90  # 60 + 30

    def test_multiple_sessions_same_cwd(self, tmp_path, monkeypatch, mock_anonymizer):
        """Multiple session files with the same cwd should all be grouped together."""
        self._disable_other_sources(tmp_path, monkeypatch)

        sessions_dir = tmp_path / "openclaw-sessions"
        sessions_dir.mkdir(parents=True)

        for i in range(3):
            sf = sessions_dir / f"session-{i}.jsonl"
            sf.write_text(
                json.dumps({
                    "type": "session",
                    "id": f"session-{i}",
                    "timestamp": f"2026-02-25T1{i}:00:00.000Z",
                    "cwd": "/tmp/same-project",
                })
                + "\n"
                + json.dumps({
                    "type": "message",
                    "id": f"m-{i}",
                    "timestamp": f"2026-02-25T1{i}:00:01.000Z",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": f"Message {i}"}],
                    },
                })
                + "\n"
                + json.dumps({
                    "type": "message",
                    "id": f"a-{i}",
                    "timestamp": f"2026-02-25T1{i}:00:02.000Z",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"Reply {i}"}],
                        "model": "test-model",
                        "usage": {"input": 10, "output": 5},
                    },
                })
                + "\n"
            )

        monkeypatch.setattr("dataclaw.parser.OPENCLAW_DIR", sessions_dir)

        projects = discover_projects()
        assert len(projects) == 1
        assert projects[0]["session_count"] == 3

        sessions = parse_project_sessions(
            "/tmp/same-project",
            mock_anonymizer,
            source="openclaw",
        )
        assert len(sessions) == 3
