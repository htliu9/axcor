# Copyright (c) 2026 Workflow Controller Contributors
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://opensource.org/licenses/MIT
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""E2E: 真实 codex 二进制 + mock Responses API.

与 ``test_codex_cli_session_e2e.py``（假 codex 二进制）互补：本测试 spawn
**真实** codex CLI 二进制，仅 mock HTTP Responses API 层。覆盖全链路：

  Session -> AuthRotator -> CodexCLIDriver -> real ``codex exec --json`` -> mock API

mock server 返回罐头 SSE 流模拟 OpenAI Responses API，不调用真实模型推理。

codex 不在 PATH 时跳过；CI 由 ``backend`` job 安装固定版本的 codex 后在全量 pytest 中运行本文件。
"""

from __future__ import annotations

import json
import shutil
import tomllib
from typing import TYPE_CHECKING

import pytest

from workflow_controller.config.settings import SessionConfig
from workflow_controller.core.auth_rotator import AuthRotator
from workflow_controller.core.auth_rotator.persistence import (
    AuthProvider,
    AuthProviderType,
    KeyStatus,
)
from workflow_controller.session.session import Session

from ._mock_model_api import MockModelAPI

if TYPE_CHECKING:
    from pathlib import Path

requires_real_codex = pytest.mark.skipif(
    shutil.which("codex") is None,
    reason="codex CLI not found in PATH",
)


def _write_model_catalog(path: Path) -> None:
    """写入 codex 可解析的 model catalog JSON."""
    path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-test",
                        "display_name": "gpt-test",
                        "description": "mock model for e2e test",
                        "default_reasoning_level": "high",
                        "supported_reasoning_levels": [],
                        "shell_type": "shell_command",
                        "visibility": "list",
                        "supported_in_api": True,
                        "priority": 0,
                        "base_instructions": "",
                        "supports_reasoning_summaries": False,
                        "default_reasoning_summary": "none",
                        "support_verbosity": False,
                        "apply_patch_tool_type": "freeform",
                        "truncation_policy": {"mode": "bytes", "limit": 10000},
                        "context_window": 1048576,
                        "max_context_window": 1048576,
                        "effective_context_window_percent": 95,
                        "supports_parallel_tool_calls": True,
                        "experimental_supported_tools": [],
                        "input_modalities": ["text"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def _write_codex_config(codex_home: Path) -> str:
    """写入 CODEX_HOME/config.toml 并返回文件内容（用于不变性断言）."""
    codex_home.mkdir(exist_ok=True)
    config_path = codex_home / "config.toml"
    config_text = "[model_providers.workflow_controller]\nrequires_openai_auth = false\n"
    config_path.write_text(config_text, encoding="utf-8")
    return config_text


def _assert_config_preserved(codex_home: Path, original_text: str) -> None:
    """driver 不改写 config.toml：原内容逐字节保留，真实 codex 只允许在末尾追加项目信任条目。"""
    text = (codex_home / "config.toml").read_text(encoding="utf-8")
    assert text.startswith(original_text)
    appended = tomllib.loads(text[len(original_text) :])
    assert set(appended) <= {"projects"}
    assert all(set(entry) == {"trust_level"} for entry in appended.get("projects", {}).values())


def _auth_rotator_with_api_key(tmp_path: Path, base_url: str, model_catalog: Path) -> AuthRotator:
    """带一个未用 API key 条目的 AuthRotator, base_url 指向 mock server."""
    rotator = AuthRotator(
        state_path=tmp_path / "auth_state.json",
        env_path=tmp_path / ".env",
        runtime="codex_cli",
    )
    getattr(rotator, "_providers").append(
        AuthProvider(
            provider_type=AuthProviderType.API_KEY,
            status=KeyStatus.UNUSED,
            key="test-secret-key",
            model="gpt-test",
            base_url=base_url,
            runtime="codex_cli",
            model_catalog_path=str(model_catalog),
        )
    )
    return rotator


def _codex_worker_session(tmp_path: Path, original_home: str) -> Session:
    """单 agent codex_cli worker 会话 (model 留空, 由 rotator 选 key)."""
    return Session(
        name="codex-worker",
        role="worker",
        config=SessionConfig(
            name="codex-worker",
            runtime="codex_cli",
            cwd=str(tmp_path),
            model="",
            provider_index=0,
            env_overrides={"HOME": original_home} if original_home else {},
        ),
    )


def _original_home(request: pytest.FixtureRequest) -> str:
    """pytest_configure 改写 HOME 后, 取回原始 HOME 供 codex bash wrapper 定位 node."""
    original_env = getattr(request.config, "_workflow_controller_original_environment", {})
    return original_env.get("HOME", "")


@requires_real_codex
@pytest.mark.e2e
@pytest.mark.asyncio
async def test_real_codex_with_mock_api_streams_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """真实 codex 二进制 + mock Responses API: 验证全链路事件流."""
    monkeypatch.delenv("WORKFLOW_CONTROLLER_DRIVER", raising=False)

    model_catalog = tmp_path / "host-models.json"
    _write_model_catalog(model_catalog)
    _write_codex_config(tmp_path / ".codex")
    original_home = _original_home(request)

    with MockModelAPI() as mock_server:
        rotator = _auth_rotator_with_api_key(tmp_path, mock_server.base_url, model_catalog)
        session = _codex_worker_session(tmp_path, original_home)
        session.set_auth_rotator(rotator)

        events = [event async for event in session.query("Reply OK")]

    event_types = [event.event_type.value for event in events]
    assert event_types == [
        "user_message",
        "iteration_start",
        "assistant_message",
        "step_finish",
        "iteration_end",
    ]

    assistant_events = [e for e in events if e.event_type.value == "assistant_message"]
    assert len(assistant_events) == 1
    content = assistant_events[0].data.get("content", [])
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert content[0]["text"] == "OK"

    step_finish_events = [e for e in events if e.event_type.value == "step_finish"]
    assert len(step_finish_events) == 1
    usage = step_finish_events[0].data.get("usage", {})
    assert usage.get("input_tokens") == 3
    assert usage.get("output_tokens") == 2

    assert len(mock_server.requests) >= 1
    request = mock_server.requests[0]
    assert request.path == "/v1/responses"
    auth_header = request.headers.get("authorization", "")
    assert "test-secret-key" in auth_header
    assert request.body.get("model") == "gpt-test"


@requires_real_codex
@pytest.mark.e2e
@pytest.mark.asyncio
async def test_real_codex_mock_api_preserves_codex_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """真实 codex 二进制: 验证 CODEX_HOME 隔离与 driver 不改写 config.toml."""
    monkeypatch.delenv("WORKFLOW_CONTROLLER_DRIVER", raising=False)

    model_catalog = tmp_path / "host-models.json"
    _write_model_catalog(model_catalog)
    config_text = _write_codex_config(tmp_path / ".codex")
    original_home = _original_home(request)

    with MockModelAPI() as mock_server:
        rotator = _auth_rotator_with_api_key(tmp_path, mock_server.base_url, model_catalog)
        session = _codex_worker_session(tmp_path, original_home)
        session.set_auth_rotator(rotator)

        events = [event async for event in session.query("Reply OK")]

    # 链路真实跑通：codex 确实打了 mock API
    assert len(mock_server.requests) >= 1
    # 事件流无 ERROR、含 step_finish（turn.completed 被正确翻译）
    event_types = [event.event_type.value for event in events]
    assert "error" not in event_types
    assert "step_finish" in event_types
    # CODEX_HOME 真实生效：codex 在 tmp_path/.codex 下留下会话产物
    assert any((tmp_path / ".codex" / "sessions").rglob("rollout-*.jsonl"))
    # config.toml 原有内容保留；末尾的项目信任条目是真实 codex 在可写沙箱下自行追加的
    _assert_config_preserved(tmp_path / ".codex", config_text)
