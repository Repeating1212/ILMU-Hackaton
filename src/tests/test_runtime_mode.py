"""Tests for dual-mode RuntimePolicy resolution, offline env flags, and bind host guards."""

from __future__ import annotations

import os

import pytest

from app.core.runtime_mode import (
    apply_offline_environment,
    build_runtime_policy,
    resolve_app_mode,
    validate_bind_host,
)


def test_resolve_and_build_runtime_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_app_mode and build_runtime_policy enforce safe defaults and overrides."""
    monkeypatch.delenv("APP_MODE", raising=False)
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    monkeypatch.delenv("MAX_BATCH_FILES", raising=False)

    assert resolve_app_mode() == "local_offline"
    assert resolve_app_mode("invalid_mode") == "local_offline"
    assert resolve_app_mode("demo_sandbox") == "demo_sandbox"

    local_policy = build_runtime_policy("local_offline")
    assert local_policy.offline_verified is True
    assert local_policy.demo_samples_enabled is False
    assert local_policy.local_files_only is True
    assert local_policy.persist_tag_changes is True
    assert local_policy.default_bind_host == "127.0.0.1"
    assert local_policy.max_upload_mb == 15
    assert local_policy.max_batch_files == 50

    monkeypatch.setenv("APP_MODE", "demo_sandbox")
    monkeypatch.setenv("MAX_UPLOAD_MB", "7")
    monkeypatch.setenv("MAX_BATCH_FILES", "12")
    demo_policy = build_runtime_policy()
    assert demo_policy.mode == "demo_sandbox"
    assert demo_policy.offline_verified is False
    assert demo_policy.demo_samples_enabled is True
    assert demo_policy.persist_tag_changes is False
    assert demo_policy.default_bind_host == "0.0.0.0"
    assert demo_policy.max_upload_mb == 7
    assert demo_policy.max_upload_bytes == 7 * 1024 * 1024
    assert demo_policy.max_batch_files == 12


def test_offline_env_and_loopback_bind_host_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """local_offline sets HF offline env vars and blocks non-loopback hosts."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    apply_offline_environment(build_runtime_policy("local_offline"))
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"

    validate_bind_host("127.0.0.1", "local_offline")
    validate_bind_host("localhost", "local_offline")
    with pytest.raises(ValueError, match="non-loopback"):
        validate_bind_host("0.0.0.0", "local_offline")

    validate_bind_host("0.0.0.0", "demo_sandbox")
