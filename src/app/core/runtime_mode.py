"""Dual-mode execution policy (local_offline vs demo_sandbox) and privacy guards."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

AppMode = Literal["local_offline", "demo_sandbox"]

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class RuntimePolicy:
    """Resolved execution and security policy for the running server."""

    mode: AppMode
    offline_verified: bool
    demo_samples_enabled: bool
    local_files_only: bool
    persist_tag_changes: bool
    default_bind_host: str
    max_upload_mb: int
    max_upload_bytes: int
    max_batch_files: int


def resolve_app_mode(explicit_mode: str | None = None) -> AppMode:
    """Resolve APP_MODE safely, defaulting unknown values to local_offline."""
    candidate = (
        explicit_mode
        if explicit_mode is not None
        else os.getenv("APP_MODE", "local_offline")
    )
    normalized = str(candidate).strip().lower()
    if normalized == "demo_sandbox":
        return "demo_sandbox"
    return "local_offline"


def _parse_positive_int_env(env_name: str, default_val: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default_val
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default_val
    except ValueError:
        return default_val


def build_runtime_policy(explicit_mode: str | None = None) -> RuntimePolicy:
    """Construct the active RuntimePolicy for local_offline or demo_sandbox mode."""
    mode = resolve_app_mode(explicit_mode)
    if mode == "demo_sandbox":
        max_mb = _parse_positive_int_env("MAX_UPLOAD_MB", 10)
        max_batch = _parse_positive_int_env("MAX_BATCH_FILES", 15)
        return RuntimePolicy(
            mode="demo_sandbox",
            offline_verified=False,
            demo_samples_enabled=True,
            local_files_only=False,
            persist_tag_changes=False,
            default_bind_host="0.0.0.0",
            max_upload_mb=max_mb,
            max_upload_bytes=max_mb * 1024 * 1024,
            max_batch_files=max_batch,
        )

    max_mb = _parse_positive_int_env("MAX_UPLOAD_MB", 15)
    max_batch = _parse_positive_int_env("MAX_BATCH_FILES", 50)
    return RuntimePolicy(
        mode="local_offline",
        offline_verified=True,
        demo_samples_enabled=False,
        local_files_only=True,
        persist_tag_changes=True,
        default_bind_host="127.0.0.1",
        max_upload_mb=max_mb,
        max_upload_bytes=max_mb * 1024 * 1024,
        max_batch_files=max_batch,
    )


def apply_offline_environment(policy: RuntimePolicy) -> None:
    """Enforce HuggingFace/Transformers offline env flags in local_offline mode."""
    if policy.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def validate_bind_host(host: str, mode: AppMode) -> None:
    """Reject non-loopback bind hosts when running in local_offline mode."""
    clean_host = host.strip().lower()
    if mode == "local_offline" and clean_host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback host '{host}' in local_offline mode; "
            "use 127.0.0.1/localhost or switch to APP_MODE=demo_sandbox."
        )
