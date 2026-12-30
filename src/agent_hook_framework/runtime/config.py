"""Find the runtime from settings that the platform places in the environment."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from temporalio.envconfig import ClientConfig

from ..errors import RuntimeNotConfigured

DEFAULT_START_TIMEOUT = 10.0


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    queue: str
    start_timeout: float
    # Both may contain credentials, so they stay out of repr().
    store: str = field(repr=False)
    connection: dict[str, Any] = field(repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RuntimeConfig":
        env = dict(os.environ if env is None else env)
        try:
            # A developer's personal temporal.toml must not silently select a runtime.
            connection = ClientConfig.load_client_connect_config(
                disable_file=not env.get("TEMPORAL_CONFIG_FILE"), override_env_vars=env,
            )
        except Exception as exc:
            raise RuntimeNotConfigured(f"Invalid TEMPORAL_* settings: {exc}") from exc
        queue, store = env.get("AGENT_HOOK_QUEUE", "").strip(), env.get("AGENT_HOOK_STORE", "").strip()
        missing = [
            name for name, value in (
                ("TEMPORAL_ADDRESS", connection.get("target_host")),
                ("AGENT_HOOK_QUEUE", queue),
                ("AGENT_HOOK_STORE", store),
            ) if not value
        ]
        if missing:
            raise RuntimeNotConfigured(f"The agent runtime is not configured; missing {', '.join(missing)}")
        if not store.startswith(("postgresql://", "postgres://")):
            raise RuntimeNotConfigured("AGENT_HOOK_STORE must be a postgresql:// address")
        raw_timeout = env.get("AGENT_HOOK_START_TIMEOUT", "").strip()
        try:
            start_timeout = float(raw_timeout) if raw_timeout else DEFAULT_START_TIMEOUT
        except ValueError:
            start_timeout = 0.0
        if not 0 < start_timeout < float("inf"):
            raise RuntimeNotConfigured("AGENT_HOOK_START_TIMEOUT must be a positive number of seconds")
        return cls(queue, start_timeout, store, dict(connection))
