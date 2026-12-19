"""Version and model checks shared by the Deep Agents adapters."""

from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from ..core import ModelRequestContext

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

SUPPORTED_DEEPAGENTS_VERSION = "0.7.53"
SUPPORTED_ANTHROPIC_VERSION = "1.9.1"


def require_supported_deepagents() -> None:
    try:
        installed = version("deepagents")
    except PackageNotFoundError as exc:
        raise ValueError("Install the deepagents extra before registering its adapter") from exc
    if installed != SUPPORTED_DEEPAGENTS_VERSION:
        raise ValueError(
            f"Unsupported Deep Agents version {installed}; expected {SUPPORTED_DEEPAGENTS_VERSION}"
        )


def require_supported_anthropic() -> None:
    installed = version("langchain-anthropic")
    if installed != SUPPORTED_ANTHROPIC_VERSION:
        raise ValueError(
            f"Unsupported langchain-anthropic version {installed}; expected {SUPPORTED_ANTHROPIC_VERSION}"
        )


def select_model(
    context: ModelRequestContext, models: Mapping[str, "BaseChatModel"]
) -> "BaseChatModel":
    try:
        model = models[context.model]
    except KeyError as exc:
        raise ValueError(f"Model {context.model!r} is absent from the Worker model registry") from exc
    if (model.profile or {}) != context.capability_profile:
        raise ValueError(f"Capability profile for {context.model!r} differs from the selected model")
    return model
