"""Application-level errors. None of them require knowledge of Temporal."""


class AgentError(Exception):
    """Base class. ``run_id`` is set once a run has been recorded."""

    def __init__(self, message: str, *, run_id: str | None = None) -> None:
        super().__init__(message)
        self.run_id = run_id


class ProfileError(AgentError, ValueError):
    """A profile or capability definition is invalid. Nothing was sent."""


class RuntimeNotConfigured(AgentError):
    """The platform settings needed by ``run()`` are missing or malformed."""


class RuntimeUnavailable(AgentError):
    """The runtime cannot be reached, or no Worker picked the run up. Nothing was executed."""


class CapabilityUnavailable(AgentError):
    """The Worker, or an external tool server, does not offer something that the profile needs."""


class HookFailed(AgentError):
    """A hook raised. ``hook`` is ``name@version`` and ``point`` the hook point."""

    def __init__(self, message: str, *, run_id: str | None = None, hook: str = "", point: str = "") -> None:
        super().__init__(message, run_id=run_id)
        self.hook = hook
        self.point = point


class ModelFailed(AgentError):
    """The model call failed after its retries."""


class ToolFailed(AgentError):
    """A tool that is safe to repeat failed after its retries, or returned an unusable result."""


class TurnLimitExceeded(AgentError):
    """The model still requested tools on its last allowed turn. Those tools were not run."""


class RunOutcomeUnknown(AgentError):
    """The run or one of its tools may have taken effect, but that cannot be confirmed."""


class ToolNotRun(Exception):
    """Raise when a tool certainly did not start, so that a tool with side effects is not reported as unknown."""


class ToolError(Exception):
    """Raise inside a tool to report a known failure to the model and let the run continue."""
