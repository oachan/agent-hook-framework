"""The durable agent loop. It holds control data only: keys, turn counts, and tool policies."""

from dataclasses import dataclass, replace
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

WORKFLOW = "agent.loop.v1"
MODEL_ACTIVITY = "agent.loop.model"
TOOL_ACTIVITY = "agent.loop.tool"
STEP_TIMEOUT = timedelta(minutes=5)
# Steps report every few seconds, so a lost Worker is noticed long before STEP_TIMEOUT.
HEARTBEAT_INTERVAL = timedelta(seconds=5)
HEARTBEAT_TIMEOUT = timedelta(seconds=20)
SAFE_ATTEMPTS = 3


@dataclass
class LoopState:
    run_id: str
    max_turns: int
    next_turn: int = 0


@dataclass
class ModelStep:
    run_id: str
    turn: int


@dataclass
class ModelDecision:
    """Whether each requested tool may be repeated, in call order. Empty means a final answer."""

    repeatable: list[bool]


@dataclass
class ToolStep:
    run_id: str
    turn: int
    call: int
    repeatable: bool


@dataclass
class LoopResult:
    turn: int
    completed: bool


@workflow.defn(name=WORKFLOW)
class AgentLoop:
    @workflow.run
    async def run(self, state: LoopState) -> LoopResult:
        for turn in range(state.next_turn, state.max_turns):
            decision = await workflow.execute_activity(
                MODEL_ACTIVITY, ModelStep(state.run_id, turn), result_type=ModelDecision,
                start_to_close_timeout=STEP_TIMEOUT, heartbeat_timeout=HEARTBEAT_TIMEOUT,
                retry_policy=RetryPolicy(maximum_attempts=SAFE_ATTEMPTS),
            )
            if not decision.repeatable:
                return LoopResult(turn, True)
            if turn + 1 == state.max_turns:
                break
            for call, repeatable in enumerate(decision.repeatable, start=1):
                await workflow.execute_activity(
                    TOOL_ACTIVITY, ToolStep(state.run_id, turn, call, repeatable),
                    start_to_close_timeout=STEP_TIMEOUT, heartbeat_timeout=HEARTBEAT_TIMEOUT,
                    # Without deduplication, a tool with side effects gets exactly one attempt.
                    retry_policy=RetryPolicy(maximum_attempts=SAFE_ATTEMPTS if repeatable else 1),
                )
            if workflow.info().is_continue_as_new_suggested():
                workflow.continue_as_new(replace(state, next_turn=turn + 1))
        return LoopResult(state.max_turns - 1, False)
