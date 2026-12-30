"""Application side of a run: store the input, start the loop, and read the answer back."""

import asyncio
import logging
from typing import Any
from uuid import uuid4
from weakref import WeakKeyDictionary

import asyncpg
from langchain_core.messages import HumanMessage, message_to_dict, messages_from_dict
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.service import RPCError, RPCStatusCode

from .. import errors
from .config import RuntimeConfig
from .postgres import PostgresStore
from .profile import RunResult
from .workflow import TOOL_ACTIVITY, WORKFLOW, LoopResult, LoopState

logger = logging.getLogger(__name__)

_clients: "WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, Client]]" = WeakKeyDictionary()
# The service answered and refused, so the run certainly did not start.
_REFUSED = {
    RPCStatusCode.INVALID_ARGUMENT, RPCStatusCode.NOT_FOUND, RPCStatusCode.PERMISSION_DENIED,
    RPCStatusCode.UNAUTHENTICATED, RPCStatusCode.FAILED_PRECONDITION, RPCStatusCode.UNIMPLEMENTED,
}


async def connect(config: RuntimeConfig) -> Client:
    """Reuse one connection per event loop and settings."""
    clients = _clients.setdefault(asyncio.get_running_loop(), {})
    key = repr(sorted(config.connection.items(), key=lambda item: item[0]))
    if key not in clients:
        try:
            clients[key] = await Client.connect(**config.connection)
        except Exception as exc:
            raise errors.RuntimeUnavailable(f"Cannot reach the agent runtime: {exc}") from exc
    return clients[key]


async def _with_store(config: RuntimeConfig, operation) -> Any:
    connection = await asyncpg.connect(config.store, timeout=10)
    try:
        return await operation(PostgresStore(connection))
    finally:
        await connection.close()


async def run_agent(spec: dict[str, Any], task: str) -> RunResult:
    config = RuntimeConfig.from_env()
    client = await connect(config)
    run_id = uuid4().hex
    try:
        await _with_store(config, lambda store: store.create_run(run_id, spec, task))
    except asyncpg.UndefinedTableError as exc:
        raise errors.RuntimeUnavailable("The run store has no tables yet; start a Worker once to create them") from exc
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
        raise errors.RuntimeUnavailable(f"Cannot write to the run store: {type(exc).__name__}") from exc

    try:
        started = await client.start_workflow(
            WORKFLOW, LoopState(run_id, spec["max_turns"]), id=f"agent-run-{run_id}", task_queue=config.queue,
            result_type=LoopResult,
        )
    except RPCError as exc:
        if exc.status in _REFUSED:
            raise errors.RuntimeUnavailable(f"The agent runtime refused the run: {exc}", run_id=run_id) from exc
        raise errors.RunOutcomeUnknown("The agent runtime did not confirm the start of the run", run_id=run_id) from exc

    waiting = asyncio.ensure_future(started.result())
    try:
        await asyncio.wait({waiting}, timeout=config.start_timeout)
        if not waiting.done():
            first = client.get_workflow_handle(started.id, run_id=started.first_execution_run_id)
            await _require_worker(first, run_id, config)
        result = await waiting
    except asyncio.CancelledError:
        # The caller gave up. Ask the loop to stop; a tool that is already running may still finish.
        await asyncio.shield(_cancel(started))
        raise
    except WorkflowFailureError as exc:
        raise await _translate(config, run_id, exc) from exc
    except RPCError as exc:
        raise errors.RunOutcomeUnknown("Lost contact with the agent runtime", run_id=run_id) from exc
    finally:
        waiting.cancel()

    if not result.completed:
        raise errors.TurnLimitExceeded(
            f"The model still requested tools after {spec['max_turns']} turns", run_id=run_id,
        )
    try:
        steps = await _with_store(config, lambda store: store.read_steps(run_id, before_turn=result.turn + 1))
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
        raise errors.RunOutcomeUnknown("The run finished, but its answer cannot be read", run_id=run_id) from exc
    messages = (message_to_dict(HumanMessage(content=task)), *(step.message for step in steps))
    (answer,) = messages_from_dict([messages[-1]])
    return RunResult(answer.text, run_id, result.turn + 1, messages)


async def _picked_up(handle: WorkflowHandle) -> bool:
    async for event in handle.fetch_history_events():
        if event.event_type == EventType.EVENT_TYPE_WORKFLOW_TASK_STARTED:
            return True
    return False


async def _require_worker(handle: WorkflowHandle, run_id: str, config: RuntimeConfig) -> None:
    """Temporal accepts runs that nobody serves, so stop one that no Worker has touched."""
    if await _picked_up(handle):
        return
    try:
        await handle.terminate("No agent Worker picked up the run in time")
    except RPCError as exc:
        if exc.status != RPCStatusCode.NOT_FOUND:  # NOT_FOUND: it finished in the meantime.
            raise
        return
    if await _picked_up(handle):
        raise errors.RunOutcomeUnknown("The run was stopped just as a Worker picked it up", run_id=run_id)
    raise errors.RuntimeUnavailable(
        f"No agent Worker picked up the run within {config.start_timeout:g} seconds; nothing was executed", run_id=run_id,
    )


async def _cancel(handle: WorkflowHandle) -> None:
    try:
        await handle.cancel()
    except Exception as exc:
        logger.warning("Could not cancel %s: %s", handle.id, type(exc).__name__)


async def _translate(config: RuntimeConfig, run_id: str, failure: WorkflowFailureError) -> errors.AgentError:
    try:
        detail = await _with_store(config, lambda store: store.read_error(run_id))
    except Exception:
        detail = None
    step = failure.cause
    cause = step.cause if isinstance(step, ActivityError) else step
    kind = cause.type if isinstance(cause, ApplicationError) else None
    if kind == "HookFailed":
        hook, point = cause.details
        return errors.HookFailed(detail or "A hook failed", run_id=run_id, hook=hook, point=point)
    if kind in {"CapabilityUnavailable", "ModelFailed", "ToolFailed", "RunOutcomeUnknown"}:
        return getattr(errors, kind)(detail or kind, run_id=run_id)
    if isinstance(step, ActivityError) and step.activity_type != TOOL_ACTIVITY:
        return errors.ModelFailed(detail or "The model step did not finish", run_id=run_id)
    # A tool timeout, a storage failure around a tool, or a run stopped from outside.
    return errors.RunOutcomeUnknown(detail or "The run stopped before its outcome was confirmed", run_id=run_id)
