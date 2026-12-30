"""Host agents: ``python -m agent_hook_framework.worker --app order_support.capabilities``."""

import argparse
import asyncio
import logging
import signal
from collections.abc import Sequence
from datetime import timedelta

import asyncpg
from temporalio.worker import Worker

from .errors import AgentError, RuntimeUnavailable
from .runtime.activities import AgentActivities
from .runtime.catalog import Catalog
from .runtime.client import connect
from .runtime.config import RuntimeConfig
from .runtime.postgres import PostgresStore, ensure_schema
from .runtime.workflow import AgentLoop

logger = logging.getLogger(__name__)


async def serve(modules: Sequence[str], stop: asyncio.Event, ready: asyncio.Event | None = None) -> None:
    """Load the application modules, then serve runs until ``stop`` is set."""
    config = RuntimeConfig.from_env()
    catalog = Catalog(modules)
    client = await connect(config)
    try:
        await ensure_schema(config.store)
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
        raise RuntimeUnavailable(f"Cannot prepare the run store: {type(exc).__name__}: {exc}") from exc
    async with asyncpg.create_pool(config.store, min_size=1, max_size=10) as pool:
        activities = AgentActivities(PostgresStore(pool), catalog)
        async with Worker(
            client, task_queue=config.queue, workflows=[AgentLoop], activities=[activities.model, activities.tool],
            # Let running tools finish, so that a restart does not leave their outcome unknown.
            graceful_shutdown_timeout=timedelta(seconds=30),
        ):
            logger.info("Agent Worker ready on queue %s", config.queue)
            if ready is not None:
                ready.set()
            await stop.wait()


async def _main(modules: Sequence[str]) -> None:
    stop = asyncio.Event()
    for item in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(item, stop.set)
        except NotImplementedError:  # Windows
            pass
    await serve(modules, stop)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent Worker.")
    parser.add_argument(
        "--app", action="append", required=True, metavar="MODULE",
        help="Module that registers hooks, tools, skills, and models. Repeat for more modules.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(_main(args.app))
    except AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc


if __name__ == "__main__":
    main()
