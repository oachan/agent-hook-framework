"""PostgreSQL implementation of the run store."""

import json
from collections.abc import Sequence
from typing import Any

import asyncpg

from .store import Step, StoredRun

# json, not jsonb: it keeps key order and accepts escaped NUL characters from tools and models.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id text PRIMARY KEY,
    spec json NOT NULL,
    task json NOT NULL,
    error json,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS agent_steps (
    run_id text NOT NULL REFERENCES agent_runs (run_id) ON DELETE CASCADE,
    turn integer NOT NULL,
    call integer NOT NULL,
    message json NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, turn, call)
);
"""
_SCHEMA_LOCK = 0x6167656E74


async def ensure_schema(dsn: str) -> None:
    """Create the tables when absent. An existing schema needs no DDL privilege."""
    connection = await asyncpg.connect(dsn, timeout=10)
    try:
        async with connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock($1)", _SCHEMA_LOCK)
            if await connection.fetchval("SELECT to_regclass('agent_steps') IS NULL"):
                await connection.execute(_SCHEMA)
    finally:
        await connection.close()


class PostgresStore:
    """Works with one connection (application side) or a pool (Worker side)."""

    def __init__(self, database: "asyncpg.Connection | asyncpg.Pool") -> None:
        self._database = database

    async def create_run(self, run_id: str, spec: dict[str, Any], task: str) -> None:
        await self._database.execute(
            "INSERT INTO agent_runs (run_id, spec, task) VALUES ($1, $2, $3)", run_id, json.dumps(spec), json.dumps(task),
        )

    async def read_run(self, run_id: str) -> StoredRun:
        row = await self._database.fetchrow("SELECT spec, task FROM agent_runs WHERE run_id = $1", run_id)
        if row is None:
            raise LookupError(f"Run {run_id} is absent from the store")
        return StoredRun(json.loads(row["spec"]), json.loads(row["task"]))

    async def read_steps(self, run_id: str, *, before_turn: int) -> Sequence[Step]:
        rows = await self._database.fetch(
            "SELECT turn, call, message FROM agent_steps WHERE run_id = $1 AND turn < $2 ORDER BY turn, call",
            run_id, before_turn,
        )
        return [Step(row["turn"], row["call"], json.loads(row["message"])) for row in rows]

    async def read_step(self, run_id: str, turn: int, call: int) -> Step | None:
        message = await self._database.fetchval(
            "SELECT message FROM agent_steps WHERE run_id = $1 AND turn = $2 AND call = $3", run_id, turn, call,
        )
        return None if message is None else Step(turn, call, json.loads(message))

    async def append_step(self, run_id: str, step: Step) -> None:
        await self._database.execute(
            "INSERT INTO agent_steps (run_id, turn, call, message) VALUES ($1, $2, $3, $4)",
            run_id, step.turn, step.call, json.dumps(step.message, allow_nan=False),
        )

    async def record_error(self, run_id: str, detail: str) -> None:
        await self._database.execute("UPDATE agent_runs SET error = $2 WHERE run_id = $1", run_id, json.dumps(detail))

    async def read_error(self, run_id: str) -> str | None:
        detail = await self._database.fetchval("SELECT error FROM agent_runs WHERE run_id = $1", run_id)
        return None if detail is None else json.loads(detail)
