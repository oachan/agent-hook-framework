"""Issue #6, LangGraph: the native graph against the extracted rules and the graph as a tool.

Packaged runs use agent.profile() on real Temporal and PostgreSQL. All models are scripts.
"""

import asyncio
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

try:
    import langgraph  # noqa: F401
except ImportError:
    raise unittest.SkipTest("Install langgraph==1.3.4 for these tests; see docs/framework-portability.md")

from guides_case import GuidesCase, take_events
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from portable_guides import data, from_core, from_graph
from portable_guides.native_graph import builder

PACKAGED = {"core": from_core.guides, "graph": from_graph.guides}
REFUND, SALARY, AUDIT = {"name": "refund"}, {"name": "salary"}, {"name": "audit"}
APPROVAL = (True, "audit needs approval by a person. It was not read.")


def thread(name):
    return {"configurable": {"thread_id": name}}


async def native(policy, call):
    state = await builder.compile().ainvoke({"policy": policy, "section": 1, **call})
    return ("error" in state, state.get("error") or state.get("text")), state


def names(events):
    return [event[0] for event in events]


class NativeGraph(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        take_events()

    async def test_a_pause_without_a_checkpointer_looks_like_a_normal_result(self):
        _, state = await native("auditors", AUDIT)
        self.assertIn("__interrupt__", state)
        self.assertNotIn("text", state)
        state = await builder.compile().ainvoke({"policy": "auditors", "section": 1, **AUDIT}, interrupt_before=["ask"])
        self.assertEqual({"__interrupt__", "text", "error"} & set(state), set())  # Nothing at all marks this pause.

    async def test_resuming_repeats_the_node_but_not_the_finished_ones(self):
        graph = builder.compile(InMemorySaver())
        await graph.ainvoke({"policy": "auditors", "section": 1, **AUDIT}, thread("t"))
        self.assertEqual(names(take_events()), ["enter", "request"])
        state = await graph.ainvoke(Command(resume=True), thread("t"))
        self.assertEqual(names(take_events()), ["request", "approved", "read"])  # The request was sent twice.
        self.assertEqual(state["notes"], ["checked", "approved", "read"])

    async def test_a_reused_thread_keeps_the_state_of_the_run_before(self):
        graph = builder.compile(InMemorySaver())
        await graph.ainvoke({"policy": "team_a", "section": 1, **REFUND}, thread("t"))
        state = await graph.ainvoke({"policy": "team_a", "section": 1, **SALARY}, thread("t"))
        self.assertEqual(state["notes"], ["checked", "read", "checked"])
        self.assertEqual((state["error"], state["text"]), ("This agent may not read salary.", data.GUIDES["refund"][0]))

    async def test_two_approvals_at_once_both_run(self):
        graph = builder.compile(InMemorySaver())
        await graph.ainvoke({"policy": "auditors", "section": 1, **AUDIT}, thread("t"))
        take_events()
        await asyncio.gather(*(graph.ainvoke(Command(resume=True), thread("t")) for _ in range(2)))
        self.assertEqual(sorted(names(take_events())), sorted(["request", "approved", "read"] * 2))


class SlowSet(set):
    """Leaves time between a lookup and what the caller does next, so that threads overlap there every time."""

    def __contains__(self, item):
        found = super().__contains__(item)
        time.sleep(0.2)
        return found


class ApprovalsFromThreads(unittest.TestCase):
    def test_two_threads_finish_a_ticket_once(self):
        saver, start = InMemorySaver(), threading.Barrier(2)
        waiting = {"policy": "auditors", "section": 1, **AUDIT}
        asyncio.run(builder.compile(saver).ainvoke(waiting, thread("ticket")))
        take_events()

        def approve(_):
            start.wait(timeout=10)
            try:
                return asyncio.run(from_graph.resume("ticket", "auditors", True))
            except ValueError as exc:
                return exc

        with (
            patch.object(from_graph, "checkpointer", saver), patch.object(from_graph, "_resuming", SlowSet()),
            ThreadPoolExecutor(2) as pool,
        ):
            results = list(pool.map(approve, range(2)))
        self.assertEqual({type(result) for result in results}, {str, ValueError})
        self.assertIn(data.GUIDES["audit"][0], results)
        self.assertEqual(names(take_events()), ["request", "approved", "read"])


class PackagedGraph(GuidesCase):
    async def test_results_and_reads_match_the_native_graph(self):
        for call in (REFUND, {"name": "refund", "section": 2}, SALARY, {"name": "nothing"}, {"name": "refund", "section": 5}):
            expected, _ = await native("team_a", call)
            events = take_events()
            for kind, guides in PACKAGED.items():
                with self.subTest(call=call, kind=kind):
                    self.assertEqual(await self.packaged(guides("team_a"), [call]), [expected])
                    self.assertEqual(take_events(), events)

    async def test_only_the_packaged_tools_check_the_type_and_range(self):
        # section: (what the native graph does, what the packaged tools do)
        first, second = ((False, text) for text in data.GUIDES["refund"])
        cases = {1: (first, first), 0: (second, None), "2": (TypeError, second), "two": (TypeError, None)}
        for section, (expected, packaged) in cases.items():
            call = {"name": "refund", "section": section}
            with self.subTest(section=section, kind="native"):
                if expected is TypeError:
                    with self.assertRaises(TypeError):
                        await native("team_a", call)
                    self.assertEqual(names(take_events()), ["enter"])
                else:
                    self.assertEqual((await native("team_a", call))[0], expected)
                    self.assertEqual(names(take_events()), ["enter", "read"])
            for kind, guides in PACKAGED.items():
                with self.subTest(section=section, kind=kind):
                    (seen,) = await self.packaged(guides("team_a"), [call])
                    if packaged is None:
                        self.assertTrue(seen[0])
                        self.assertIn("invalid arguments", seen[1])
                        self.assertEqual(take_events(), [])
                    else:
                        self.assertEqual(seen, packaged)
                        self.assertEqual(names(take_events()), ["enter", "read"])

    async def test_two_profiles_keep_their_own_policy(self):
        answers = {
            "team_a": [(False, data.GUIDES["refund"][0]), (True, "This agent may not read salary.")],
            "team_b": [(True, "This agent may not read refund."), (False, data.GUIDES["salary"][0])],
        }
        for kind, guides in PACKAGED.items():
            with self.subTest(kind=kind):
                seen = await asyncio.gather(*(self.packaged(guides(policy), [REFUND, SALARY]) for policy in answers))
                self.assertEqual(seen, list(answers.values()))

    async def test_a_pause_is_an_error_and_nothing_after_it_runs(self):
        unprepared = {"tools": [from_graph.ReadGuideWithGraph("auditors", stop_before=[])]}
        for kind, capability, events in (
            ("core", from_core.guides("auditors"), ["enter"]),
            ("graph", from_graph.guides("auditors"), ["enter"]),
            # Without knowing which node pauses, whatever that node did first has already happened.
            ("graph, node unknown", unprepared, ["enter", "request"]),
        ):
            with self.subTest(kind=kind):
                self.assertEqual(await self.packaged(capability, [AUDIT, REFUND]), [APPROVAL, (False, data.GUIDES["refund"][0])])
                self.assertEqual(names(take_events()), [*events, "enter", "read"])

    async def test_the_application_can_finish_each_waiting_graph_one_after_the_other(self):
        with patch.object(from_graph, "checkpointer", InMemorySaver()):
            seen = await self.packaged(from_graph.guides("auditors", resumable=True), [AUDIT, AUDIT])
            first, second = (re.search(r"ticket (\S+)\.", text)[1] for failed, text in seen if failed)
            self.assertNotEqual(first, second)
            self.assertNotIn("read", names(take_events()))

            with self.assertRaises(PermissionError):
                await from_graph.resume(first, "team_a", True)
            with patch.dict(data.POLICIES, auditors=[]), self.assertRaises(PermissionError):  # Withdrawn meanwhile.
                await from_graph.resume(first, "auditors", True)
            with patch.dict(data.POLICIES), self.assertRaises(PermissionError):
                del data.POLICIES["auditors"]
                await from_graph.resume(first, "auditors", True)
            for value in ("false", "true", "", 1, 0, None):
                with self.subTest(approved=value), self.assertRaises(TypeError):
                    await from_graph.resume(first, "auditors", value)
            self.assertEqual(take_events(), [])

            self.assertEqual(await from_graph.resume(first, "auditors", True), data.GUIDES["audit"][0])
            with self.assertRaises(ValueError):
                await from_graph.resume(first, "auditors", True)
            with self.assertRaisesRegex(Exception, "declined"):
                await from_graph.resume(second, "auditors", False)
            self.assertEqual(names(take_events()), ["request", "approved", "read", "request"])

    async def test_one_process_finishes_a_ticket_once_even_when_approved_twice_at_the_same_time(self):
        with patch.object(from_graph, "checkpointer", InMemorySaver()):
            ((_, text),) = await self.packaged(from_graph.guides("auditors", resumable=True), [AUDIT])
            ticket = re.search(r"ticket (\S+)\.", text)[1]
            take_events()
            done = await asyncio.gather(
                *(from_graph.resume(ticket, "auditors", True) for _ in range(2)), return_exceptions=True,
            )
        self.assertEqual(done[0], data.GUIDES["audit"][0])
        self.assertIsInstance(done[1], ValueError)
        self.assertEqual(names(take_events()), ["request", "approved", "read"])

    async def test_a_ticket_survives_a_restart_only_in_durable_storage(self):
        try:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        except ImportError:
            self.skipTest("Install langgraph-checkpoint-sqlite==3.2.0")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "tickets.db")
            async with AsyncSqliteSaver.from_conn_string(path) as saver:
                with patch.object(from_graph, "checkpointer", saver):
                    ((_, text),) = await self.packaged(from_graph.guides("auditors", resumable=True), [AUDIT])
            ticket = re.search(r"ticket (\S+)\.", text)[1]
            done = await asyncio.to_thread(
                subprocess.run, [sys.executable, "-c", RESUME, path, ticket], capture_output=True, text=True, timeout=60,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
            )
        self.assertEqual((done.returncode, done.stdout.strip()), (0, data.GUIDES["audit"][0]), done.stderr)
        with patch.object(from_graph, "checkpointer", InMemorySaver()), self.assertRaises(PermissionError):
            await from_graph.resume(ticket, "auditors", True)


# Runs in a new process that shares only the database file.
RESUME = """
import asyncio, sys
import guides_app
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from portable_guides import from_graph

async def main(path, ticket):
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        from_graph.checkpointer = saver
        print(await from_graph.resume(ticket, "auditors", True))

asyncio.run(main(*sys.argv[1:]))
"""


if __name__ == "__main__":
    unittest.main()
