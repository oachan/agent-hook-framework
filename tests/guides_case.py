"""Run agents of issue #6 on a Worker inside the test process, so that both sides share the event log."""

import asyncio
import json
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import guides_app as app

from agent_hook_framework import agent
from agent_hook_framework.worker import serve
from portable_guides.data import EVENTS


class GuidesCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        EVENTS.clear()
        app.REQUESTS.clear()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(["guides_app"], self.stop, ready))
        started = asyncio.create_task(ready.wait())
        await asyncio.wait({self.worker, started}, return_when=asyncio.FIRST_COMPLETED)
        if self.worker.done():
            self.worker.result()

    async def asyncTearDown(self):
        self.stop.set()
        await self.worker

    async def packaged(self, capability, calls, **options):
        """Return what the model received for each call as (failed, text)."""
        result = await agent.profile(model=app.MODEL, **capability, **options).run(json.dumps(calls))
        return [
            (message["data"]["status"] == "error", message["data"]["content"])
            for message in result.messages if message["type"] == "tool"
        ]


def take_events():
    events = list(EVENTS)
    EVENTS.clear()
    return events
