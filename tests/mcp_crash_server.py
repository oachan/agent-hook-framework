"""An MCP server that supports resuming a reply, and stops for good right after its tool wrote something.

    python mcp_crash_server.py FILE_FOR_WRITES
"""

import asyncio
import os
import socket
import sys
from pathlib import Path

import mcp_types as types
import uvicorn
from mcp.server import Server
from mcp.server.streamable_http import EventStore


class Events(EventStore):
    """Hands out event IDs, which is what makes a client try to resume."""

    count = 0

    async def store_event(self, stream_id, message):
        self.count += 1
        return str(self.count)

    async def replay_events_after(self, last_event_id, send_callback):
        return None


async def list_tools(context, params):
    return types.ListToolsResult(tools=[types.Tool(name="pay", input_schema={"type": "object"})])


async def call_tool(context, params):
    with Path(sys.argv[1]).open("a") as file:
        file.write("write\n")
    await asyncio.sleep(0.3)  # Lets the first event reach the client.
    os._exit(1)


if __name__ == "__main__":
    app = Server("crash", on_list_tools=list_tools, on_call_tool=call_tool).streamable_http_app(
        event_store=Events(), retry_interval=100,
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    print(listener.getsockname()[1], flush=True)
    listener.listen()
    uvicorn.Server(uvicorn.Config(app, log_level="error")).run(sockets=[listener])
