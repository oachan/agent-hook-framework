"""Tools of an MCP server as a capability: hooks, retries, and errors work as for any other tool.

    mcp_server("orders", "https://orders.example/mcp", token_env="ORDERS_MCP_TOKEN")

    orders = await mcp_tools("orders", only=["lookup_order"], repeatable=["lookup_order"])
    assistant = agent.profile(**combine(orders, hooks=[Audit()]))

Call ``mcp_server()`` in the module that the Worker loads with ``--app``, and import that module in the application
too. Both connect to the server, so both need the token. ``mcp_tools()`` reads the tool list once. The profile keeps
that list, so later changes on the server reach only new profiles.
"""

import os
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Any

try:
    import httpx2
    import jsonschema
    import referencing
    from jsonschema.validators import validator_for
    from mcp import Client, ConnectionClosedError, InputRequiredRoundsExceededError, MCPError, RequestTimeoutError
    from mcp.client.oauth import AuthorizationRequiredError, BearerAuth
    from mcp_types import INVALID_PARAMS, METHOD_NOT_FOUND, CallToolResult, Tool
    from mcp_types.version import MODERN_PROTOCOL_VERSIONS
except ModuleNotFoundError as exc:
    if exc.name not in {"httpx2", "jsonschema", "mcp", "mcp_types", "referencing"}:
        raise
    raise ModuleNotFoundError("Install agent-hook-framework[mcp] to use MCP servers", name="mcp") from exc

from .capabilities import Capability
from .errors import CapabilityUnavailable, ProfileError, ToolError, ToolNotRun
from .runtime.registry import SOURCES, ExternalTool

DEFAULT_TIMEOUT = 60.0
MAX_PAGES = 100
_SOURCE = "mcp"


@dataclass(frozen=True, slots=True)
class _Server:
    url: str
    token_env: str | None
    timeout: float


_SERVERS: dict[str, _Server] = {}


def mcp_server(name: str, url: str, *, token_env: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> None:
    """Register a Streamable HTTP server. Register it once per permission level, each with its own token.

    ``token_env`` names the environment variable that holds the bearer token. Only ``name`` is stored with a run.
    ``timeout`` is the number of seconds to wait for each reply.
    """
    if not isinstance(name, str) or not name.strip():
        raise ProfileError("MCP server name must be a non-empty string")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ProfileError(f"MCP server {name!r} needs an http:// or https:// address")
    if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise ProfileError(f"MCP server {name!r}: timeout must be a positive number of seconds")
    server = _Server(url, token_env, float(timeout))
    if _SERVERS.get(name, server) != server:
        raise ProfileError(f"MCP server {name!r} is already registered with different settings")
    _SERVERS[name] = server


async def mcp_tools(
    server: str, *, only: Collection[str] | None = None, repeatable: Collection[str] = (), prefix: str = "",
) -> Capability:
    """Read the server's tool list and return the tools for ``agent.profile()``.

    ``only`` is the allowlist, by the names that the server uses. Leave it out to take every tool the token may see.
    ``repeatable`` lists the tools that are harmless to run twice; only these are retried after a failure.
    ``prefix`` goes in front of each name, to tell servers with equally named tools apart.
    """
    for label, value in (("only", only), ("repeatable", repeatable)):
        if isinstance(value, str):
            raise ProfileError(f"{label} must be a list of tool names")
    if server not in _SERVERS:
        raise ProfileError(f"MCP server {server!r} is not registered; import the module that calls mcp_server()")
    client = _client(server)
    failure = None
    try:
        # Handled inside the block: errors that leave it arrive wrapped in an ExceptionGroup.
        async with client:
            try:
                protocol, listed = client.protocol_version, await _list(client)
            except (MCPError, AuthorizationRequiredError) as exc:
                failure = exc
    except Exception as exc:
        failure = _root(exc)
    if failure is not None:
        raise CapabilityUnavailable(f"Cannot read the tools of MCP server {server!r}: {_describe(failure)}") from failure

    names = [tool.name for tool in listed]
    selected = [tool for tool in listed if only is None or tool.name in only]
    for label, wanted, known in (
        ("only", only or (), names), ("repeatable", repeatable, [tool.name for tool in selected]),
    ):
        missing = sorted(set(wanted) - set(known))
        if missing:
            raise ProfileError(
                f"MCP server {server!r}: {label} names {', '.join(missing)}; available: {', '.join(known) or 'none'}"
            )
    return {"tools": [
        ExternalTool(
            # Model providers accept fewer characters in a tool name than MCP does.
            name=re.sub(r"[^a-zA-Z0-9_-]", "_", prefix + tool.name),
            description=tool.description or tool.title or tool.name,
            parameters=_checked_schema(server, tool),
            source=_SOURCE,
            config={"server": server, "tool": tool.name, "protocol": protocol},
            idempotent=tool.name in repeatable,
        )
        for tool in selected
    ]}


def _client(server: str, protocol: str | None = None) -> Client:
    settings = _SERVERS[server]
    auth = None
    if settings.token_env is not None:
        token = os.environ.get(settings.token_env, "").strip()
        if not token:
            raise CapabilityUnavailable(f"MCP server {server!r} needs a token; set {settings.token_env}")
        auth = BearerAuth(token)
    # Naming the protocol that discovery found saves a round trip on every call.
    mode = "auto" if protocol is None else protocol if protocol in MODERN_PROTOCOL_VERSIONS else "legacy"
    return Client(
        settings.url, auth=auth, mode=mode, read_timeout_seconds=settings.timeout,
        keep_open_on_network_error=True,
        # Checking results against the output schema would add a tools/list request to every call.
        validate_tool_results=False,
        # Answering a server's question would send the call again.
        input_required_max_rounds=0,
    )


async def _list(client: Client) -> list[Tool]:
    tools, cursor = [], None
    for _ in range(MAX_PAGES):
        page = await client.list_tools(cursor=cursor)
        tools += page.tools
        cursor = page.next_cursor
        if cursor is None:
            return tools
    raise CapabilityUnavailable(f"the tool list has more than {MAX_PAGES} pages")


def _checked_schema(server: str, tool: Tool) -> dict[str, Any]:
    label = f"MCP server {server!r}: tool {tool.name}"
    try:
        validator_for(tool.input_schema, default=jsonschema.Draft202012Validator).check_schema(tool.input_schema)
    except jsonschema.SchemaError as exc:
        raise ProfileError(f"{label} has an invalid parameter schema: {exc.message}") from exc
    if any(not reference.startswith("#") for reference in _references(tool.input_schema)):
        raise ProfileError(f"{label} has a parameter schema that refers to another document, which is not supported")
    return tool.input_schema


def _references(schema: Any) -> Iterator[str]:
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in ("$ref", "$dynamicRef") and isinstance(value, str):
                yield value
            yield from _references(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from _references(item)


class _Runner:
    """Call one tool on the Worker. Each call opens and closes its own connection, so runs never share one."""

    def __init__(self, tool: ExternalTool) -> None:
        server = tool.config["server"]
        if server not in _SERVERS:
            raise CapabilityUnavailable(
                f"MCP server {server} is not registered on the Worker; start it with --app <the module that calls mcp_server()>"
            )
        self._server, self._protocol = server, tool.config["protocol"]
        _client(self._server, self._protocol)  # Reports a missing token before anything runs.
        self._name, self._remote = tool.name, tool.config["tool"]
        self._validator = validator_for(tool.parameters, default=jsonschema.Draft202012Validator)(
            tool.parameters, registry=referencing.Registry(),  # Without a registry, jsonschema may fetch a reference.
        )

    def problem(self, arguments: dict[str, Any]) -> str | None:
        problems = [
            f"{'.'.join(map(str, error.absolute_path)) or 'arguments'}: {error.message}"
            for error in self._validator.iter_errors(arguments)
        ]
        return f"invalid arguments for {self._name}. {'; '.join(problems[:5])}" if problems else None

    async def call(self, arguments: dict[str, Any]) -> Any:
        failure = result = None
        entered = False
        try:
            async with _client(self._server, self._protocol) as client:
                entered = True
                try:
                    result = await client.call_tool(self._remote, arguments)
                except Exception as exc:
                    failure = exc
        except Exception as exc:
            if not entered:
                raise ToolNotRun(f"cannot connect to the MCP server: {_describe(_root(exc))}") from exc
            # A failure while closing does not change a reply that has already arrived.
            failure = None if result is not None else failure or _root(exc)
        if failure is not None:
            _raise_call_failure(failure)
        return _content(self._name, result)


SOURCES[_SOURCE] = _Runner


def _raise_call_failure(failure: Exception) -> None:
    """Sort failures by whether the tool may have run. When that is unclear, let the original error through."""
    if isinstance(failure, AuthorizationRequiredError):
        raise ToolError("The MCP server refused the credentials of this agent. The tool was not run.") from failure
    if isinstance(failure, InputRequiredRoundsExceededError):
        raise RuntimeError("the MCP server asked for further input, which is not supported") from failure
    if isinstance(failure, ConnectionClosedError) and isinstance(
        failure.__cause__, (httpx2.ConnectError, httpx2.ConnectTimeout)
    ):
        raise ToolNotRun("cannot connect to the MCP server") from failure
    if (
        isinstance(failure, MCPError) and not isinstance(failure, (ConnectionClosedError, RequestTimeoutError))
        and failure.code in (INVALID_PARAMS, METHOD_NOT_FOUND)
    ):
        # The protocol reserves these for requests that are refused, such as an unknown tool.
        raise ToolError(f"The MCP server refused the call: {failure.message}") from failure
    raise failure


def _content(name: str, result: CallToolResult) -> Any:
    """Return structured data as is, plain text as text, and file references as names and addresses."""
    texts, files, unsupported = [], [], []
    for block in result.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "resource_link":
            files.append({"name": block.name, "uri": str(block.uri), "mime_type": block.mime_type})
        elif block.type == "resource" and hasattr(block.resource, "text"):
            files.append({
                "uri": str(block.resource.uri), "mime_type": block.resource.mime_type, "text": block.resource.text,
            })
        else:
            unsupported.append("binary file" if block.type == "resource" else block.type)
    text = "\n".join(texts)
    if result.is_error:
        raise ToolError(text or f"{name} reported an error without details")
    if unsupported:
        raise ToolError(f"{name} ran, but its result contains unsupported content: {', '.join(unsupported)}")
    value = text if result.structured_content is None else result.structured_content
    return {"result": value, "files": files} if files else value


def _root(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return exc


def _describe(exc: BaseException) -> str:
    return str(exc) if isinstance(exc, (MCPError, CapabilityUnavailable)) and str(exc) else type(exc).__name__
