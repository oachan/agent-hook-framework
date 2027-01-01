"""Tools of an MCP server as a capability: hooks, retries, and errors work as for any other tool.

    mcp_server("orders", "https://orders.example/mcp", token_env="ORDERS_MCP_TOKEN")

    orders = await mcp_tools("orders", only=["lookup_order"], repeatable=["lookup_order"])
    assistant = agent.profile(**combine(orders, hooks=[Audit()]))

Call ``mcp_server()`` in the module that the Worker loads with ``--app``, and import that module in the application
too. Both connect to the server, so both need the token. ``mcp_tools()`` reads the tool list once. The profile keeps
that list, so later changes on the server reach only new profiles.
"""

import asyncio
import json
import os
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

try:
    import httpx2
    import jsonschema
    import referencing
    from referencing.jsonschema import DRAFT202012, specification_with
    from jsonschema.validators import validator_for
    from mcp import Client, ConnectionClosedError, MCPError, RequestTimeoutError
    from mcp.client.oauth import AuthorizationRequiredError, BearerAuth
    from mcp_types import INVALID_PARAMS, METHOD_NOT_FOUND, CallToolResult, InputRequiredResult, Tool
    from mcp_types.version import MODERN_PROTOCOL_VERSIONS
except ModuleNotFoundError as exc:
    if exc.name not in {"httpx2", "jsonschema", "mcp", "mcp_types", "referencing"}:
        raise
    raise ModuleNotFoundError("Install agent-hook-framework[mcp] to use MCP servers", name="mcp") from exc

from .capabilities import Capability, capability
from .errors import CapabilityUnavailable, ProfileError, ToolError, ToolNotRun
from .runtime.registry import SOURCES, ExternalTool
from .runtime.workflow import STEP_TIMEOUT

DEFAULT_TIMEOUT = 60.0
CLOSE_TIMEOUT = 5.0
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
    if "@" in urlsplit(url).netloc:
        raise ProfileError(f"MCP server {name!r}: use token_env instead of credentials in the address")
    limit = STEP_TIMEOUT.total_seconds()
    if type(timeout) not in (int, float) or not 0 < timeout < limit:
        raise ProfileError(f"MCP server {name!r}: timeout must be above 0 and below {limit:g} seconds, the limit of one step")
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
    return capability(f"mcp:{server}", needs=["agent.tools:register"], tools=[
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
    ])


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
    specification = specification_with(tool.input_schema.get("$schema", ""), default=DRAFT202012)
    resolver = referencing.Registry().with_resource("", specification.create_resource(tool.input_schema)).resolver()
    for reference in _references(tool.input_schema):
        if not reference.startswith("#"):
            raise ProfileError(f"{label} has a parameter schema that refers to another document, which is not supported")
        try:
            resolver.lookup(reference)
        except referencing.exceptions.Unresolvable as exc:
            raise ProfileError(f"{label} has a parameter schema with a broken reference: {reference}") from exc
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
        self._name, self._remote, self._idempotent = tool.name, tool.config["tool"], tool.idempotent
        # A write is only sent when the server still offers it, because an error afterwards proves nothing.
        # The SDK also takes the headers of a tool from its listing.
        self._lists_first = not tool.idempotent or "x-mcp-header" in json.dumps(tool.parameters)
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
        connected = sent = False
        try:
            async with asyncio.timeout(None) as closing, _client(self._server, self._protocol) as client:
                connected = True
                try:
                    if self._lists_first and self._remote not in [tool.name for tool in await _list(client)]:
                        raise ToolError(f"The MCP server does not offer {self._remote} to this agent. The tool was not run.")
                    sent = True
                    # Not client.call_tool(): it may send the call again when the server asks for headers or input.
                    result = await client.session.call_tool(self._remote, arguments, allow_input_required=True)
                except Exception as exc:
                    failure = self._classify(exc) if sent else exc
                closing.reschedule(asyncio.get_running_loop().time() + CLOSE_TIMEOUT)
        except Exception as exc:
            # A failure while closing does not change what is already known about the call.
            failure = failure or (_root(exc) if result is None else None)
        if failure is not None:
            if isinstance(failure, AuthorizationRequiredError):
                raise ToolError("The MCP server refused the credentials of this agent. The tool was not run.") from failure
            if not sent and not isinstance(failure, ToolError):
                step = "list the tools of" if connected else "connect to"
                raise ToolNotRun(f"cannot {step} the MCP server: {_describe(failure)}") from failure
            raise failure
        if isinstance(result, InputRequiredResult):
            raise RuntimeError("the MCP server asked for further input, which is not supported")
        return _content(self._name, result)

    def _classify(self, failure: Exception) -> Exception:
        """Recognize calls that certainly did not run. Any other error stays as it is, so the outcome is unknown."""
        if isinstance(failure, (ConnectionClosedError, RequestTimeoutError)):
            # A lost reply can end in ConnectError too, when the SDK tries to resume it. Only this message is about the call.
            unsent = isinstance(failure.__cause__, (httpx2.ConnectError, httpx2.ConnectTimeout)) and (
                failure.message.startswith("HTTP request failed")
            )
            return ToolNotRun("cannot connect to the MCP server") if unsent else failure
        if not isinstance(failure, MCPError) or failure.code not in (INVALID_PARAMS, METHOD_NOT_FOUND):
            return failure
        # These codes mean a refused request, but some servers also send them after a tool wrote something. Nothing
        # that the server says later, such as a list without the tool, proves that a write did not happen.
        return ToolError(f"The MCP server refused the call: {failure.message}") if self._idempotent else failure


SOURCES[_SOURCE] = _Runner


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
        details = text or result.structured_content or [item["text"] for item in files if "text" in item]
        raise ToolError(
            details if isinstance(details, str) else json.dumps(details, ensure_ascii=False) if details
            else f"{name} reported an error without details"
        )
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
