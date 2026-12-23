"""MCP-style tool server.

Mirrors the Model Context Protocol surface (`list_tools` == MCP `tools/list`,
`call_tool` == MCP `tools/call`) with JSON-schema'd inputs and structured results.
The in-process `ToolServer` here is what a real `mcp.server.Server` would wrap: the
same `Tool` handlers are exposed over stdio/SSE in Phase 5 without changing callers.

Discipline carried from campaign-copilot: a tool that fails returns a typed error
result the agent can react to — it never raises into the orchestration loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str, "number": (int, float), "integer": int, "boolean": bool,
}


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def summary(self) -> str:
        if not self.ok:
            return f"ERROR: {self.error}"
        return "; ".join(f"{k}={v}" for k, v in self.data.items())


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., ToolResult]


class ToolServer:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        """MCP tools/list shape."""
        return [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in self._tools.values()
        ]

    @staticmethod
    def _problem_with(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
        """Check arguments against the tool's published schema. None means they fit."""
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for name in required:
            if arguments.get(name) is None:
                return f"{name} is missing"
        for name, value in arguments.items():
            if name not in properties:
                return f"{name} is not an input of this tool"
            wanted = properties[name].get("type")
            if value is None or wanted not in _JSON_TYPES:
                continue
            # bool is a subclass of int in Python, but true is not a number in JSON.
            if not isinstance(value, _JSON_TYPES[wanted]) or (
                    isinstance(value, bool) and wanted != "boolean"):
                return f"{name} must be of type {wanted}"
        return None

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """MCP tools/call shape. Unknown tools, arguments that do not fit the schema and
        handler crashes become typed errors."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error=f"unknown tool: {name}")
        problem = self._problem_with(tool.input_schema, arguments)
        if problem is not None:
            return ToolResult(ok=False, error=f"invalid arguments: {problem}")
        try:
            return tool.handler(**arguments)
        except Exception as exc:  # noqa: BLE001 - surfaced to agent as recoverable
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")
