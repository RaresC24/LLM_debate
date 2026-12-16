from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from arena.verifier.models import Evidence, Page, SearchResult

log = logging.getLogger(__name__)

MAX_TOOL_CALLS = 8
MAX_PAGE_SENTENCES = 20  # what the model reads of a fetched page


@dataclass(frozen=True)
class Tool:
    """One thing the agent can do. `run` is only ever called with arguments that
    passed `args`."""

    name: str
    description: str
    args: type[BaseModel]
    run: Callable[..., Any]


@dataclass
class ToolCall:
    """One call the agent asked for, kept as a trace (tool calls per claim is an E4
    metric)."""

    tool: str
    args: dict[str, Any]
    ok: bool
    error: str | None = None
    seconds: float = 0.0


@dataclass
class ToolResult:
    ok: bool
    text: str  # what the model reads
    evidence: list[Evidence] = field(
        default_factory=list
    )  # what may be quoted in a verdict
    data: Any = None  # the tool's own output, for code that needs more than text


@dataclass
class ToolBudget:
    """The calls the agent may make for one claim: in total, and per tool where a
    limit is set. Every attempt counts, even a refused or invalid one, so the
    agent can't spin on mistakes."""

    max_calls: int = MAX_TOOL_CALLS
    per_tool: dict[str, int] = field(default_factory=dict)
    calls: list[ToolCall] = field(default_factory=list)

    @property
    def used(self) -> int:
        return len(self.calls)

    @property
    def left(self) -> int:
        return max(self.max_calls - self.used, 0)

    def refusal(self, tool: str) -> str | None:
        """Why `tool` may not be called now, or None if it may."""
        limit = self.per_tool.get(tool)
        if limit is not None and sum(c.tool == tool for c in self.calls) >= limit:
            return f"{tool} has reached its limit of {limit} calls per claim"
        return None


class ToolBox:
    """The tools the agent can see, by name."""

    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}
        if len(self.tools) != len(tools):
            raise ValueError("two tools have the same name")

    def describe(self, exclude: tuple[str, ...] = ()) -> str:
        """One line per tool for the agent's prompt: its name, its arguments, what it
        does."""
        lines = []
        for tool in self.tools.values():
            if tool.name in exclude:
                continue
            props = tool.args.model_json_schema().get("properties", {})
            args = ", ".join(
                f"{name}: {spec.get('type', 'any')}" for name, spec in props.items()
            )
            lines.append(f"- {tool.name}({args}): {tool.description}")
        return "\n".join(lines)

    async def call(
        self, name: str, args: dict[str, Any], budget: ToolBudget
    ) -> ToolResult:
        """Check the call, run the tool, and record the call in `budget`. Never
        raises. A tool may be async, like the MCP server's: its result is awaited."""
        if budget.left == 0:
            return ToolResult(
                False,
                f"Refused: the tool budget is used up ({budget.max_calls} calls).",
            )
        start = time.perf_counter()
        output, error, checked = None, None, None
        tool = self.tools.get(name)
        if tool is None:
            error = f"unknown tool {name!r}; the tools are: {', '.join(self.tools)}"
        else:
            error = budget.refusal(name)
        if tool is not None and error is None:
            try:
                checked = tool.args.model_validate(args)
            except ValidationError as e:
                error = f"invalid arguments for {name}: " + "; ".join(
                    f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}"
                    for err in e.errors()
                )
        if tool is not None and checked is not None and error is None:
            try:
                output = tool.run(**checked.model_dump())
                if inspect.isawaitable(output):
                    output = await output
            except Exception as e:
                log.warning("tool %s failed: %s", name, e)
                error = f"{name} failed: {e}"
        budget.calls.append(
            ToolCall(
                name,
                dict(args),
                ok=error is None,
                error=error,
                seconds=time.perf_counter() - start,
            )
        )
        if error is not None:
            return ToolResult(False, f"Error: {error}")
        return render(output)


def render(output: Any) -> ToolResult:
    """Turn a tool's output into text the model can read. Passages and the sentences
    of a fetched page become Evidence that a verdict may quote; search results are
    only leads."""
    if isinstance(output, list) and not output:
        return ToolResult(True, "No results.", data=output)
    if isinstance(output, list) and all(isinstance(x, Evidence) for x in output):
        lines = [
            f'[{n}] "{ev.quote}" {_where(ev.title, ev.published, ev.url)}'
            for n, ev in enumerate(output, start=1)
        ]
        return ToolResult(True, "\n".join(lines), list(output), data=output)
    if isinstance(output, list) and all(isinstance(x, SearchResult) for x in output):
        lines = [
            f"[{n}] {_where(r.title, r.published, r.url)}\n    {r.snippet}"
            for n, r in enumerate(output, start=1)
        ]
        text = (
            "\n".join(lines) + "\n(Search results are leads: fetch a page to quote it.)"
        )
        return ToolResult(True, text, data=output)
    if isinstance(output, Page):
        return _render_page(output)
    if isinstance(output, BaseModel):
        return ToolResult(True, output.model_dump_json(), data=output)
    return ToolResult(True, str(output), data=output)


def _where(title: str | None, published: object, url: str) -> str:
    details = ", ".join(x for x in (title, str(published or "")) if x)
    return f"({details}) {url}" if details else url


def _render_page(page: Page) -> ToolResult:
    """The page's first sentences, numbered; each one is quotable evidence from that
    page."""
    from arena.verifier.baseline import split_sentences

    sentences = split_sentences(page.text)
    shown = sentences[:MAX_PAGE_SENTENCES]
    evidence = [
        Evidence(
            quote=s,
            url=page.url,
            title=page.title,
            published=page.published,
            source="web",
        )
        for s in shown
    ]
    lines = [f"Page: {_where(page.title, page.published, page.url)}"]
    lines += [f'[{n}] "{s}"' for n, s in enumerate(shown, start=1)]
    if len(sentences) > len(shown):
        lines.append(
            f"(the page continues: {len(sentences) - len(shown)} more sentences)"
        )
    return ToolResult(True, "\n".join(lines), evidence, data=page)
