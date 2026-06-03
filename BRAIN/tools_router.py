import asyncio
import json
import logging
from typing import Any, Awaitable, Callable
from uuid import uuid4

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.text import Text
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from BRAIN.tools import execute_tool

log = logging.getLogger("pipeline")


def _truncate_output(data: Any, max_len: int = 1500) -> str:
    if isinstance(data, str):
        text = data
    else:
        text = json.dumps(data, indent=2, default=str)
    if len(text) > max_len:
        return text[:max_len] + f"\n... [TRUNCATED {len(text) - max_len} chars]"
    return text


def _log_tool_call(tool_name: str, route: str, args: dict[str, Any]):
    if HAS_RICH:
        args_str = json.dumps(args, indent=2, default=str)
        panel = Panel(
            Syntax(args_str, "json", theme="monokai", background_color="default"),
            title=f"[bold blue]🛠️  TOOL CALL: {tool_name}[/bold blue]",
            subtitle=f"[italic cyan]Route: {route}[/italic cyan]",
            border_style="blue",
            expand=False
        )
        console.print(panel)
    else:
        log.info("🛠️ TOOL CALL: %s | Route: %s | Args: %s", tool_name, route, json.dumps(args, default=str))


def _log_tool_result(tool_name: str, route: str, result: dict[str, Any]):
    is_error = not result.get("ok")
    if HAS_RICH:
        if is_error:
            error_msg = str(result.get("error", "Unknown error"))
            panel = Panel(
                Text(error_msg, style="bold red"),
                title=f"[bold red]❌ TOOL ERROR: {tool_name}[/bold red]",
                subtitle=f"[italic cyan]Route: {route}[/italic cyan]",
                border_style="red",
                expand=False
            )
            console.print(panel)
        else:
            output_str = _truncate_output(result.get("result"))
            panel = Panel(
                Syntax(output_str, "json", theme="monokai", background_color="default"),
                title=f"[bold green]✅ TOOL SUCCESS: {tool_name}[/bold green]",
                subtitle=f"[italic cyan]Route: {route}[/italic cyan]",
                border_style="green",
                expand=False
            )
            console.print(panel)
    else:
        if is_error:
            log.error("❌ TOOL ERROR: %s | Route: %s | Error: %s", tool_name, route, result.get("error"))
        else:
            output_str = _truncate_output(result.get("result"), max_len=500).replace("\n", " ")
            log.info("✅ TOOL SUCCESS: %s | Route: %s | Result: %s", tool_name, route, output_str)


SendJson = Callable[[dict[str, Any]], Awaitable[None]]


class ToolRouter:
    def __init__(self, send_json: SendJson):
        self._send_json = send_json
        self._pending_client: dict[str, asyncio.Future[dict[str, Any]]] = {}

    async def route_tool(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        metadata: dict[str, Any],
        turn_id: int,
        client_turn_id: Any,
        sentence_id: int,
        tool_call_id: str | None = None,
    ) -> dict[str, Any]:
        route = str(metadata.get("route") or "server").lower()
        _log_tool_call(tool_name, route, args)
        
        if route == "client":
            result = await self._route_client_tool(
                tool_name=tool_name,
                args=args,
                metadata=metadata,
                turn_id=turn_id,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                tool_call_id=tool_call_id,
            )
        elif route != "server":
            result = {"ok": False, "tool": tool_name, "error": f"Unsupported tool route: {route}"}
        else:
            result = await asyncio.to_thread(execute_tool, tool_name, args)
            
        _log_tool_result(tool_name, route, result)
        return result

    async def _route_client_tool(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        metadata: dict[str, Any],
        turn_id: int,
        client_turn_id: Any,
        sentence_id: int,
        tool_call_id: str | None,
    ) -> dict[str, Any]:
        request_id = tool_call_id or uuid4().hex
        timeout_ms = int(metadata.get("timeout_ms") or 8000)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_client[request_id] = future
        await self._send_json({
            "type": "client_tool_request",
            "tool_call_id": request_id,
            "tool": tool_name,
            "args": args,
            "timeout_ms": timeout_ms,
            "turn_id": turn_id,
            "client_turn_id": client_turn_id,
            "sentence_id": sentence_id,
        })
        try:
            response = await asyncio.wait_for(future, timeout=timeout_ms / 1000.0)
        except asyncio.TimeoutError:
            return {"ok": False, "tool": tool_name, "error": "Client tool timed out"}
        finally:
            self._pending_client.pop(request_id, None)
        return {
            "ok": bool(response.get("ok")),
            "tool": tool_name,
            "result": response.get("result"),
            "error": response.get("error"),
        }

    def accept_client_tool_result(self, payload: dict[str, Any]) -> bool:
        tool_call_id = str(payload.get("tool_call_id") or "")
        if not tool_call_id:
            return False
        future = self._pending_client.get(tool_call_id)
        if future is None or future.done():
            return False
        future.set_result({
            "ok": bool(payload.get("ok")),
            "result": payload.get("result"),
            "error": payload.get("error"),
        })
        return True

    def cancel_pending(self) -> None:
        for future in self._pending_client.values():
            if not future.done():
                future.cancel()
        self._pending_client.clear()


def tool_result_content(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=True, default=str)
