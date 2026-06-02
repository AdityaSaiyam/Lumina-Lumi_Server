import asyncio
import json
from typing import Any, Awaitable, Callable
from uuid import uuid4

from BRAIN.tools import execute_tool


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
        if route == "client":
            return await self._route_client_tool(
                tool_name=tool_name,
                args=args,
                metadata=metadata,
                turn_id=turn_id,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                tool_call_id=tool_call_id,
            )
        if route != "server":
            return {"ok": False, "tool": tool_name, "error": f"Unsupported tool route: {route}"}
        return await asyncio.to_thread(execute_tool, tool_name, args)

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
