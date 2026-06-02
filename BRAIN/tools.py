import ast
import datetime as dt
import math
import operator
import os
import shutil
import time
from typing import Any, Callable
from zoneinfo import ZoneInfo


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

_TOOLS: dict[str, ToolHandler] = {}


class ToolExecutionError(RuntimeError):
    pass


def tool(name: str) -> Callable[[ToolHandler], ToolHandler]:
    def _decorator(fn: ToolHandler) -> ToolHandler:
        _TOOLS[name] = fn
        return fn

    return _decorator


def available_server_tools() -> set[str]:
    return set(_TOOLS)


def execute_tool(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    handler = _TOOLS.get(name)
    if handler is None:
        return {"ok": False, "tool": name, "error": f"No server implementation registered for {name}"}

    try:
        result = handler(args or {})
        return {"ok": True, "tool": name, "result": result}
    except Exception as exc:
        return {"ok": False, "tool": name, "error": str(exc)}


def _read_cpu_percent() -> float | None:
    try:
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            first = fh.readline().split()[1:]
        values = [int(v) for v in first]
        idle_1 = values[3] + values[4]
        total_1 = sum(values)
        time.sleep(0.08)
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            second = fh.readline().split()[1:]
        values = [int(v) for v in second]
        idle_2 = values[3] + values[4]
        total_2 = sum(values)
        total_delta = total_2 - total_1
        idle_delta = idle_2 - idle_1
        if total_delta <= 0:
            return None
        return round((1.0 - idle_delta / total_delta) * 100.0, 2)
    except Exception:
        return None


def _read_meminfo() -> dict[str, float] | None:
    try:
        data: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                key, value = line.split(":", 1)
                data[key] = int(value.strip().split()[0]) * 1024
        total = data.get("MemTotal")
        available = data.get("MemAvailable")
        if not total or available is None:
            return None
        used = total - available
        return {
            "total_gb": round(total / (1024**3), 2),
            "used_gb": round(used / (1024**3), 2),
            "available_gb": round(available / (1024**3), 2),
            "used_percent": round(used / total * 100.0, 2),
        }
    except Exception:
        return None


def _read_temperatures(unit: str) -> list[dict[str, Any]]:
    temps: list[dict[str, Any]] = []
    base = "/sys/class/thermal"
    if not os.path.isdir(base):
        return temps
    for entry in sorted(os.listdir(base)):
        temp_path = os.path.join(base, entry, "temp")
        if not os.path.exists(temp_path):
            continue
        try:
            with open(temp_path, "r", encoding="utf-8") as fh:
                celsius = float(fh.read().strip()) / 1000.0
            value = celsius if unit == "celsius" else celsius * 9.0 / 5.0 + 32.0
            temps.append({"sensor": entry, "value": round(value, 2), "unit": unit})
        except Exception:
            continue
    return temps


@tool("get_system_stats")
def get_system_stats(args: dict[str, Any]) -> dict[str, Any]:
    detailed = bool(args.get("detailed"))
    unit = str(args.get("unit") or "celsius").lower()
    if unit not in {"celsius", "fahrenheit"}:
        unit = "celsius"

    disk = shutil.disk_usage("/")
    result: dict[str, Any] = {
        "cpu_percent": _read_cpu_percent(),
        "memory": _read_meminfo(),
        "disk": {
            "total_gb": round(disk.total / (1024**3), 2),
            "used_gb": round(disk.used / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
            "used_percent": round(disk.used / disk.total * 100.0, 2) if disk.total else None,
        },
        "temperatures": _read_temperatures(unit),
    }
    if detailed:
        result["load_average"] = os.getloadavg() if hasattr(os, "getloadavg") else None
        result["cpu_count"] = os.cpu_count()
    return result


@tool("get_current_time")
def get_current_time(args: dict[str, Any]) -> dict[str, Any]:
    timezone = str(args.get("timezone") or "").strip()
    tz = ZoneInfo(timezone) if timezone else dt.datetime.now().astimezone().tzinfo
    now = dt.datetime.now(tz)
    return {
        "iso": now.isoformat(),
        "timezone": str(timezone or now.tzinfo),
        "date": now.date().isoformat(),
        "time": now.strftime("%H:%M:%S"),
    }


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_math(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math(node.left)
        right = _eval_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ToolExecutionError("Exponent is too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math(node.operand))
    raise ToolExecutionError("Only basic arithmetic expressions are supported")


@tool("calculate")
def calculate(args: dict[str, Any]) -> dict[str, Any]:
    expression = str(args.get("expression") or "").strip()
    if not expression:
        raise ToolExecutionError("Missing expression")
    tree = ast.parse(expression, mode="eval")
    result = _eval_math(tree)
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ToolExecutionError("Result is not finite")
    return {"expression": expression, "result": result}
