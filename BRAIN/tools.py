import ast
import datetime as dt
import json
import math
import operator
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable
from zoneinfo import ZoneInfo


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

_TOOLS: dict[str, ToolHandler] = {}
_SECRET_CACHE: dict[str, str] = {}
_LOCATION_CACHE: dict[str, Any] = {"data": None, "ts": 0.0}
_TAVILY_CLIENT: Any = None
_MAX_TOOL_TEXT_CHARS = 2000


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


def _get_secret(name: str, default: str = "") -> str:
    if name in _SECRET_CACHE:
        return _SECRET_CACHE[name]

    value = ""
    try:
        from kaggle_secrets import UserSecretsClient

        value = UserSecretsClient().get_secret(name) or ""
    except Exception:
        value = os.getenv(name, default)

    _SECRET_CACHE[name] = value
    return value


def _fetch_json(url: str, timeout: float = 3.0) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "LumiBot/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8")
            payload = json.loads(body)
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass
        return {"error": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"error": str(exc)}


def _clean_text(value: str) -> str:
    return " ".join(str(value or "").split())


def _truncate_text(value: str, limit: int = _MAX_TOOL_TEXT_CHARS) -> str:
    value = value or ""
    return value if len(value) <= limit else value[:limit].rstrip() + "... [TRUNCATED]"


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


@tool("location")
def location(args: dict[str, Any]) -> dict[str, Any]:
    del args
    cached = _LOCATION_CACHE.get("data")
    cached_at = float(_LOCATION_CACHE.get("ts") or 0.0)
    if isinstance(cached, dict) and time.time() - cached_at < 600:
        return cached

    data = _fetch_json("http://ip-api.com/json/", timeout=2.5)
    if data.get("status") == "fail":
        raise ToolExecutionError(str(data.get("message") or "Location unavailable"))
    if not data.get("city"):
        raise ToolExecutionError(str(data.get("error") or "Location unavailable"))

    result = {
        "city": data.get("city"),
        "region": data.get("regionName") or data.get("region"),
        "country": data.get("country"),
        "lat": data.get("lat"),
        "lon": data.get("lon"),
        "timezone": data.get("timezone"),
    }
    _LOCATION_CACHE.update({"data": result, "ts": time.time()})
    return result


@tool("get_weather")
def get_weather(args: dict[str, Any]) -> dict[str, Any]:
    api_key = _get_secret("WEATHER_API_KEY")
    if not api_key:
        raise ToolExecutionError("Missing WEATHER_API_KEY Kaggle secret or environment variable")

    query = str(args.get("location") or "").strip()
    if not query or query.lower() in {"here", "current", "auto"}:
        loc = location({})
        query = str(loc.get("city") or "auto:ip")

    params = urllib.parse.urlencode({"key": api_key, "q": query, "aqi": "no"})
    data = _fetch_json(f"http://api.weatherapi.com/v1/current.json?{params}", timeout=4.0)
    if data.get("error"):
        error = data["error"]
        if isinstance(error, dict):
            raise ToolExecutionError(str(error.get("message") or "Weather API unreachable"))
        raise ToolExecutionError(str(error))

    place = data.get("location") if isinstance(data.get("location"), dict) else {}
    current = data.get("current") if isinstance(data.get("current"), dict) else {}
    condition_data = current.get("condition") if isinstance(current.get("condition"), dict) else {}
    return {
        "location": place.get("name") or query,
        "region": place.get("region"),
        "country": place.get("country"),
        "localtime": place.get("localtime"),
        "temp_c": current.get("temp_c"),
        "temp_f": current.get("temp_f"),
        "temp": f"{current.get('temp_c')} C" if current.get("temp_c") is not None else None,
        "condition": condition_data.get("text"),
        "humidity": current.get("humidity"),
        "wind_kph": current.get("wind_kph"),
        "feelslike_c": current.get("feelslike_c"),
    }


@tool("search")
def search(args: dict[str, Any]) -> dict[str, Any]:
    global _TAVILY_CLIENT

    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolExecutionError("Missing search query")

    api_key = _get_secret("TAVILY_API_KEY")
    if not api_key:
        raise ToolExecutionError("Missing TAVILY_API_KEY Kaggle secret or environment variable")

    try:
        from tavily import TavilyClient
    except Exception as exc:
        raise ToolExecutionError("Missing tavily dependency. Install tavily-python.") from exc

    if _TAVILY_CLIENT is None:
        _TAVILY_CLIENT = TavilyClient(api_key=api_key)

    response = _TAVILY_CLIENT.search(
        query=query,
        search_depth=str(args.get("search_depth") or "advanced"),
        include_raw_content=False,
        max_results=min(max(int(args.get("max_results") or 5), 1), 8),
    )

    results: list[dict[str, Any]] = []
    total_chars = 0
    for item in response.get("results", []):
        if total_chars >= _MAX_TOOL_TEXT_CHARS:
            break
        if not isinstance(item, dict):
            continue
        content = _clean_text(str(item.get("content") or ""))
        remaining = _MAX_TOOL_TEXT_CHARS - total_chars
        content = _truncate_text(content, remaining)
        total_chars += len(content)
        results.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "content": content,
        })

    return {"query": query, "results": results, "count": len(results)}


@tool("wiki")
def wiki(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolExecutionError("Missing wiki query")

    quoted = urllib.parse.quote(query)
    data = _fetch_json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{quoted}", timeout=4.0)
    if not data.get("extract"):
        raise ToolExecutionError(str(data.get("detail") or data.get("error") or "Topic not found"))

    return {
        "title": data.get("title") or query,
        "summary": _truncate_text(str(data.get("extract") or ""), 1000),
        "url": ((data.get("content_urls") or {}).get("desktop") or {}).get("page"),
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
