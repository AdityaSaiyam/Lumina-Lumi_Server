import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


log = logging.getLogger("pipeline")

TOOLS_ENGINE_KEY = "tools_engine"
MAX_DISCOVERED_TOOLS = 3

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


SEARCH_TOOLS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_tools",
        "description": "Searches Lumi's tool registry and returns up to 3 relevant tool schemas for the current user request.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the tool capability needed."
                }
            },
            "required": ["query"],
        },
    },
}


@dataclass(frozen=True)
class ToolRecord:
    name: str
    schema: dict[str, Any]
    metadata: dict[str, Any]
    search_text: str


class ToolsEngine:
    def __init__(self, tools_path: str | Path | None = None, cache_dir: str | Path | None = None):
        base_dir = Path(__file__).resolve().parent
        self.tools_path = Path(tools_path) if tools_path else base_dir / "tools.json"
        self.cache_dir = Path(cache_dir) if cache_dir else self._default_cache_dir()
        self.records: dict[str, ToolRecord] = {}
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._vectors: dict[str, list[float]] = {}
        self._faiss_index: Any = None
        self._faiss_names: list[str] = []
        self._tools_hash = ""

    @staticmethod
    def _default_cache_dir() -> Path:
        kaggle_dir = Path("/kaggle/working")
        if kaggle_dir.exists() and os.access(kaggle_dir, os.W_OK):
            return kaggle_dir / "lumi_tools_index"
        return Path(".cache") / "lumi_tools_index"

    def load(self) -> "ToolsEngine":
        raw = self.tools_path.read_text(encoding="utf-8") if self.tools_path.exists() else "[]"
        self._tools_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        payload = json.loads(raw)
        if not isinstance(payload, list):
            raise ValueError("tools.json must contain a list")

        records: dict[str, ToolRecord] = {}
        for item in payload:
            record = self._parse_tool(item)
            if record.metadata.get("enabled", True):
                if record.name in records:
                    raise ValueError(f"Duplicate tool name in tools.json: {record.name}")
                records[record.name] = record
        self.records = records
        self._build_index()
        self._write_cache_marker()
        log.info("Tools engine loaded tools=%d cache=%s", len(self.records), self.cache_dir)
        return self

    def _parse_tool(self, item: Any) -> ToolRecord:
        if not isinstance(item, dict) or item.get("type") != "function":
            raise ValueError("Each tool must be an object with type=function")
        function = item.get("function")
        if not isinstance(function, dict):
            raise ValueError("Tool is missing function object")
        name = str(function.get("name") or "").strip()
        description = str(function.get("description") or "").strip()
        parameters = function.get("parameters")
        if not name or not description or not isinstance(parameters, dict):
            raise ValueError("Tool function requires name, description, and parameters")
        metadata = item.get("x_lumi") if isinstance(item.get("x_lumi"), dict) else {}
        route = str(metadata.get("route") or "server").lower()
        if route not in {"server", "client"}:
            raise ValueError(f"Tool {name} has unsupported x_lumi.route={route}")

        schema = {"type": "function", "function": function}
        search_text = " ".join([
            name,
            description,
            self._parameter_text(parameters),
            " ".join(str(k) for k in metadata.get("keywords", []) if k),
        ])
        return ToolRecord(name=name, schema=schema, metadata={**metadata, "route": route}, search_text=search_text)

    def _parameter_text(self, parameters: dict[str, Any]) -> str:
        props = parameters.get("properties")
        if not isinstance(props, dict):
            return ""
        parts: list[str] = []
        for key, value in props.items():
            parts.append(str(key))
            if isinstance(value, dict):
                parts.append(str(value.get("description") or ""))
                enum = value.get("enum")
                if isinstance(enum, list):
                    parts.extend(str(v) for v in enum)
        return " ".join(parts)

    def _write_cache_marker(self) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            marker = {"tools_hash": self._tools_hash, "tool_names": sorted(self.records)}
            (self.cache_dir / "manifest.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
        except Exception as exc:
            log.debug("Could not write tools index cache marker: %s", exc)

    def _tokens(self, text: str) -> list[str]:
        return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1]

    def _build_index(self) -> None:
        docs = {name: self._tokens(record.search_text) for name, record in self.records.items()}
        vocab = sorted({token for tokens in docs.values() for token in tokens})
        self._vocab = {token: idx for idx, token in enumerate(vocab)}
        if not vocab:
            self._idf = {}
            self._vectors = {}
            return
        doc_count = max(len(docs), 1)
        self._idf = {}
        for token in vocab:
            seen = sum(1 for tokens in docs.values() if token in set(tokens))
            self._idf[token] = math.log((1 + doc_count) / (1 + seen)) + 1.0
        self._vectors = {name: self._vectorize_tokens(tokens) for name, tokens in docs.items()}
        self._build_faiss_index()

    def _vectorize_tokens(self, tokens: list[str]) -> list[float]:
        vector = [0.0] * len(self._vocab)
        if not tokens:
            return vector
        counts: dict[str, int] = {}
        for token in tokens:
            if token in self._vocab:
                counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            vector[self._vocab[token]] = count * self._idf.get(token, 1.0)
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    def _vectorize_query(self, query: str) -> list[float]:
        return self._vectorize_tokens(self._tokens(query))

    def _build_faiss_index(self) -> None:
        self._faiss_index = None
        self._faiss_names = []
        if not self._vectors or not self._vocab:
            return
        try:
            import faiss  # type: ignore
            import numpy as np  # type: ignore

            names = list(self._vectors)
            matrix = np.array([self._vectors[name] for name in names], dtype="float32")
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            self._faiss_index = index
            self._faiss_names = names
        except Exception as exc:
            log.debug("FAISS unavailable for tools search, using lexical fallback: %s", exc)

    def prefetch(self, query: str, limit: int = MAX_DISCOVERED_TOOLS) -> list[dict[str, Any]]:
        return [record.schema for record in self.search_records(query, limit)]

    def search_tools(self, query: str, limit: int = MAX_DISCOVERED_TOOLS) -> dict[str, Any]:
        records = self.search_records(query, limit)
        return {
            "ok": True,
            "query": query,
            "tools": [
                {
                    "name": record.name,
                    "schema": record.schema,
                    "route": record.metadata.get("route", "server"),
                }
                for record in records
            ],
        }

    def search_records(self, query: str, limit: int = MAX_DISCOVERED_TOOLS) -> list[ToolRecord]:
        query_vector = self._vectorize_query(query)
        if not any(query_vector):
            return []
        limit = max(1, min(int(limit), MAX_DISCOVERED_TOOLS))
        if self._faiss_index is not None:
            try:
                import numpy as np  # type: ignore

                scores, indexes = self._faiss_index.search(np.array([query_vector], dtype="float32"), limit)
                records: list[ToolRecord] = []
                for score, idx in zip(scores[0], indexes[0]):
                    if idx < 0 or score <= 0:
                        continue
                    name = self._faiss_names[int(idx)]
                    records.append(self.records[name])
                return records
            except Exception as exc:
                log.debug("FAISS tool search failed, using fallback: %s", exc)
        scored = []
        for name, vector in self._vectors.items():
            score = sum(a * b for a, b in zip(query_vector, vector))
            if score > 0:
                scored.append((score, name))
        scored.sort(reverse=True)
        return [self.records[name] for _, name in scored[:limit]]

    def tool_metadata(self, name: str) -> dict[str, Any]:
        if name == "search_tools":
            return {"route": "server", "timeout_ms": 1000}
        record = self.records.get(name)
        return dict(record.metadata) if record else {"route": "server"}

    def tool_schema(self, name: str) -> dict[str, Any] | None:
        if name == "search_tools":
            return SEARCH_TOOLS_SCHEMA
        record = self.records.get(name)
        return record.schema if record else None

    def llm_tools(self, query: str | None = None, include_names: set[str] | None = None) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [SEARCH_TOOLS_SCHEMA]
        seen = {"search_tools"}
        for name in include_names or set():
            schema = self.tool_schema(name)
            if schema and name not in seen:
                tools.append(schema)
                seen.add(name)
        if query:
            for schema in self.prefetch(query):
                name = schema["function"]["name"]
                if name not in seen:
                    tools.append(schema)
                    seen.add(name)
        return tools

    def discovered_names_from_result(self, result: dict[str, Any]) -> set[str]:
        names: set[str] = set()
        for item in result.get("tools", []) if isinstance(result, dict) else []:
            if isinstance(item, dict) and item.get("name") in self.records:
                names.add(str(item["name"]))
        return names


def load_tools_engine(models: dict[str, Any]) -> ToolsEngine:
    engine = ToolsEngine().load()
    models[TOOLS_ENGINE_KEY] = engine
    return engine
