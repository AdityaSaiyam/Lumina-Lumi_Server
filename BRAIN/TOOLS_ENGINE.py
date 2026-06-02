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
MIN_TOOL_CONFIDENCE = 0.45

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_MATH_EXPR_RE = re.compile(r"\d+\s*(?:[+\-*/%]|\*\*)\s*\d+")

_SYMBOL_WORDS = {
    "+": " plus add addition sum",
    "-": " minus subtract subtraction difference",
    "*": " multiply multiplication times product",
    "/": " divide division quotient",
    "%": " modulo remainder percent",
    "=": " equals result answer",
    "(": " parentheses bracket",
    ")": " parentheses bracket",
}

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "tell",
    "the",
    "this",
    "to",
    "was",
    "when",
    "where",
    "who",
    "why",
    "what",
    "whats",
    "which",
    "with",
    "you",
    "your",
}

_INFO_QUERY_PREFIXES = (
    "who is",
    "what is",
    "what are",
    "tell me about",
    "explain",
    "define",
    "give me info",
    "information on",
    "history of",
)

_SYSTEM_TERMS = {
    "cpu",
    "core",
    "disk",
    "gpu",
    "hardware",
    "load",
    "memory",
    "processor",
    "ram",
    "resource",
    "resources",
    "stats",
    "status",
    "storage",
    "system",
    "temperature",
    "thermal",
    "usage",
}

_TIME_TERMS = {"time", "date", "day", "clock", "today", "now", "timezone", "calendar"}
_MATH_TERMS = {
    "add",
    "addition",
    "answer",
    "arithmetic",
    "calculate",
    "calculator",
    "compute",
    "divide",
    "division",
    "equal",
    "equals",
    "equation",
    "expression",
    "math",
    "minus",
    "mod",
    "modulo",
    "multiply",
    "plus",
    "product",
    "remainder",
    "result",
    "solve",
    "subtract",
    "sum",
    "times",
}
_APP_TERMS = {"app", "application", "browser", "chrome", "launch", "open", "program", "run", "software", "spotify", "start", "terminal"}
_SCREENSHOT_TERMS = {"capture", "display", "image", "monitor", "photo", "screen", "screenshot", "snap", "snapshot"}
_ACTION_TERMS = _APP_TERMS | _SCREENSHOT_TERMS | {"execute", "tool", "client", "device"}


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


@dataclass(frozen=True)
class ToolSearchHit:
    record: ToolRecord
    confidence: float
    vector_score: float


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
            " ".join(self._metadata_strings(metadata, "aliases")),
            " ".join(self._metadata_strings(metadata, "keywords")),
            " ".join(self._metadata_strings(metadata, "example_queries")),
        ])
        return ToolRecord(name=name, schema=schema, metadata={**metadata, "route": route}, search_text=search_text)

    def _metadata_strings(self, metadata: dict[str, Any], key: str) -> list[str]:
        value = metadata.get(key)
        if isinstance(value, list):
            return [str(item) for item in value if item]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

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

    def _normalize_text(self, text: str) -> str:
        return " ".join(str(text or "").replace("_", " ").lower().split())

    def _tokens(self, text: str) -> list[str]:
        expanded = self._expand_query_text(self._normalize_text(text))
        return [
            token
            for token in (t.lower() for t in _TOKEN_RE.findall(expanded))
            if len(token) > 1 and token not in _STOP_WORDS
        ]

    def _meaningful_tokens(self, text: str) -> set[str]:
        return set(self._tokens(text))

    def _tool_phrases(self, record: ToolRecord) -> list[str]:
        function = record.schema["function"]
        metadata = record.metadata
        phrases = [
            record.name,
            function.get("description", ""),
            *self._metadata_strings(metadata, "aliases"),
            *self._metadata_strings(metadata, "keywords"),
            *self._metadata_strings(metadata, "example_queries"),
        ]
        return [self._normalize_text(str(phrase)) for phrase in phrases if self._normalize_text(str(phrase))]

    def _tool_profile(self, record: ToolRecord) -> dict[str, bool]:
        function = record.schema["function"]
        combined = self._normalize_text(
            " ".join([
                record.name,
                function.get("description", ""),
                " ".join(self._metadata_strings(record.metadata, "keywords")),
            ])
        )
        tokens = self._meaningful_tokens(combined)
        return {
            "is_time_tool": bool(tokens & _TIME_TERMS),
            "is_math_tool": bool(tokens & _MATH_TERMS),
            "is_system_tool": bool(tokens & _SYSTEM_TERMS),
            "is_app_tool": bool(tokens & _APP_TERMS),
            "is_screenshot_tool": bool(tokens & _SCREENSHOT_TERMS),
            "is_client_tool": str(record.metadata.get("route") or "server").lower() == "client",
            "is_action_tool": bool(tokens & _ACTION_TERMS),
        }

    def _query_profile(self, query: str) -> dict[str, Any]:
        normalized = self._normalize_text(query)
        tokens = self._meaningful_tokens(query)
        has_number = any(ch.isdigit() for ch in query or "")
        return {
            "normalized": normalized,
            "tokens": tokens,
            "is_info_query": normalized.startswith(_INFO_QUERY_PREFIXES),
            "is_time_query": bool(tokens & _TIME_TERMS),
            "is_math_query": bool(tokens & _MATH_TERMS) or bool(_MATH_EXPR_RE.search(query or "")),
            "is_system_query": bool(tokens & _SYSTEM_TERMS),
            "is_app_query": bool(tokens & _APP_TERMS),
            "is_screenshot_query": bool(tokens & _SCREENSHOT_TERMS),
            "has_action_terms": bool(tokens & _ACTION_TERMS),
            "has_number": has_number,
        }

    def _lexical_overlap_score(self, query_tokens: set[str], tool_tokens: set[str]) -> float:
        if not query_tokens or not tool_tokens:
            return 0.0
        overlap = len(query_tokens & tool_tokens)
        if overlap <= 0:
            return 0.0
        recall = overlap / len(query_tokens)
        precision = overlap / len(tool_tokens)
        return min(1.0, (recall * 0.75) + (precision * 0.25))

    def _phrase_match_bonus(self, query_text: str, phrases: list[str], tool_name: str) -> float:
        bonus = 0.0
        normalized_tool_name = self._normalize_text(tool_name)
        for phrase in phrases:
            if not phrase:
                continue
            if query_text == phrase:
                bonus = max(bonus, 0.24)
            elif phrase in query_text:
                bonus = max(bonus, 0.16)
            elif len(phrase) > 8 and query_text in phrase:
                bonus = max(bonus, 0.08)
        if normalized_tool_name and normalized_tool_name in query_text:
            bonus = max(bonus, 0.12)
        return bonus

    def _intent_adjustment(self, query_profile: dict[str, Any], tool_profile: dict[str, bool]) -> float:
        adjustment = 0.0
        if query_profile["is_time_query"] and tool_profile["is_time_tool"]:
            adjustment += 0.18
        if query_profile["is_math_query"] and tool_profile["is_math_tool"]:
            adjustment += 0.22
        if query_profile["is_system_query"] and tool_profile["is_system_tool"]:
            adjustment += 0.18
        if query_profile["is_app_query"] and tool_profile["is_app_tool"]:
            adjustment += 0.16
        if query_profile["is_screenshot_query"] and tool_profile["is_screenshot_tool"]:
            adjustment += 0.18
        if query_profile["is_app_query"] and tool_profile["is_screenshot_tool"] and not tool_profile["is_app_tool"]:
            adjustment -= 0.22
        if query_profile["is_screenshot_query"] and tool_profile["is_app_tool"] and not tool_profile["is_screenshot_tool"]:
            adjustment -= 0.25
        if query_profile["is_system_query"] and not tool_profile["is_system_tool"]:
            adjustment -= 0.10
        if query_profile["is_time_query"] and not tool_profile["is_time_tool"]:
            adjustment -= 0.08
        if query_profile["is_info_query"] and tool_profile["is_action_tool"] and not query_profile["has_action_terms"]:
            adjustment -= 0.18
        if query_profile["has_number"] and tool_profile["is_math_tool"] and query_profile["is_math_query"]:
            adjustment += 0.08
        if query_profile["has_action_terms"] and tool_profile["is_client_tool"]:
            adjustment += 0.04
        return adjustment

    def _rerank_score(self, query_profile: dict[str, Any], record: ToolRecord, vector_score: float) -> float:
        phrases = self._tool_phrases(record)
        tool_tokens = {token for phrase in phrases for token in self._meaningful_tokens(phrase)}
        lexical_score = self._lexical_overlap_score(query_profile["tokens"], tool_tokens)
        phrase_bonus = self._phrase_match_bonus(query_profile["normalized"], phrases, record.name)
        intent_bonus = self._intent_adjustment(query_profile, self._tool_profile(record))
        score = (vector_score * 0.68) + (lexical_score * 0.22) + phrase_bonus + intent_bonus
        return max(0.0, min(1.0, score))

    def _expand_query_text(self, text: str) -> str:
        text = text or ""
        additions: list[str] = []
        for symbol, words in _SYMBOL_WORDS.items():
            if symbol in text:
                additions.append(words)
        if _MATH_EXPR_RE.search(text):
            additions.append("math calculate compute arithmetic expression result solve")
        lowered = text.lower()
        if any(word in lowered for word in ("what is", "equals", "equal to", "solve", "answer")) and any(ch.isdigit() for ch in text):
            additions.append("math calculate compute arithmetic expression result")
        return " ".join([text, *additions])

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

    def prefetch(
        self,
        query: str,
        limit: int = MAX_DISCOVERED_TOOLS,
        min_confidence: float = MIN_TOOL_CONFIDENCE,
    ) -> list[dict[str, Any]]:
        return [record.schema for record in self.search_records(query, limit, min_confidence)]

    def search_tools(
        self,
        query: str,
        limit: int = MAX_DISCOVERED_TOOLS,
        min_confidence: float = MIN_TOOL_CONFIDENCE,
    ) -> dict[str, Any]:
        hits = self._ranked_hits(query, limit, min_confidence)
        return {
            "ok": True,
            "query": query,
            "min_confidence": min_confidence,
            "returned_count": len(hits),
            "tools": [
                self.recommendation_details(hit.record, rank=rank, confidence=hit.confidence)
                for rank, hit in enumerate(hits, start=1)
            ],
        }

    def recommendation_details(
        self,
        record: ToolRecord,
        rank: int | None = None,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        function = record.schema["function"]
        parameters = function.get("parameters", {})
        required = parameters.get("required", []) if isinstance(parameters, dict) else []
        properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
        return {
            "name": record.name,
            "rank": rank,
            "confidence_score": round(confidence, 4) if confidence is not None else None,
            "route": record.metadata.get("route", "server"),
            "schema": record.schema,
            "syntax": {
                "type": "function",
                "name": record.name,
                "arguments_schema": parameters,
                "required": required,
                "example_call": {
                    "name": record.name,
                    "arguments": self._example_arguments(properties, required),
                },
            },
            "details": {
                "description": function.get("description", ""),
                "parameters": [
                    {
                        "name": key,
                        "type": value.get("type", "any") if isinstance(value, dict) else "any",
                        "required": key in required,
                        "description": value.get("description", "") if isinstance(value, dict) else "",
                        "enum": value.get("enum") if isinstance(value, dict) else None,
                    }
                    for key, value in properties.items()
                ],
            },
            "context": {
                "route": record.metadata.get("route", "server"),
                "aliases": self._metadata_strings(record.metadata, "aliases"),
                "keywords": self._metadata_strings(record.metadata, "keywords"),
                "example_queries": self._metadata_strings(record.metadata, "example_queries"),
                "timeout_ms": record.metadata.get("timeout_ms"),
                "use_when": function.get("description", ""),
            },
        }

    def _example_arguments(self, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
        examples: dict[str, Any] = {}
        for key in required:
            spec = properties.get(key, {})
            if not isinstance(spec, dict):
                examples[key] = "value"
                continue
            enum = spec.get("enum")
            if isinstance(enum, list) and enum:
                examples[key] = enum[0]
            elif spec.get("type") == "boolean":
                examples[key] = True
            elif spec.get("type") in {"number", "integer"}:
                examples[key] = 0
            elif key == "expression":
                examples[key] = "2 + 2"
            else:
                examples[key] = "value"
        return examples

    def search_records(
        self,
        query: str,
        limit: int = MAX_DISCOVERED_TOOLS,
        min_confidence: float = MIN_TOOL_CONFIDENCE,
    ) -> list[ToolRecord]:
        return [hit.record for hit in self._ranked_hits(query, limit, min_confidence)]

    def _ranked_hits(
        self,
        query: str,
        limit: int = MAX_DISCOVERED_TOOLS,
        min_confidence: float = MIN_TOOL_CONFIDENCE,
    ) -> list[ToolSearchHit]:
        query_vector = self._vectorize_query(query)
        limit = max(1, min(int(limit), MAX_DISCOVERED_TOOLS))
        min_confidence = max(0.0, min(float(min_confidence), 1.0))
        if not any(query_vector):
            return []

        query_profile = self._query_profile(query)
        candidates: list[tuple[float, str]] = []
        if self._faiss_index is not None:
            try:
                import numpy as np  # type: ignore

                search_limit = min(max(limit * 5, 8), len(self._faiss_names))
                scores, indexes = self._faiss_index.search(np.array([query_vector], dtype="float32"), search_limit)
                for score, idx in zip(scores[0], indexes[0]):
                    if idx < 0 or score <= 0:
                        continue
                    name = self._faiss_names[int(idx)]
                    candidates.append((float(score), name))
            except Exception as exc:
                log.debug("FAISS tool search failed, using fallback: %s", exc)
                candidates = []

        if not candidates:
            for name, vector in self._vectors.items():
                score = sum(a * b for a, b in zip(query_vector, vector))
                if score > 0:
                    candidates.append((score, name))

        seen: set[str] = set()
        hits: list[ToolSearchHit] = []
        for vector_score, name in candidates:
            if name in seen or name not in self.records:
                continue
            seen.add(name)
            record = self.records[name]
            confidence = self._rerank_score(query_profile, record, vector_score)
            hits.append(ToolSearchHit(record=record, confidence=confidence, vector_score=vector_score))

        for record in self.records.values():
            if record.name in seen:
                continue
            confidence = self._rerank_score(query_profile, record, 0.0)
            if confidence <= 0:
                continue
            hits.append(ToolSearchHit(record=record, confidence=confidence, vector_score=0.0))
            seen.add(record.name)

        hits.sort(key=lambda hit: (hit.confidence, hit.vector_score, hit.record.name), reverse=True)
        return [hit for hit in hits if hit.confidence >= min_confidence][:limit]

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
