"""Stdlib ThreadingHTTPServer exposing Smart LLM Router API and static web dashboard."""

from __future__ import annotations

import argparse
import dataclasses
import json
import mimetypes
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from smart_router.benchmarks.runner import (
    DEFAULT_REPORT_PATH,
    load_benchmark_cases,
    run_benchmark,
)
from smart_router.config import PROJECT_ROOT, load_config, resolve_project_path
from smart_router.contracts import ProviderType, RuntimeConfig
from smart_router.layers.fast_path import FAST_PATH_RULES_METADATA
from smart_router.router import SmartLLMRouter


def _serialize(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _serialize(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(v) for v in obj]
    return obj


class _RouterServerState:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.router = SmartLLMRouter(config)
        self.web_root = (PROJECT_ROOT / "web").resolve()
        self.workload_cases_count = len(load_benchmark_cases())


def _make_handler(state: _RouterServerState) -> type[BaseHTTPRequestHandler]:
    class RouterRequestHandler(BaseHTTPRequestHandler):
        server_version = "SmartLLMRouter/0.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(_serialize(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                length = 0
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}

        def _serve_static(self, raw_path: str) -> None:
            # Iteratively URL-decode (up to 4 passes) and screen null bytes to block nested traversal
            decoded = raw_path
            if "\x00" in decoded:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid path character."})
                return
            for _ in range(4):
                next_decoded = unquote(decoded)
                if "\x00" in next_decoded:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid path character."})
                    return
                if next_decoded == decoded:
                    break
                decoded = next_decoded

            rel = decoded.lstrip("/")
            if not rel:
                rel = "index.html"
            if "\\" in rel or ".." in rel.split("/"):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Path traversal blocked."})
                return

            web_root = state.web_root
            if not web_root.is_dir():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "Static web directory is not available yet."},
                )
                return

            candidate = (web_root / rel).resolve()
            if not candidate.is_relative_to(web_root):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Path traversal blocked."})
                return

            if candidate.is_dir():
                candidate = (candidate / "index.html").resolve()
                if not candidate.is_relative_to(web_root):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Path traversal blocked."})
                    return

            if not candidate.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static file not found."})
                return

            mime_type, _ = mimetypes.guess_type(str(candidate))
            content = candidate.read_bytes()
            is_text = (mime_type or "").startswith("text/") or mime_type in (
                "application/javascript",
                "application/json",
            )
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type",
                f"{mime_type or 'application/octet-stream'}; charset=utf-8"
                if is_text
                else (mime_type or "application/octet-stream"),
            )
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                configured_providers = [ProviderType.DEMO.value, ProviderType.OLLAMA.value]
                if state.config.gemini_api_key:
                    configured_providers.append(ProviderType.GEMINI.value)
                if state.config.openai_api_key:
                    configured_providers.append(ProviderType.OPENAI_COMPAT.value)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "provider": state.config.provider.value,
                        "available_providers": [p.value for p in ProviderType],
                        "configured_providers": configured_providers,
                        "confidence_threshold": state.config.confidence_threshold,
                        "complexity_escalation": state.config.complexity_escalation,
                        "intents_loaded": len(state.router.classifier.intents_catalog),
                        "workload_cases": state.workload_cases_count,
                    },
                )
                return

            if path == "/api/intents":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "intents": state.router.classifier.intents_catalog,
                        "fast_path_rules": FAST_PATH_RULES_METADATA,
                    },
                )
                return

            if path == "/api/traces":
                qs = parse_qs(parsed.query)
                try:
                    limit = int(qs.get("limit", ["25"])[0])
                except (ValueError, IndexError):
                    limit = 25
                traces = state.router.telemetry.list_traces(limit=limit)
                summary = state.router.telemetry.get_summary()
                self._send_json(HTTPStatus.OK, {"traces": traces, "summary": summary})
                return

            if path == "/api/benchmark":
                report_path = resolve_project_path(DEFAULT_REPORT_PATH)
                if not report_path.is_file():
                    self._send_json(HTTPStatus.OK, {"status": "not_run", "report": None})
                    return
                report_data = json.loads(report_path.read_text(encoding="utf-8"))
                self._send_json(HTTPStatus.OK, {"status": "ok", "report": report_data})
                return

            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/route":
                prompt = str(body.get("prompt", ""))
                provider = body.get("provider")
                threshold = body.get("confidence_threshold")
                try:
                    threshold_val = float(threshold) if threshold is not None else None
                    resp = state.router.route(
                        prompt=prompt,
                        provider_override=str(provider) if provider else None,
                        confidence_threshold_override=threshold_val,
                    )
                    self._send_json(HTTPStatus.OK, resp)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/benchmark/run":
                provider = body.get("provider")
                threshold = body.get("confidence_threshold")
                try:
                    threshold_val = float(threshold) if threshold is not None else None
                    report = run_benchmark(
                        config=state.config,
                        provider_override=str(provider) if provider else None,
                        confidence_threshold_override=threshold_val,
                    )
                    self._send_json(HTTPStatus.OK, {"status": "ok", "report": report})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    return RouterRequestHandler


def create_server(config: RuntimeConfig | None = None) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer without blocking."""
    cfg = config or load_config()
    state = _RouterServerState(cfg)
    handler = _make_handler(state)
    return ThreadingHTTPServer((cfg.app_host, cfg.app_port), handler)


def run_server(config: RuntimeConfig | None = None) -> None:
    """Run ThreadingHTTPServer until KeyboardInterrupt."""
    cfg = config or load_config()
    server = create_server(cfg)
    print(f"Smart LLM Router listening on http://{cfg.app_host}:{cfg.app_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smart LLM Router HTTP API server.")
    parser.add_argument("--host", default=None, help="Bind host override.")
    parser.add_argument("--port", type=int, default=None, help="Bind port override.")
    args = parser.parse_args()

    cfg = load_config()
    if args.host:
        cfg.app_host = args.host
    if args.port:
        cfg.app_port = args.port
    run_server(cfg)


if __name__ == "__main__":
    main()
