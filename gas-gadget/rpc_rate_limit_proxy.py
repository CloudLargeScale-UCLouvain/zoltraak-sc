#!/usr/bin/env python3
"""Rate-limited caching JSON-RPC proxy for parallel archive-fork workers."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import requests


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second
        self.next_request = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(self.next_request - now, 0.0)
            self.next_request = max(self.next_request, now) + self.interval
        if delay:
            time.sleep(delay)


class ProxyState:
    def __init__(
        self,
        *,
        upstream: str,
        requests_per_second: float,
        max_retries: int,
        timeout: float,
    ) -> None:
        self.upstream = upstream
        self.max_retries = max_retries
        self.timeout = timeout
        self.limiter = RateLimiter(requests_per_second)
        self.cache: dict[str, dict[str, Any]] = {}
        self.inflight: dict[str, threading.Event] = {}
        self.cache_lock = threading.Lock()
        self.local = threading.local()
        self.stats = {
            "requests": 0,
            "upstream": 0,
            "cache_hits": 0,
            "rate_limit_retries": 0,
        }
        self.stats_lock = threading.Lock()

    def session(self) -> requests.Session:
        session = getattr(self.local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": "gas-archive-proxy/0.1"})
            self.local.session = session
        return session

    @staticmethod
    def cache_key(request: dict[str, Any]) -> str | None:
        method = str(request.get("method") or "")
        params = request.get("params") or []
        dynamic_tags = {"latest", "pending", "safe", "finalized"}
        if method.startswith(("eth_send", "anvil_", "evm_", "debug_", "txpool_")):
            return None
        if any(value in dynamic_tags for value in flatten(params)):
            return None
        return json.dumps(
            {"method": method, "params": params},
            sort_keys=True,
            separators=(",", ":"),
        )

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        with self.stats_lock:
            self.stats["requests"] += 1
        cache_key = self.cache_key(request)
        if cache_key is None:
            return self.fetch(request)

        owner = False
        with self.cache_lock:
            cached = self.cache.get(cache_key)
            if cached is not None:
                with self.stats_lock:
                    self.stats["cache_hits"] += 1
                return with_request_id(cached, request.get("id"))
            event = self.inflight.get(cache_key)
            if event is None:
                event = threading.Event()
                self.inflight[cache_key] = event
                owner = True

        if not owner:
            event.wait()
            with self.cache_lock:
                cached = self.cache.get(cache_key)
            if cached is not None:
                with self.stats_lock:
                    self.stats["cache_hits"] += 1
                return with_request_id(cached, request.get("id"))
            return self.fetch(request)

        try:
            response = self.fetch(request)
            if "error" not in response:
                with self.cache_lock:
                    self.cache[cache_key] = with_request_id(response, None)
            return response
        finally:
            with self.cache_lock:
                self.inflight.pop(cache_key, None)
                event.set()

    def fetch(self, request: dict[str, Any]) -> dict[str, Any]:
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            with self.stats_lock:
                self.stats["upstream"] += 1
            try:
                response = self.session().post(
                    self.upstream,
                    json=request,
                    timeout=self.timeout,
                )
                payload = response.json()
            except Exception as exc:  # noqa: BLE001 - returned as JSON-RPC error.
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 30.0)
                    continue
                return rpc_error(request.get("id"), -32098, f"upstream request failed: {exc}")

            if response.status_code == 429 or is_rate_limit_error(payload):
                with self.stats_lock:
                    self.stats["rate_limit_retries"] += 1
                if attempt < self.max_retries:
                    retry_after = response.headers.get("retry-after")
                    time.sleep(float(retry_after) if retry_after else delay)
                    delay = min(delay * 2, 30.0)
                    continue
            return with_request_id(payload, request.get("id"))

        return rpc_error(request.get("id"), -32097, "upstream rate limit retries exhausted")


def flatten(value: Any) -> list[Any]:
    if isinstance(value, list):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(flatten(item))
        return flattened
    if isinstance(value, dict):
        flattened = []
        for item in value.values():
            flattened.extend(flatten(item))
        return flattened
    return [value]


def with_request_id(payload: dict[str, Any], request_id: Any) -> dict[str, Any]:
    result = dict(payload)
    result["jsonrpc"] = "2.0"
    result["id"] = request_id
    return result


def rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def is_rate_limit_error(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    error = payload.get("error") or {}
    text = str(error.get("message") or "").lower()
    return error.get("code") == -32097 or "rate limit" in text


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "ProxyServer"

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
        try:
            length = int(self.headers.get("content-length") or 0)
            incoming = json.loads(self.rfile.read(length))
            if isinstance(incoming, list):
                outgoing = [self.server.state.request(item) for item in incoming]
            else:
                outgoing = self.server.state.request(incoming)
            body = json.dumps(outgoing, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - keep proxy alive.
            body = json.dumps(rpc_error(None, -32603, str(exc))).encode()
            try:
                self.send_response(500)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class ProxyServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], state: ProxyState) -> None:
        super().__init__(address, Handler)
        self.state = state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18546)
    parser.add_argument("--requests-per-second", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.requests_per_second <= 0:
        raise SystemExit("--requests-per-second must be positive")
    state = ProxyState(
        upstream=args.upstream,
        requests_per_second=args.requests_per_second,
        max_retries=args.max_retries,
        timeout=args.timeout,
    )
    server = ProxyServer((args.host, args.port), state)
    print(
        f"proxy listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"at {args.requests_per_second:g} req/s",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print(json.dumps(state.stats, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
