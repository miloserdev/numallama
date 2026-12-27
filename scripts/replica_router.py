#!/usr/bin/env python3
"""Sticky HTTP router for numallama NUMA replicas.

    replica_router.py LISTEN_PORT BACKEND [BACKEND ...]
    BACKEND = host:port

Routes by x-session-id / x-opencode-session-id / x-conversation-id or the JSON
session_id/conversation_id, so a conversation keeps its KV cache on one replica.
Requests without a session pick the least-loaded healthy replica (active/queued
from each backend's /metrics, refreshed with a short TTL; round-robin on ties).
HTTP 503/429 from a replica is retried on another healthy replica; when all
replicas are unhealthy or at --max-inflight, the router answers 503 with
Retry-After instead of piling more work onto them. Streaming responses (SSE)
are relayed chunk-by-chunk; non-streaming responses are buffered and get
Content-Length.
"""
import argparse
import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BACKENDS = []
STICKY = {}
LOCK = threading.Lock()
RR = 0
MAX_INFLIGHT = 0
SESSION_HEADERS = ("x-session-id", "x-opencode-session-id", "x-conversation-id")
PROBE_TTL = 1.0


class Backend:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.active = 0
        self.queued = 0
        self.ok = True
        self.t_probe = 0.0
        self.inflight = 0

    def score(self):
        return self.active * 2 + self.queued


def parse_backend(s):
    host, _, port = s.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError("backend must be host:port")
    return host, int(port)


def session_of(headers, body):
    for h in SESSION_HEADERS:
        v = headers.get(h)
        if v:
            return v.strip()
    try:
        o = json.loads(body.decode("utf-8")) if body else None
        if isinstance(o, dict):
            for k in ("session_id", "conversation_id"):
                v = o.get(k)
                if isinstance(v, str) and v:
                    return v
    except Exception:
        pass
    return ""


def probe(idx):
    """Refresh one backend's load from /metrics (caller holds LOCK)."""
    b = BACKENDS[idx]
    now = time.time()
    if now - b.t_probe < PROBE_TTL:
        return
    b.t_probe = now
    conn = None
    try:
        conn = http.client.HTTPConnection(b.host, b.port, timeout=0.5)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        data = resp.read()
        if resp.status == 200:
            m = json.loads(data.decode("utf-8", "replace"))
            b.active = int(m.get("active", 0) or 0)
            b.queued = int(m.get("queued", 0) or 0)
        b.ok = True  # reachable (401 on /metrics with an API key is still healthy)
    except Exception:
        b.ok = False
    finally:
        if conn is not None:
            conn.close()


def healthy_candidates(exclude=()):
    out = []
    for i in range(len(BACKENDS)):
        if i in exclude:
            continue
        probe(i)
        b = BACKENDS[i]
        if b.ok and (MAX_INFLIGHT <= 0 or b.inflight < MAX_INFLIGHT):
            out.append(i)
    return out


def pick(sid):
    global RR
    with LOCK:
        if sid and sid in STICKY:
            i = STICKY[sid]
            probe(i)
            b = BACKENDS[i]
            if b.ok and (MAX_INFLIGHT <= 0 or b.inflight < MAX_INFLIGHT):
                return i
        cand = healthy_candidates()
        if not cand:
            return -1
        # least loaded; break ties by round-robin order
        n = len(BACKENDS)
        start = RR % n
        RR += 1
        cand.sort(key=lambda i: (BACKENDS[i].score() + BACKENDS[i].inflight, (i - start) % n))
        idx = cand[0]
        if sid:
            STICKY[sid] = idx
        return idx


def mark_down(idx):
    with LOCK:
        for k, v in list(STICKY.items()):
            if v == idx:
                del STICKY[k]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[router] " + (fmt % args) + "\n")

    def _retry_after(self):
        body = b'{"error": {"message": "all replicas are busy or unavailable", "type": "server_error"}}'
        self.send_response_only(503, "Service Unavailable")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Retry-After", "1")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _proxy(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n < 0 or n > (64 << 20):
            self.send_error(413)
            return
        body = self.rfile.read(n) if n else b""
        sid = session_of(self.headers, body)
        start = pick(sid)
        if start < 0:
            self._retry_after()
            return
        last = None
        tried = set()
        for attempt in range(len(BACKENDS)):
            with LOCK:
                if attempt == 0:
                    idx = start
                elif sid and sid in STICKY:
                    idx = STICKY[sid]
                else:
                    idx = -1
                if idx < 0 or idx in tried:
                    cand = healthy_candidates(tried)
                    idx = min(cand, key=lambda i: (BACKENDS[i].score() + BACKENDS[i].inflight, i)) if cand else -1
                if idx < 0:
                    break
                b = BACKENDS[idx]
                b.inflight += 1
                tried.add(idx)
            conn = None
            try:
                conn = http.client.HTTPConnection(b.host, b.port, timeout=600)
                hdrs = {k2: v for k2, v in self.headers.items()
                        if k2.lower() not in ("host", "connection", "content-length", "expect", "transfer-encoding")}
                hdrs["Content-Length"] = str(len(body))
                hdrs["Connection"] = "close"
                conn.request(self.command, self.path, body=body, headers=hdrs)
                resp = conn.getresponse()
                if resp.status in (503, 429):
                    resp.read()
                    last = f"backend {b.host}:{b.port} returned {resp.status}"
                    with LOCK:
                        b.inflight = max(0, b.inflight - 1)
                    conn.close()
                    conn = None
                    if sid:
                        with LOCK:
                            if STICKY.get(sid) == idx:
                                del STICKY[sid]
                    continue
                with LOCK:
                    if sid and STICKY.get(sid) != idx and attempt > 0:
                        STICKY[sid] = idx
                stream = (b'"stream":true' in body.replace(b" ", b"").lower() or
                          "text/event-stream" in (resp.getheader("Content-Type") or ""))
                if stream:
                    self.send_response_only(resp.status, resp.reason)
                    for k2, v in resp.getheaders():
                        if k2.lower() not in ("connection", "content-length", "transfer-encoding"):
                            self.send_header(k2, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_response_only(resp.status, resp.reason)
                    for k2, v in resp.getheaders():
                        if k2.lower() not in ("connection", "content-length", "transfer-encoding"):
                            self.send_header(k2, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                self.close_connection = True
                with LOCK:
                    b.inflight -= 1
                return
            except (OSError, http.client.HTTPException) as e:
                last = e
                with LOCK:
                    b.inflight = max(0, b.inflight - 1)
                mark_down(idx)
            finally:
                if conn is not None:
                    conn.close()
        if last is not None:
            sys.stderr.write(f"[router] all backends failed: {last}\n")
        self._retry_after()

    do_GET = _proxy
    do_POST = _proxy
    do_PUT = _proxy
    do_DELETE = _proxy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("backends", nargs="+", type=parse_backend)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-inflight", type=int, default=0,
                    help="per-backend concurrent request limit (0 = disabled)")
    a = ap.parse_args()
    global BACKENDS, MAX_INFLIGHT
    BACKENDS = [Backend(h, p) for h, p in a.backends]
    MAX_INFLIGHT = max(0, a.max_inflight)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"[router] {a.host}:{a.port} -> {', '.join(f'{b.host}:{b.port}' for b in BACKENDS)}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
