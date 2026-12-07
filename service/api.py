"""SAD-Lite as a running service: a small HTTP API over the pipeline's outputs.

WHERE THIS CAME FROM
--------------------
Adapted from deploy-kit/service/api.py (the kit you were given). The kit was
written against a different layout (a `sadlite/` package with
`sadlite.paths`, `generate_sessions`, `score` and `reasons` columns). Your
repository is flat scripts writing verified stages under data/, so this
version changes four things and keeps the kit's design otherwise:

1. It reads YOUR stages: data/rules/rule_scores.csv, data/features/
   features.csv and data/model/model_scores.csv.
2. It loads them through YOUR provenance.load_stage(), so "ready" means
   "the data loaded AND every file matched its manifest hash", not just
   "a CSV existed".
3. Graceful shutdown is fixed. The kit called server.shutdown() inside the
   signal handler. shutdown() waits for serve_forever() to return, but
   serve_forever() is running on the same thread that is now stuck inside
   the handler, so the process hangs until the platform SIGKILLs it. Here
   the handler starts shutdown() on a separate thread.
4. Each request gets a request ID (taken from X-Request-ID if the caller
   sent one), returned in the response header and written in the log line.

It never reads data/truth/. Ground-truth labels exist only for evaluation;
a detection service that could see them would be cheating, and the image
deletes them after the build.

Endpoints
---------
  GET /                         what this service is
  GET /healthz                  liveness: is the process alive?
  GET /readyz                   readiness: verified data loaded?
  GET /api/users/top?n=10&by=rules|model    top N accounts by either ranking
  GET /api/users/<user_id>      one account: both scores, rule evidence, features

Run locally (from the repository root, after the pipeline has run):
    python service/api.py
    curl localhost:8080/readyz
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# The service lives in service/; the pipeline modules live one level up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------------
# Configuration comes from the environment, never from constants in code.
# Render injects PORT; locally it defaults to 8080.
# --------------------------------------------------------------------------
PORT = int(os.environ.get("PORT", "8080"))
DATA_DIR = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data")))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
MAX_TOP_N = int(os.environ.get("MAX_TOP_N", "100"))

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="ts=%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
)
log = logging.getLogger("sadlite.api")

START_TIME = time.time()

# Shared state. Written once by the loader thread, then only read.
# "ready" is set last, so a reader that sees ready=True sees complete data.
_STATE: dict = {"ready": False, "error": None, "rules": None, "model": None, "features": None}

FEATURES_SHOWN = [
    "session_count", "active_days", "distinct_devices", "distinct_ips",
    "distinct_countries", "max_countries_per_day", "duration_cv", "input_cv",
    "termination_rate", "account_age_at_first_session_days",
    "max_other_users_on_ip", "max_other_users_on_device", "max_other_users_on_payment",
]


# --------------------------------------------------------------------------
# Data loading (runs in a background thread so the process is alive
# immediately but only ready once this finishes)
# --------------------------------------------------------------------------

def load_data() -> None:
    try:
        import pandas as pd
        from provenance import frame_from_bytes, load_stage

        _, rules = load_stage(DATA_DIR, "rules", ["rule_scores.csv", "rules_config.yaml"])
        _, model = load_stage(DATA_DIR, "model", ["model_scores.csv", "model_settings.json"])
        _, feats = load_stage(DATA_DIR, "features", ["features.csv"])

        rules_df = frame_from_bytes(rules["rule_scores.csv"]).set_index("user_id", drop=False)
        model_df = frame_from_bytes(model["model_scores.csv"]).set_index("user_id", drop=False)
        feats_df = frame_from_bytes(feats["features.csv"]).set_index("user_id")

        _STATE["rules"], _STATE["model"], _STATE["features"] = rules_df, model_df, feats_df
        _STATE["ready"] = True
        log.info("event=data_loaded accounts=%d data_dir=%s", len(rules_df), DATA_DIR)
    except Exception as exc:  # noqa: BLE001  (any failure means "not ready", with a reason)
        _STATE["error"] = f"{type(exc).__name__}: {exc}"
        log.error("event=data_load_failed error=%r", _STATE["error"])


# --------------------------------------------------------------------------
# Handlers: each returns (status_code, body_dict)
# --------------------------------------------------------------------------

def _num(value):
    """JSON has no NaN; turn missing numbers into null and round the rest."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else round(value, 4)


def handle_health(_query) -> tuple[int, dict]:
    # Liveness checks only this process, never its data. If liveness checked
    # dependencies, one bad data file would make the platform restart every
    # instance at once, which fixes nothing.
    return 200, {"status": "alive", "uptime_seconds": round(time.time() - START_TIME, 1)}


def handle_ready(_query) -> tuple[int, dict]:
    # Readiness may check dependencies: 503 means "don't route traffic to
    # me yet", without killing the process.
    if _STATE["ready"]:
        return 200, {"status": "ready", "accounts": len(_STATE["rules"])}
    return 503, {"status": "not_ready", "reason": _STATE["error"] or "loading"}


def handle_index(_query) -> tuple[int, dict]:
    return 200, {
        "service": "sad-lite",
        "endpoints": ["/healthz", "/readyz", "/api/users/top?n=10&by=rules",
                      "/api/users/top?n=10&by=model", "/api/users/<user_id>"],
        "note": "synthetic data only (v1.1)",
    }


def handle_top(query) -> tuple[int, dict]:
    if not _STATE["ready"]:
        return 503, {"error": "not ready"}

    by = query.get("by", ["rules"])[0]
    if by not in ("rules", "model"):
        return 400, {"error": "by must be 'rules' or 'model'"}

    raw = query.get("n", ["10"])[0]
    try:
        n = int(raw)
    except ValueError:
        return 400, {"error": f"n must be an integer, got {raw!r}"}
    if n < 1:
        return 400, {"error": "n must be at least 1"}
    n = min(n, MAX_TOP_N)  # bound the work one request can cause

    if by == "rules":
        rows = _STATE["rules"].sort_values("rank").head(n)
        users = [{"rank": int(r.rank), "user_id": r.user_id, "rule_score": _num(r.rule_score),
                  "triggered_rules": r.triggered_rules if isinstance(r.triggered_rules, str) else ""}
                 for r in rows.itertuples(index=False)]
    else:
        rows = _STATE["model"].sort_values("rank").head(n)
        users = [{"rank": int(r.rank), "user_id": r.user_id, "anomaly_score": _num(r.anomaly_score)}
                 for r in rows.itertuples(index=False)]
    return 200, {"ranking": by, "count": len(users), "users": users}


def handle_user(user_id: str) -> tuple[int, dict]:
    if not _STATE["ready"]:
        return 503, {"error": "not ready"}
    rules, model, feats = _STATE["rules"], _STATE["model"], _STATE["features"]
    if user_id not in rules.index:
        return 404, {"error": f"unknown user {user_id}"}

    r = rules.loc[user_id]
    body = {
        "user_id": user_id,
        "rules": {
            "rank": int(r["rank"]),
            "rule_score": _num(r["rule_score"]),
            "review_recommended": bool(r["review_recommended"]),
            "triggered_rules": r["triggered_rules"] if isinstance(r["triggered_rules"], str) else "",
            "evidence": r["evidence_summary"].split(" | ") if isinstance(r["evidence_summary"], str) else [],
            "caveats": r["caveats"].split(" | ") if isinstance(r["caveats"], str) else [],
        },
    }
    if user_id in model.index:
        m = model.loc[user_id]
        body["model"] = {"rank": int(m["rank"]), "anomaly_score": _num(m["anomaly_score"])}
    if user_id in feats.index:
        f = feats.loc[user_id]
        body["features"] = {k: _num(f[k]) for k in FEATURES_SHOWN if k in f}
    return 200, body


STATIC_ROUTES = {"/": handle_index, "/healthz": handle_health, "/readyz": handle_ready,
                 "/api/users/top": handle_top}


# --------------------------------------------------------------------------
# HTTP plumbing
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "sadlite/1.1"

    def _send(self, status: int, payload: dict, request_id: str) -> None:
        body = json.dumps(payload, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-ID", request_id)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (name fixed by the base class)
        started = time.time()
        # Reuse the caller's ID if it sent one, so one ID follows a request
        # across services; otherwise make one.
        request_id = (self.headers.get("X-Request-ID") or uuid.uuid4().hex[:16])[:64]
        parsed = urlparse(self.path)
        path, query = parsed.path.rstrip("/") or "/", parse_qs(parsed.query)

        try:
            if path in STATIC_ROUTES:
                status, payload = STATIC_ROUTES[path](query)
            elif path.startswith("/api/users/"):
                status, payload = handle_user(path.rsplit("/", 1)[-1])
            else:
                status, payload = 404, {"error": f"no route for {path}"}
        except Exception:  # noqa: BLE001
            log.exception("event=unhandled_error request_id=%s path=%s", request_id, path)
            status, payload = 500, {"error": "internal error", "request_id": request_id}

        self._send(status, payload, request_id)
        log.info('event=request request_id=%s method=GET path="%s" status=%d duration_ms=%.1f',
                 request_id, path, status, (time.time() - started) * 1000)

    def log_message(self, *args) -> None:
        """Silence the base class's own logging; we log one line per request above."""


class Server(ThreadingHTTPServer):
    # Non-daemon request threads, so server_close() waits for requests that
    # are already in flight instead of cutting them off at exit.
    daemon_threads = False


def main() -> None:
    server = Server(("0.0.0.0", PORT), Handler)  # 0.0.0.0: reachable from outside the container
    threading.Thread(target=load_data, name="loader", daemon=True).start()

    def on_signal(signum, _frame):
        log.info("event=shutdown_requested signal=%s", signum)
        # shutdown() blocks until serve_forever() returns, so it must run on
        # another thread, not inside this handler on the serving thread.
        threading.Thread(target=server.shutdown, name="shutdown").start()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    log.info("event=listening port=%d", PORT)
    server.serve_forever()
    server.server_close()  # waits for in-flight requests
    log.info("event=stopped")


if __name__ == "__main__":
    main()
