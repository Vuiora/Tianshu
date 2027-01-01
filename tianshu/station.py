"""Local, single-destination call station. No aircraft or flight-control I/O."""

from __future__ import annotations

import argparse
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import UUID

from tianshu.paths import RUNS

POINT, NAME, BASE = "A01", "园区东门", "1号机巢"
DATABASE = RUNS.parent / "output" / "station" / "calls.sqlite3"
LEGS = (("outbound", 8000), ("onsite", 6000), ("returning", 8000))
FLYING = {phase for phase, _ in LEGS}
TERMINAL = {"cancel": "cancelled", "decline": "declined", "stop": "stopped"}


def now_ms():
    return time.time_ns() // 1_000_000


class StationError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _task(row, now):
    """Reconstruct simulated progress even across tab closures and restarts."""
    phase, updated, due = row["phase"], row["updated"], None
    if phase == "outbound":
        updated = row["accepted"]
        for leg, duration in LEGS:
            if now < updated + duration:
                phase, due = leg, updated + duration
                break
            updated += duration
        else:
            phase = "done"
    return {
        "id": f"C{row['id']:04d}",
        "phase": phase,
        "updated": updated,
        "created": row["created"],
        "accepted": row["accepted"],
        "next": due,
        "note": row["note"],
    }


class Store:
    """Serialize check-and-create and operator actions across request threads."""

    def __init__(self, db, point=POINT, name=NAME, base=BASE, clock=now_ms):
        if not all(
            s.strip() and s.isprintable() and len(s) <= 64 for s in (point, name, base)
        ):
            raise ValueError("点位编号、名称和机巢名称均需填写，限 64 个可显示字符")
        self.point = dict(id=point.strip(), name=name.strip(), base=base.strip())
        self._station = json.dumps(self.point, ensure_ascii=False)
        self._clock = clock
        self._lock = threading.Lock()
        if str(db) != ":memory:":
            Path(db).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db, check_same_thread=False, timeout=3)
        self._db.row_factory = sqlite3.Row
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, station TEXT NOT NULL, request TEXT NOT NULL,
                phase TEXT NOT NULL, created INTEGER NOT NULL, accepted INTEGER,
                updated INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '',
                UNIQUE (station, request)
            );
            CREATE INDEX IF NOT EXISTS recent_calls ON calls(station, id DESC);
        """)

    def close(self):
        with self._lock:
            self._db.close()

    def _snapshot(self, now):
        rows = self._db.execute(
            "SELECT * FROM calls WHERE station=? ORDER BY id DESC LIMIT 10",
            (self._station,),
        )
        history = [_task(row, now) for row in rows]
        return {
            "point": self.point.copy(),
            "now": now,
            "history": history,
            "current": history[0] if history else None,
        }

    def state(self):
        with self._lock:
            return self._snapshot(self._clock())

    def call(self, request_id):
        try:
            request = UUID(request_id).hex if isinstance(request_id, str) else None
        except ValueError:
            request = None
        if not request:
            raise StationError(400, "呼叫需要有效的请求编号")
        with self._lock, self._db:
            # Other local processes may share this SQLite file.
            self._db.execute("BEGIN IMMEDIATE")
            now = self._clock()
            state = self._snapshot(now)
            if self._db.execute(
                "SELECT 1 FROM calls WHERE station=? AND request=?",
                (self._station, request),
            ).fetchone():
                return state
            current = state["current"]
            if current and current["phase"] in FLYING | {"waiting"}:
                raise StationError(409, "该点位已有任务，请查看当前进度")
            self._db.execute(
                "INSERT INTO calls(station, request, phase, created, updated) "
                "VALUES (?, ?, 'waiting', ?, ?)",
                (self._station, request, now, now),
            )
            return self._snapshot(now)

    def action(self, task_id, action, note=""):
        if not isinstance(task_id, str) or not task_id:
            raise StationError(400, "请提供任务编号")
        if action not in ("accept", *TERMINAL):
            raise StationError(400, "任务编号或操作无效")
        if not isinstance(note, str) or len(note) > 200 or not note.isprintable():
            raise StationError(400, "备注限 200 个可显示字符")
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            now = self._clock()
            row = self._db.execute(
                "SELECT * FROM calls WHERE station=? AND id=?",
                (self._station, task_id[1:]),
            ).fetchone()
            if not row or task_id != f"C{row['id']:04d}":
                raise StationError(404, "找不到该点位的任务")
            phase = _task(row, now)["phase"]
            allowed = FLYING if action == "stop" else {"waiting"}
            if phase not in allowed:
                raise StationError(409, "任务状态已变化，请刷新后再试")
            self._db.execute(
                "UPDATE calls SET phase=?, accepted=?, updated=?, note=? WHERE id=?",
                (
                    TERMINAL.get(action, "outbound"),
                    now if action == "accept" else row["accepted"],
                    now, note.strip(), row["id"],
                ),
            )
            return self._snapshot(now)


def make_server(store, port=0):
    """Return a loopback-only HTTP server with a fixed set of routes."""

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_request(self, *args):
            pass  # The two views poll continuously.

        def _send(self, status, data):
            html = isinstance(data, bytes)
            if not html:
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            mime = "text/html" if html else "application/json"
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; connect-src 'self'; "
                "img-src 'self' data:; font-src data:; "
                "base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _read_body(self):
            if self.headers.get_content_type() != "application/json":
                raise StationError(415, "请发送 JSON 数据")
            lengths = self.headers.get_all("Content-Length", [])
            if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                    or not lengths[0].isdecimal()):
                raise StationError(400, "需要明确的请求体长度")
            size = int(lengths[0])
            if not 0 < size <= 4096:
                raise StationError(413 if size > 4096 else 400, "请求体长度无效")
            body = self.rfile.read(size)
            if len(body) != size:
                raise StationError(400, "请求体不完整")
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise StationError(400, "需要 JSON 对象")
            return data

        def _route(self):
            host = f"127.0.0.1:{self.server.server_port}"
            origins = self.headers.get_all("Origin", [])
            if (self.headers.get_all("Host") != [host]
                    or origins not in ([], ["http://" + host])):
                raise StationError(403, "仅接受本机同源请求")
            if self.command in ("GET", "HEAD"):
                if self.path in ("/", "/desk"):
                    return Path(__file__).with_name("station.html").read_bytes()
                if self.path == "/api/state":
                    return store.state()
            elif self.path in ("/api/call", "/api/action"):
                data = self._read_body()
                if self.path == "/api/call" and data.keys() - {"point"} == {"requestId"}:
                    if "point" in data and data["point"] != store.point:
                        raise StationError(409, "点位配置已更新，请刷新后重新确认")
                    return store.call(data["requestId"])
                if self.path == "/api/action" and data.keys() - {"note"} == {"id", "action"}:
                    return store.action(data["id"], data["action"], data.get("note", ""))
                raise StationError(400, "请求字段无效")
            raise StationError(404, "没有这个入口")

        def do_GET(self):
            try:
                self._send(200, self._route())
            except StationError as exc:
                self._send(exc.status, {"error": str(exc)})
            except (ValueError, RecursionError):
                self._send(400, {"error": "请求格式无效"})
            except TimeoutError:
                self._send(408, {"error": "请求超时"})
            except (sqlite3.Error, FileNotFoundError):
                self._send(503, {"error": "本机服务暂不可用"})

        do_HEAD = do_POST = do_GET

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="定点呼叫演示 · 本机模拟，不连接飞控")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--point", default=POINT)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--db", default=DATABASE, type=Path)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口应为 0 至 65535")
    try:
        store = Store(args.db, args.point, args.name, args.base)
        try:
            with make_server(store, args.port) as server:
                url = f"http://127.0.0.1:{server.server_port}"
                print(f"本机模拟 · {args.point} {args.name} · 不连接飞控")
                print(f"呼叫端 {url}/\n值班端 {url}/desk", flush=True)
                server.serve_forever()
        finally:
            store.close()
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
