"""Exercise the local call station using a fake clock and temporary storage."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from threading import Barrier, Thread
from uuid import uuid4

from tianshu.station import StationError, Store, make_server


class StationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "station.sqlite"
        self.now = 1_750_000_000_000
        self.store = Store(self.db, clock=lambda: self.now)
        self.addCleanup(lambda: self.store.close())

    def test_flight_clock_starts_at_acceptance(self):
        state = self.store.state()
        self.assertEqual(
            state["point"], {"id": "A01", "name": "园区东门", "base": "1号机巢"}
        )
        self.assertIsNone(state["current"])
        self.assertEqual(state["history"], [])
        task = self.store.call(str(uuid4()))["current"]
        self.assertEqual(task["created"], self.now)
        self.now += 60_000
        self.assertEqual(self.store.state()["current"]["phase"], "waiting")
        start = self.now
        self.store.action(task["id"], "accept")
        for elapsed, phase, updated, deadline in [
            (0, "outbound", 0, 8000),
            (7999, "outbound", 0, 8000),
            (8000, "onsite", 8000, 14000),
            (13999, "onsite", 8000, 14000),
            (14000, "returning", 14000, 22000),
            (21999, "returning", 14000, 22000),
            (22000, "done", 22000, None),
        ]:
            with self.subTest(elapsed=elapsed):
                self.now = start + elapsed
                state = self.store.state()
                current = state["current"]
                self.assertEqual(state["now"], self.now)
                self.assertEqual(state["history"], [current])
                self.assertEqual(current["accepted"], start)
                self.assertEqual(current["updated"], start + updated)
                self.assertEqual(current["phase"], phase)
                self.assertEqual(
                    current["next"], start + deadline if deadline else None
                )

    def test_restart_catches_up_and_old_requests_never_create_another_task(self):
        key = str(uuid4())
        task = self.store.call(key)["current"]
        self.store.action(task["id"], "accept")
        self.store.close()
        self.now += 30_000
        self.store = Store(self.db, clock=lambda: self.now)
        self.assertEqual(self.store.call(key)["current"]["phase"], "done")
        newer = self.store.call(str(uuid4()))
        self.assertEqual(len(newer["history"]), 2)
        self.assertEqual(self.store.call(key), newer)
        with self.assertRaises(StationError) as error:
            self.store.action(task["id"], "stop")
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.store.state(), newer)
        for _ in range(10):
            self.store.action(newer["current"]["id"], "cancel")
            newer = self.store.call(str(uuid4()))
        self.assertEqual(len(newer["history"]), 10)
        self.assertEqual(self.store.call(key), newer)

    def test_points_are_isolated_in_the_same_database(self):
        key = str(uuid4())
        first = self.store.call(key)
        with closing(Store(self.db, point="B02", clock=lambda: self.now)) as other:
            self.assertEqual(other.state()["history"], [])
            second = other.call(key)
            self.assertEqual(second["point"]["id"], "B02")
            with self.assertRaises(StationError) as error:
                other.action(first["current"]["id"], "accept")
            self.assertEqual(error.exception.status, 404)
        self.assertEqual(self.store.state(), first)

    def test_actions_cannot_revive_or_overwrite_a_terminal_task(self):
        for action, terminal in [
            ("cancel", "cancelled"),
            ("decline", "declined"),
            ("stop", "stopped"),
        ]:
            with self.subTest(action=action):
                task_id = self.store.call(str(uuid4()))["current"]["id"]
                if action == "stop":
                    self.store.action(task_id, "accept")
                    self.now += 8000
                with self.assertRaises(StationError) as error:
                    self.store.action(task_id, "cancel" if action == "stop" else "stop")
                self.assertEqual(error.exception.status, 409)
                result = self.store.action(task_id, action, "现场已处理")["current"]
                self.assertEqual(
                    (result["phase"], result["note"]), (terminal, "现场已处理")
                )
                self.now += 30_000
                with self.assertRaises(StationError) as error:
                    self.store.action(task_id, "accept")
                self.assertEqual(error.exception.status, 409)
                self.assertEqual(self.store.state()["current"], result)

    def test_simultaneous_calls_share_one_slot(self):
        ready = Barrier(6, timeout=5)

        def call(key):
            ready.wait()
            try:
                return self.store.call(key)["current"]["id"]
            except StationError as exc:
                return exc.status

        with ThreadPoolExecutor(max_workers=6) as pool:
            key = str(uuid4())
            same = list(pool.map(call, [key] * 6))
            self.assertEqual(len(set(same)), 1)
            self.assertEqual(len(self.store.state()["history"]), 1)
            self.store.action(same[0], "cancel")
            different = list(pool.map(call, [str(uuid4()) for _ in range(6)]))
            self.assertEqual(different.count(409), 5)
            self.assertEqual(len(self.store.state()["history"]), 2)

    def test_http_protocol_and_request_validation(self):
        server = make_server(self.store, port=0)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(path, payload=None, status=200, **headers):
            headers.setdefault("Content-Type", "application/json")
            body = payload if isinstance(payload, bytes) else json.dumps(payload)
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                if payload is None:
                    conn.request("GET", path, headers=headers)
                else:
                    conn.request("POST", path, body, headers)
                response = conn.getresponse()
                data = response.read()
                self.assertEqual(response.status, status, data)
                return json.loads(data)

        call = {"requestId": str(uuid4())}
        request("/api/state", status=403, Host="example.org")
        request("/api/call", call, 403, Origin="https://example.org")
        request("/api/call", call, 415, **{"Content-Type": "text/plain"})
        request("/api/call", b"x" * 4097, 413)
        for invalid in [b"{", [], {}, {"requestId": "bad"}, {**call, "extra": 1}]:
            request("/api/call", invalid, 400)
        point = request("/api/state")["point"]
        request("/api/call", {**call, "point": {**point, "base": "2号机巢"}}, 409)
        self.assertIsNone(request("/api/state")["current"])
        state = request(
            "/api/call",
            {**call, "point": point},
            Origin=f"http://127.0.0.1:{server.server_port}",
        )
        self.assertEqual(request("/api/call", call), state)
        request("/api/call", {"requestId": str(uuid4())}, 409)
        action = {"id": state["current"]["id"], "action": "accept"}
        request("/api/action", {**action, "id": str(uuid4())}, 404)
        for invalid in [{"action": "fly"}, {"note": 1}, {"note": "长" * 201}]:
            request("/api/action", {**action, **invalid}, 400)
        self.assertEqual(request("/api/state"), state)
        self.assertEqual(request("/api/action", action)["current"]["phase"], "outbound")
        request("/api/action", action, 409)
