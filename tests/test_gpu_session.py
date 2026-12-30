import json
import os
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

from marvinos_video import gpu_session, pipeline
from marvinos_video.gpu_session import GpuBusyError, GpuLease, GpuLockError


class FakeFileApi(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str) -> None:
        super().__init__(path, _Handler)
        self.session: dict | None = None
        self.actions: list[str] = []
        self.missing = False
        self.counter = 0

    def hold(self, owner: str) -> str:
        self.counter += 1
        self.session = {"owner": owner, "lease_id": f"lease-{self.counter}"}
        return self.session["lease_id"]


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _status(self, with_lease: bool = False) -> dict:
        session = self.server.session
        out = {"ok": True, "active": bool(session), "owner": session["owner"] if session else ""}
        if with_lease and session:
            out["lease_id"] = session["lease_id"]
        return out

    def _allowed(self) -> bool:
        if self.headers.get("x-marvinos-token") != "test-token":
            self._send(401, {"detail": "token required"})
            return False
        if self.server.missing:
            self._send(404, {"detail": "Not Found"})
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        if self._allowed():
            self._send(200, self._status())

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self._allowed():
            return
        api = self.server
        action = body["action"]
        api.actions.append(action)
        current = api.session
        if action == "acquire":
            if current and current["owner"] != body["owner"]:
                return self._send(409, {"detail": "held"})
            if not current:
                api.hold(body["owner"])
            return self._send(200, self._status(True))
        matches = bool(current) and current["lease_id"] == body.get("lease_id")
        if action == "refresh":
            return self._send(200, self._status(True)) if matches else self._send(409, {"detail": "inactive"})
        if current and not matches:
            return self._send(409, {"detail": "mismatch"})
        api.session = None
        return self._send(200, self._status())


class FakeEngine:
    def __init__(self, api: FakeFileApi, fail: bool = False) -> None:
        self.api = api
        self.fail = fail
        self.check_lease = lambda: None
        self.seen: list[tuple[str, str]] = []

    def _owner(self) -> str:
        return self.api.session["owner"] if self.api.session else ""

    def generate(self, **_kwargs) -> dict:
        self.seen.append(("generate", self._owner()))
        if self.fail:
            raise RuntimeError("boom")
        return {"seconds": 1}

    def free_gpu(self) -> None:
        self.seen.append(("free", self._owner()))


def _wait(predicate, timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.01)


class GpuSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        token = self.dir / "token"
        token.write_text("test-token\n")
        env = {
            "MARVINOS_FILE_API_SOCKET": str(self.dir / "api.sock"),
            "MARVINOS_LOCAL_API_TOKEN_FILE": str(token),
            "MARVINOS_LOCAL_API_TOKEN": "",
            "MARVINOS_GPU_LEASE": "",
            "MARVINOS_DEEP_THINKING_ACTIVE": str(self.dir / "deep"),
            "MARVINOS_GPU_PARK_PATH": str(self.dir / "park.json"),
        }
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.api = FakeFileApi(env["MARVINOS_FILE_API_SOCKET"])
        threading.Thread(target=self.api.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.api.server_close)
        self.addCleanup(self.api.shutdown)

    def _run(self, engine: FakeEngine) -> dict:
        with mock.patch.object(pipeline, "model_weights_ready", return_value=(True, "")):
            return pipeline.run_generation(
                engine, model_id="m", prompt="a mug", width=832, height=480,
                frames=81, fps=16, seed=0, output_dir=self.dir,
            )

    def test_generation_holds_and_releases(self) -> None:
        engine = FakeEngine(self.api)
        self._run(engine)
        self.assertEqual(engine.seen, [("generate", "marvinos-video"), ("free", "marvinos-video")])
        self.assertIsNone(self.api.session)

    def test_failure_releases(self) -> None:
        with self.assertRaises(RuntimeError):
            self._run(FakeEngine(self.api, fail=True))
        self.assertIsNone(self.api.session)

    def test_sigterm_releases(self) -> None:
        code = (
            "import os, signal, time\n"
            "from marvinos_video.gpu_session import GpuLease\n"
            "with GpuLease():\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n"
            "    time.sleep(5)\n"
        )
        src = str(Path(gpu_session.__file__).resolve().parent.parent)
        done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": src}, timeout=10)
        self.assertEqual(done.returncode, 128 + signal.SIGTERM)
        self.assertEqual(self.api.actions, ["acquire", "release"])
        self.assertIsNone(self.api.session)

    def test_busy_refuses(self) -> None:
        for owner in ("chat", "marvinos-coder", "marvinos-video"):
            lease = self.api.hold(owner)
            engine = FakeEngine(self.api)
            with self.assertRaises(GpuBusyError):
                self._run(engine)
            self.assertEqual(engine.seen, [])
            self.assertEqual(self.api.session["lease_id"], lease)
            self.assertIn("GPU is in use", gpu_session.busy_reason())

    def test_parked_deep_thinking_refuses(self) -> None:
        (self.dir / "park.json").write_text(json.dumps({"expires_at": time.time() + 60}))
        with self.assertRaises(GpuBusyError):
            with GpuLease():
                pass

    def test_refreshes_and_recovers(self) -> None:
        with GpuLease(refresh_sec=0.02) as lease:
            _wait(lambda: "refresh" in self.api.actions)
            first = lease.lease_id
            self.api.session = None
            _wait(lambda: lease.lease_id not in ("", first))
            lease.check()
        self.assertIsNone(self.api.session)

    def test_lost_lease_stops(self) -> None:
        with GpuLease(refresh_sec=0.02) as lease:
            other = self.api.hold("chat")
            _wait(lambda: lease.lost)
            with self.assertRaises(GpuBusyError):
                lease.check()
        self.assertEqual(self.api.session["lease_id"], other)

    def test_inherited_lease_is_kept(self) -> None:
        lease = self.api.hold("generator")
        os.environ["MARVINOS_GPU_LEASE"] = lease
        engine = FakeEngine(self.api)
        self._run(engine)
        self.assertEqual(engine.seen[0], ("generate", "generator"))
        self.assertEqual(self.api.session["lease_id"], lease)
        os.environ["MARVINOS_GPU_LEASE"] = "stale"
        with self.assertRaises(GpuLockError):
            self._run(engine)

    def test_unreachable_file_api_refuses(self) -> None:
        os.environ["MARVINOS_FILE_API_SOCKET"] = str(self.dir / "gone.sock")
        with self.assertRaises(GpuLockError):
            with GpuLease():
                pass
        self.assertEqual(gpu_session.busy_reason(), "")

    def test_no_file_api_runs_unlocked(self) -> None:
        os.environ["MARVINOS_FILE_API_SOCKET"] = str(self.dir / "gone.sock")
        os.environ["MARVINOS_LOCAL_API_TOKEN_FILE"] = str(self.dir / "gone.token")
        with GpuLease() as lease:
            self.assertEqual(lease.lease_id, "")

    def test_old_file_api_runs_unlocked(self) -> None:
        self.api.missing = True
        with GpuLease() as lease:
            self.assertEqual(lease.lease_id, "")


if __name__ == "__main__":
    unittest.main()
