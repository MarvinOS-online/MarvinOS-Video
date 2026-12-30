"""Start the torch worker from the GTK process."""

from __future__ import annotations

import json
import os
import subprocess

from marvinos_video.paths import ROOT, SRC_DIR, VENV_PYTHON


class WorkerError(RuntimeError):
    """Raised when the generation worker fails."""


class WorkerClient:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def generate(self, request: dict) -> dict:
        proc = self._ensure()
        assert proc.stdin is not None
        assert proc.stdout is not None
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                raise WorkerError(self._dead_error(proc))
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("event") == "ready":
                continue
            if payload.get("ok"):
                return payload.get("result") or {}
            raise WorkerError(str(payload.get("error") or "Generation failed."))

    def close(self, busy: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if busy:
            # SIGTERM lets the worker release the GPU lease before it exits.
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        try:
            if proc.stdin:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _ensure(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not VENV_PYTHON.exists():
            raise WorkerError(f"Missing video environment: {VENV_PYTHON}")
        env = os.environ.copy()
        pythonpath = str(SRC_DIR)
        if env.get("PYTHONPATH"):
            pythonpath = pythonpath + os.pathsep + env["PYTHONPATH"]
        env["PYTHONPATH"] = pythonpath
        self._proc = subprocess.Popen(
            [str(VENV_PYTHON), "-m", "marvinos_video", "worker"],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            env=env,
        )
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise WorkerError(self._dead_error(self._proc))
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise WorkerError(f"Worker did not start cleanly: {line}") from exc
        if not payload.get("ok"):
            raise WorkerError(str(payload.get("error") or "Worker failed to start."))
        return self._proc

    def _dead_error(self, proc: subprocess.Popen[str]) -> str:
        try:
            code = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = proc.poll()
        return f"Generation worker stopped: exit {code}"
