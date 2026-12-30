"""Hold this host's GPU with the shared File API lease Chat and Voice use."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

SOCKET_PATH = "/run/marvinos/file-api.sock"
TOKEN_PATHS = (
    "/opt/MarvinOS_Data/indexer/config/local-api.token",
    "/etc/marvinos/local-api.token",
)
DEEP_ACTIVE_PATH = "/var/lib/marvinos/deep-thinking-active"
PARK_PATH = "/var/lib/marvinos/gpu-park.json"

OWNER = "marvinos-video"
REASON = "generate video"
TTL_SEC = 120
REFRESH_SEC = 20.0
TIMEOUT_SEC = 15.0

_OWNER_NAMES = {
    "chat": "Chat",
    "voice": "Voice",
    "deep-thinking": "deep thinking",
    "generator": "another generator",
    "marvinos-coder": "the coding agent",
    "marvinos-coder-dev": "the coding agent",
    OWNER: "another video job",
}


class GpuLockError(RuntimeError):
    """Raised when the GPU lease cannot be taken or kept."""


class GpuBusyError(GpuLockError):
    """Raised when another app holds the GPU."""


class _ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._path)
        except OSError:
            sock.close()
            raise
        self.sock = sock


def _socket_path() -> str:
    return (os.environ.get("MARVINOS_FILE_API_SOCKET") or "").strip() or SOCKET_PATH


def _token_paths() -> list[str]:
    override = (os.environ.get("MARVINOS_LOCAL_API_TOKEN_FILE") or "").strip()
    if override:
        return [override]
    paths = []
    config_dir = (os.environ.get("INDEXER_CONFIG_DIR") or "").strip()
    if config_dir:
        paths.append(os.path.join(config_dir, "local-api.token"))
    return [*paths, *TOKEN_PATHS]


def _read_token() -> str:
    token = (os.environ.get("MARVINOS_LOCAL_API_TOKEN") or "").strip()
    if token:
        return token
    for path in _token_paths():
        try:
            token = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if token:
            return token
    return ""


def _file_api_present() -> bool:
    if os.environ.get("MARVINOS_LOCAL_API_TOKEN") or os.path.lexists(_socket_path()):
        return True
    return any(os.path.lexists(path) for path in _token_paths())


def _request(method: str, body: dict | None = None, timeout: float = TIMEOUT_SEC) -> dict:
    token = _read_token()
    if not token:
        raise PermissionError("this account cannot read the File API token")
    headers = {"x-marvinos-token": token}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    conn = _UnixConnection(_socket_path(), timeout)
    try:
        conn.request(method, "/gpu/session", body=data, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        status = response.status
    except http.client.HTTPException as exc:
        raise OSError(str(exc) or exc.__class__.__name__) from exc
    finally:
        conn.close()
    try:
        payload = json.loads(raw or b"{}")
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    if status >= 400:
        raise _ApiError(status, str(payload.get("detail") or "request failed"))
    return payload


def _post(action: str, **fields) -> dict:
    return _request("POST", {"action": action, **fields})


def _busy_message(owner: str) -> str:
    name = _OWNER_NAMES.get(owner, owner or "another app")
    return f"The GPU is in use by {name}. Try again when it finishes."


def _deep_thinking_parked() -> bool:
    """Deep thinking can keep a model on the GPU without holding the lease."""
    active = os.environ.get("MARVINOS_DEEP_THINKING_ACTIVE") or DEEP_ACTIVE_PATH
    if os.path.exists(active):
        return True
    park = os.environ.get("MARVINOS_GPU_PARK_PATH") or PARK_PATH
    try:
        state = json.loads(Path(park).read_text(encoding="utf-8"))
        return float(state.get("expires_at") or 0) > time.time()
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _holder(status: dict) -> str:
    if status.get("active"):
        return _busy_message(str(status.get("owner") or ""))
    if _deep_thinking_parked():
        return _busy_message("deep-thinking")
    return ""


def busy_reason() -> str:
    """Describe who holds the GPU, for display. Empty when free or unknown."""
    if not _file_api_present():
        return ""
    try:
        return _holder(_request("GET", timeout=5.0))
    except (_ApiError, OSError):
        return ""


def _log(message: str) -> None:
    sys.stderr.write(f"marvinos-video: {message}\n")
    sys.stderr.flush()


class GpuLease:
    """Context manager that holds the GPU lease for one generation."""

    def __init__(self, refresh_sec: float = REFRESH_SEC) -> None:
        self.lease_id = ""
        self.owned = False
        self.lost = ""
        self._refresh_sec = refresh_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._old_handlers: dict = {}

    def __enter__(self) -> "GpuLease":
        self._install_handlers()
        try:
            self._acquire()
            if self.lease_id:
                self._thread = threading.Thread(target=self._keep, name="marvinos-video-gpu", daemon=True)
                self._thread.start()
        except BaseException:
            self._finish()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        self._finish()

    def check(self) -> None:
        if self.lost:
            raise GpuBusyError(self.lost)

    def _acquire(self) -> None:
        inherited = (os.environ.get("MARVINOS_GPU_LEASE") or "").strip()
        if not inherited and not _file_api_present():
            return
        try:
            if inherited:
                # The caller, such as File API, already holds the lease for this job.
                _post("refresh", lease_id=inherited, ttl_sec=TTL_SEC)
                self.lease_id = inherited
                return
            try:
                status = _request("GET")
            except _ApiError as exc:
                if exc.status == 404:
                    _log("File API has no GPU lease route; continuing without one.")
                    return
                raise
            # File API would share a lease with the same owner, so check first.
            busy = _holder(status)
            if busy:
                raise GpuBusyError(busy)
            self._take()
        except _ApiError as exc:
            if exc.status == 409:
                if inherited:
                    raise GpuLockError("The GPU lease passed to this job is no longer active.") from exc
                raise GpuBusyError(busy_reason() or _busy_message("")) from exc
            raise GpuLockError(f"Could not reserve the GPU: {exc.detail}") from exc
        except OSError as exc:
            raise GpuLockError(f"Could not reserve the GPU through File API: {exc}") from exc

    def _take(self) -> None:
        held = _post("acquire", owner=OWNER, reason=REASON, ttl_sec=TTL_SEC)
        lease_id = str(held.get("lease_id") or "").strip()
        if not lease_id:
            raise GpuLockError("File API returned no GPU lease.")
        self.lease_id = lease_id
        self.owned = True

    def _keep(self) -> None:
        while not self._stop.wait(self._refresh_sec):
            try:
                _post("refresh", lease_id=self.lease_id, ttl_sec=TTL_SEC)
            except _ApiError as exc:
                if exc.status == 409:
                    self._recover()
                    if self.lost:
                        return
                else:
                    _log(f"GPU lease refresh failed: {exc.detail}")
            except OSError as exc:
                _log(f"GPU lease refresh failed: {exc}")

    def _recover(self) -> None:
        self.lease_id = ""
        if not self.owned:
            self.lost = "Video generation stopped because its GPU lease ended."
            return
        try:
            busy = _holder(_request("GET"))
            if not busy:
                self._take()
                return
        except _ApiError as exc:
            if exc.status != 409:
                self.lost = f"Video generation stopped because the GPU lease was lost: {exc.detail}"
                return
            busy = busy_reason() or _busy_message("")
        except (OSError, GpuLockError) as exc:
            self.lost = f"Video generation stopped because the GPU lease was lost: {exc}"
            return
        self.lost = f"Video generation stopped. {busy}"

    def _release(self, join_sec: float) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_sec)
        self._thread = None
        if self.owned and self.lease_id:
            try:
                _post("release", lease_id=self.lease_id)
            except (_ApiError, OSError) as exc:
                _log(f"GPU lease release failed; it will expire on its own: {exc}")
        self.lease_id = ""
        self.owned = False

    def _finish(self) -> None:
        for signum in self._old_handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            self._release(TIMEOUT_SEC * 2 + 1)
        finally:
            for signum, handler in self._old_handlers.items():
                signal.signal(signum, handler)
            self._old_handlers = {}

    def _install_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def stop(signum, _frame) -> None:
            # Exit at once. Unwinding through model loading can be slow or swallowed.
            for other in self._old_handlers:
                signal.signal(other, signal.SIG_IGN)
            try:
                self._release(1.0)
            finally:
                os._exit(128 + signum)

        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous = signal.getsignal(signum)
            if previous == signal.SIG_IGN:
                continue
            self._old_handlers[signum] = previous if previous is not None else signal.SIG_DFL
            signal.signal(signum, stop)
