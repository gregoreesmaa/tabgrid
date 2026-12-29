#!/usr/bin/env python3
"""Pure Python 3 stdlib cloud runner for TabGrid (< 50 KB, zero Node.js dependency).

Optional `cryptography` is required only when `aes256gcm` asset encryption is enabled.
"""
from __future__ import annotations

import argparse, atexit, base64, hashlib, http.client, io, json, os, random, re
import shutil, signal, subprocess, sys, tarfile, tempfile, threading, time
import urllib.error, urllib.parse, urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except ImportError:
    AESGCM = None  # type: ignore[assignment]

RUNNER_TAG = "[tabgrid-cloud-runner]"
DEFAULT_CREDS_PATH = "/tmp/.tg_job_creds.json"
DEFAULT_RANGE_WORKERS = 6
DEFAULT_RANGE_CHUNK_BYTES = 16 * 1024 * 1024
MAX_RANGE_BYTES = 64 * 1024 * 1024
DEFAULT_UPLOAD_PART_BYTES = 16 * 1024 * 1024
MAX_UPLOAD_PART_BYTES = 32 * 1024 * 1024
MIN_SHM_FREE_FLOOR = 64 * 1024 * 1024
SHM_SAFETY_MULTIPLIER = 1.25
IN_RAM_TAR_THRESHOLD = 64 * 1024 * 1024
MAX_HTTP_RETRIES = 4
HTTP_TIMEOUT_S = 120.0
HTTP_CONTROL_TIMEOUT_S = 60.0
TAIL_MAX_CHARS = 8192
METRIC_PROGRESS_INTERVAL_S = 1.0
ENVELOPE_MAGIC = b"TGE1"
ENVELOPE_NONCE_LEN = 12
ENVELOPE_MIN_LEN = len(ENVELOPE_MAGIC) + ENVELOPE_NONCE_LEN + 16
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
ALLOWED_RAM_FSTYPES = frozenset({"tmpfs", "ramfs"})

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
BYTE_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
MOUNT_ESCAPE_RE = re.compile(r"\\(040|011|012|134)")
MOUNT_ESCAPES = {"040": " ", "011": "\t", "012": "\n", "134": "\\"}

_EMIT_LOCK = threading.Lock()


class RunnerError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class SecretRedactor:
    def __init__(self, secrets: list[str] | None = None) -> None:
        seen: list[str] = []
        for s in secrets or []:
            if s and isinstance(s, str):
                seen.append(s)
                enc = urllib.parse.quote(s, safe="")
                if enc != s:
                    seen.append(enc)
        self._secrets = sorted(set(seen), key=len, reverse=True)

    def scrub_text(self, value: str) -> str:
        for s in self._secrets:
            if s in value:
                value = value.replace(s, "[REDACTED]")
        return value

    def scrub_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.scrub_text(obj)
        if isinstance(obj, dict):
            return {self.scrub_obj(k): self.scrub_obj(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.scrub_obj(v) for v in obj]
        return obj


class TailBuffer:
    def __init__(self, max_chars: int = TAIL_MAX_CHARS) -> None:
        self._max_chars = max_chars
        self._chunks: deque[str] = deque()
        self._length = 0
        self._lock = threading.Lock()

    def append(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._chunks.append(text)
            self._length += len(text)
            while self._length > self._max_chars and self._chunks:
                excess = self._length - self._max_chars
                head = self._chunks[0]
                if len(head) <= excess:
                    self._chunks.popleft()
                    self._length -= len(head)
                else:
                    self._chunks[0] = head[excess:]
                    self._length -= excess

    def value(self) -> str:
        with self._lock:
            return "".join(self._chunks)


def emit(kind: str, payload: dict[str, Any], redactor: SecretRedactor | None = None) -> None:
    safe = redactor.scrub_obj(payload) if redactor else payload
    line = f"{RUNNER_TAG} {kind} {json.dumps(safe, separators=(',', ':'), ensure_ascii=False)}\n"
    with _EMIT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def emit_exit(rc: int) -> None:
    with _EMIT_LOCK:
        sys.stdout.write(f"{RUNNER_TAG} EXIT_RC={int(rc)}\n")
        sys.stdout.flush()


def validate_safe_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise RunnerError(f"Invalid {label}: {value!r}")
    return value


def sanitize_env_id(asset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", asset_id).upper()


def unescape_mount_path(raw: str) -> str:
    return MOUNT_ESCAPE_RE.sub(lambda m: MOUNT_ESCAPES[m.group(1)], raw)


def parse_proc_mounts(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.append((unescape_mount_path(parts[1]), parts[2]))
    return out


def find_mount_fstype(target_path: str, mounts: list[tuple[str, str]]) -> str | None:
    norm_target = os.path.normpath(target_path).replace("\\", "/")
    best_len, best_fs = -1, None
    for mountpoint, fstype in mounts:
        mp = os.path.normpath(mountpoint).replace("\\", "/")
        if not mp.startswith("/"):
            continue
        mp_clean = mp.rstrip("/") or "/"
        matched = norm_target.startswith("/") if mp_clean == "/" else (
            norm_target == mp_clean or norm_target.startswith(mp_clean + "/")
        )
        if matched and len(mp) > best_len:
            best_len, best_fs = len(mp), fstype
    return best_fs


def _is_within_dir(target: Path, parent: Path, *, allow_equal: bool = False) -> bool:
    t = os.path.normcase(os.path.realpath(str(target)))
    p = os.path.normcase(os.path.realpath(str(parent)))
    if allow_equal and t == p:
        return True
    try:
        return os.path.commonpath([t, p]) == p and t != p
    except ValueError:
        return False


def validate_ephemeral_ram_dir(
    job_id: str,
    required_bytes: int,
    shm_root: str = "/dev/shm",
    *,
    _allow_non_tmpfs_for_tests: bool = False,
    _disk_usage_fn: Callable[[str], Any] | None = None,
    _proc_mounts_path: str = "/proc/mounts",
) -> Path:
    safe_job_id = validate_safe_id(job_id, "job_id")
    min_free = max(MIN_SHM_FREE_FLOOR, int(max(0, int(required_bytes)) * SHM_SAFETY_MULTIPLIER))
    disk_usage = _disk_usage_fn or shutil.disk_usage
    shm_path = Path(shm_root)

    if not _allow_non_tmpfs_for_tests:
        if not sys.platform.startswith("linux"):
            raise RuntimeError("ephemeralRamOnly requires Linux tmpfs/ramfs /dev/shm")
        canonical = Path("/dev/shm")
        if not canonical.exists():
            raise RuntimeError("/dev/shm does not exist; refusing disk fallback")
        shm_real = Path(os.path.realpath(str(shm_path)))
        if not _is_within_dir(shm_real, canonical, allow_equal=True):
            raise RuntimeError(f"shm_root {shm_root!r} resolves outside /dev/shm")
        try:
            mounts_text = Path(_proc_mounts_path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise RuntimeError(f"Failed to read {_proc_mounts_path}: {exc}") from exc
        target_real = os.path.realpath(str(shm_real / f"tabgrid_{safe_job_id}"))
        if not _is_within_dir(Path(target_real), canonical, allow_equal=False):
            raise RuntimeError(f"Ephemeral target {target_real!r} escapes /dev/shm")
        fstype = find_mount_fstype(target_real, parse_proc_mounts(mounts_text))
        if fstype not in ALLOWED_RAM_FSTYPES:
            raise RuntimeError(f"Ephemeral target {target_real!r} is on fstype {fstype!r}, expected tmpfs/ramfs")
        check_path = target_real if os.path.exists(target_real) else str(shm_real)
        free = disk_usage(check_path).free
        if free < min_free:
            raise RuntimeError(f"Insufficient RAM space in {check_path}: free={free}, required>={min_free}")
        return Path(target_real)

    shm_path.mkdir(parents=True, exist_ok=True)
    shm_real = Path(os.path.realpath(str(shm_path)))
    target_real = Path(os.path.realpath(str(shm_real / f"tabgrid_{safe_job_id}")))
    if not _is_within_dir(target_real, shm_real, allow_equal=False):
        raise RuntimeError(f"Ephemeral target {str(target_real)!r} escapes shm_root")
    check_path = str(target_real) if target_real.exists() else str(shm_real)
    free = disk_usage(check_path).free
    if free < min_free:
        raise RuntimeError(f"Insufficient space in {check_path}: free={free}, required>={min_free}")
    return target_real


def _on_rmtree_error(func: Callable[..., Any], path: str, _exc: Any) -> None:
    try:
        os.chmod(path, 0o700)
        func(path)
    except OSError:
        pass


def _safe_set_signal(sig: int, handler: Any) -> Any:
    try:
        return signal.signal(sig, handler)
    except (OSError, ValueError):
        return None


class EphemeralWipeGuard:
    """Wipes /dev/shm/tabgrid_<jobId>/ on exit, finally, SIGINT, and SIGTERM."""

    def __init__(self, target_dir: Path, shm_root: Path, expected_name: str) -> None:
        self.target_dir = target_dir
        self.shm_root = shm_root
        self.expected_name = expected_name
        self._lock = threading.Lock()
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._in_signal = False
        self._prev: dict[int, Any] = {}
        self._registered = False

    def set_active_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        with self._lock:
            self._active_proc = proc

    def terminate_active_proc(self) -> None:
        with self._lock:
            proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        except OSError:
            pass

    def wipe(self) -> None:
        with self._lock:
            target = self.target_dir
            if target.name != self.expected_name:
                return
            if os.path.islink(str(target)):
                if _is_within_dir(target.parent, self.shm_root, allow_equal=True):
                    try:
                        os.unlink(str(target))
                    except OSError:
                        pass
                return
            if not _is_within_dir(target, self.shm_root, allow_equal=False) or not target.exists():
                return
            if sys.version_info >= (3, 12):
                shutil.rmtree(str(target), onexc=_on_rmtree_error)
            else:
                shutil.rmtree(str(target), onerror=_on_rmtree_error)

    def register(self) -> None:
        if self._registered:
            return
        self._registered = True
        atexit.register(self.wipe)

        def _handle(signum: int, _frame: Any) -> None:
            if self._in_signal:
                return
            self._in_signal = True
            self.terminate_active_proc()
            self.wipe()
            raise SystemExit(128 + signum)

        for sig in (signal.SIGTERM, signal.SIGINT):
            prev = _safe_set_signal(sig, _handle)
            if prev is not None:
                self._prev[sig] = prev

    def unregister(self) -> None:
        if not self._registered:
            return
        self._registered = False
        try:
            atexit.unregister(self.wipe)
        except Exception:
            pass
        for sig, prev in list(self._prev.items()):
            _safe_set_signal(sig, prev)
        self._prev.clear()


def load_and_unlink_creds(creds_path: str, *, keep_creds: bool = False) -> dict[str, Any]:
    path = Path(creds_path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    finally:
        if not keep_creds:
            try:
                path.unlink()
            except OSError:
                pass
    if not isinstance(data, dict) or data.get("version") != 1:
        raise RunnerError("Credentials file must be a JSON object with version == 1")
    parsed = urllib.parse.urlparse(str(data.get("coordinator_url") or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RunnerError("Invalid coordinator_url in creds")
    validate_safe_id(str(data.get("job_id") or ""), "job_id")
    return data


def _origin(url: str) -> tuple[str, str]:
    p = urllib.parse.urlparse(url)
    return p.scheme.lower(), p.netloc.lower()


def resolve_asset_url(coordinator_url: str, raw_url: str) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise RunnerError("Asset url is required")
    u = raw_url.strip()
    return u if u.startswith(("http://", "https://")) else f"{coordinator_url.rstrip('/')}/{u.lstrip('/')}"


class HttpClient:
    def __init__(
        self,
        coordinator_url: str,
        asset_token: str | None = None,
        cf_access_client_id: str | None = None,
        cf_access_client_secret: str | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.coordinator_url = coordinator_url.rstrip("/")
        self._coord_origin = _origin(self.coordinator_url)
        self._token = asset_token or ""
        self._cf_id = cf_access_client_id or ""
        self._cf_secret = cf_access_client_secret or ""
        self.redactor = redactor or SecretRedactor()

    def _headers_for(self, url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {"User-Agent": "tabgrid-cloud-runner/1"}
        if _origin(url) == self._coord_origin:
            if self._token:
                h["Authorization"] = f"Bearer {self._token}"
            if self._cf_id:
                h["CF-Access-Client-Id"] = self._cf_id
            if self._cf_secret:
                h["CF-Access-Client-Secret"] = self._cf_secret
        if extra:
            h.update(extra)
        return h

    def request(
        self,
        method: str,
        url: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = HTTP_TIMEOUT_S,
        max_retries: int = MAX_HTTP_RETRIES,
    ) -> tuple[int, dict[str, str], bytes]:
        req_headers = self._headers_for(url, headers)
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                try:
                    err_body = exc.read()
                except Exception:
                    err_body = b""
                finally:
                    exc.close()
                if status in TRANSIENT_HTTP_CODES and attempt < max_retries:
                    last_err = exc
                else:
                    snippet = self.redactor.scrub_text(err_body.decode("utf-8", errors="replace")[:400])
                    raise RunnerError(f"HTTP {status} for {method} {url}: {snippet}", retryable=status in TRANSIENT_HTTP_CODES) from exc
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_err = exc
                if attempt >= max_retries:
                    raise RunnerError(f"Network error for {method} {url}: {self.redactor.scrub_text(str(exc))}", retryable=True) from exc
            time.sleep(min(16.0, 0.5 * (2**attempt)) * (0.85 + 0.3 * random.random()))
        raise RunnerError(f"Exhausted retries for {method} {url}: {self.redactor.scrub_text(str(last_err))}", retryable=True)

    def json_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        status, _, resp = self.request("POST", url, data=body, headers={"Content-Type": "application/json"}, timeout=HTTP_CONTROL_TIMEOUT_S)
        if not (200 <= status < 300):
            raise RunnerError(f"Unexpected HTTP {status} from POST {url}")
        try:
            parsed = json.loads(resp.decode("utf-8"))
        except Exception as exc:
            raise RunnerError(f"Invalid JSON from POST {url}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RunnerError(f"Expected JSON object from POST {url}")
        return parsed


def _parse_byte_range(val: str | None) -> tuple[int, int, int | None] | None:
    if not val:
        return None
    m = BYTE_RANGE_RE.fullmatch(val.strip())
    if not m:
        return None
    s, e = int(m.group(1)), int(m.group(2))
    total = None if m.group(3) == "*" else int(m.group(3))
    return (s, e, total) if 0 <= s <= e else None


def _init_aesgcm(aes_key_b64: str | None) -> Any:
    if AESGCM is None:
        raise RunnerError("aes256gcm requires optional package 'cryptography'")
    if not aes_key_b64 or not isinstance(aes_key_b64, str):
        raise RunnerError("aes256gcm requires aes_key_b64 in creds")
    try:
        key = base64.b64decode(aes_key_b64, validate=True)
    except Exception as exc:
        raise RunnerError("Invalid base64 aes_key_b64") from exc
    if len(key) != 32:
        raise RunnerError(f"aes_key_b64 must decode to 32 bytes, got {len(key)}")
    return AESGCM(key)


def _decrypt_envelope(
    raw: bytes, headers: dict[str, str], aesgcm: Any, job_id: str, expected_sha256: str, req_range: tuple[int, int] | None
) -> tuple[bytes, int, int, int | None]:
    enc = headers.get("x-tabgrid-encryption", "").strip().lower()
    if enc != "aes256gcm":
        raise RunnerError(f"Expected X-TabGrid-Encryption=aes256gcm, got {enc!r}")
    hdr_sha = headers.get("x-tabgrid-sha256", "").strip().lower()
    if expected_sha256 and hdr_sha and hdr_sha != expected_sha256:
        raise RunnerError(f"X-TabGrid-Sha256 mismatch: expected {expected_sha256}, got {hdr_sha}")
    aad_sha = expected_sha256 or hdr_sha
    if not aad_sha or not SHA256_RE.fullmatch(aad_sha):
        raise RunnerError("Missing valid sha256 for AES-256-GCM AAD")
    pt_size_hdr = headers.get("x-tabgrid-plaintext-size")
    pt_size = int(pt_size_hdr) if pt_size_hdr and pt_size_hdr.strip().isdigit() else None
    pr = _parse_byte_range(headers.get("x-tabgrid-plaintext-range"))
    if pr is not None:
        start, end, r_total = pr
        if pt_size is not None and r_total is not None and pt_size != r_total:
            raise RunnerError("Inconsistent X-TabGrid-Plaintext-Size and X-TabGrid-Plaintext-Range")
        total = pt_size if pt_size is not None else r_total
    elif pt_size is not None and req_range is None:
        start, end, total = 0, (pt_size - 1 if pt_size > 0 else 0), pt_size
    else:
        raise RunnerError("Missing or invalid X-TabGrid-Plaintext-Range header")
    if req_range is not None and (start, end) != req_range:
        raise RunnerError(f"Encrypted range mismatch: requested {req_range}, got {(start, end)}")
    if len(raw) < ENVELOPE_MIN_LEN or raw[: len(ENVELOPE_MAGIC)] != ENVELOPE_MAGIC:
        raise RunnerError("Invalid TGE1 encrypted envelope framing")
    nonce_end = len(ENVELOPE_MAGIC) + ENVELOPE_NONCE_LEN
    aad = f"{job_id}:{aad_sha}:{start}-{end}".encode("utf-8")
    try:
        pt = aesgcm.decrypt(raw[len(ENVELOPE_MAGIC) : nonce_end], raw[nonce_end:], aad)
    except Exception as exc:
        raise RunnerError(f"AES-256-GCM decrypt failed for range {start}-{end}") from exc
    exp_len = 0 if (total == 0 and start == 0 and end == 0) else (end - start + 1)
    if len(pt) != exp_len:
        raise RunnerError(f"Decrypted length mismatch: expected {exp_len}, got {len(pt)}")
    return pt, start, end, total


def _is_tar_asset(asset: dict[str, Any], resolved_url: str) -> bool:
    if asset.get("tar") is True:
        return True
    url_path = urllib.parse.urlparse(resolved_url).path.lower()
    return any(s.lower().endswith(".tar") for s in (str(asset.get("id") or ""), str(asset.get("filename") or ""), url_path))


def _fetch_chunk(
    http_client: HttpClient, url: str, start: int, end: int | None, *, aesgcm: Any | None, job_id: str, expected_sha256: str
) -> tuple[int, bytes, int, int, int | None]:
    headers: dict[str, str] = {}
    req_range: tuple[int, int] | None = None
    if end is not None:
        if (end - start + 1) > MAX_RANGE_BYTES:
            raise RunnerError(f"Requested range exceeds 64 MiB: {start}-{end}")
        headers["Range"] = f"bytes={start}-{end}"
        req_range = (start, end)
    if aesgcm is not None:
        headers["X-TabGrid-Envelope"] = "aes256gcm"
    status, resp_headers, body = http_client.request("GET", url, headers=headers)
    if status not in (200, 206):
        raise RunnerError(f"Unexpected HTTP {status} downloading {url}")
    if aesgcm is not None:
        pt, rs, re_, total = _decrypt_envelope(body, resp_headers, aesgcm, job_id, expected_sha256, req_range if status == 206 else None)
        return status, pt, rs, re_, total
    if status == 206:
        pr = _parse_byte_range(resp_headers.get("content-range"))
        if pr is None or len(body) != (pr[1] - pr[0] + 1):
            raise RunnerError("Invalid HTTP 206 Content-Range response")
        return status, body, pr[0], pr[1], pr[2]
    cl = resp_headers.get("content-length")
    total = int(cl) if cl and cl.isdigit() else len(body)
    return status, body, 0, (len(body) - 1 if body else 0), total


def _sha256_file(path: Path) -> tuple[str, int]:
    h, total = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while (chunk := f.read(1024 * 1024)):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _verify_sha_and_size(asset_id: str, got_sha: str, got_size: int, exp_sha: str, exp_size: int | None) -> None:
    if exp_sha and got_sha != exp_sha:
        raise RunnerError(f"SHA-256 mismatch for asset {asset_id!r}: expected {exp_sha}, got {got_sha}")
    if exp_size is not None and got_size != exp_size:
        raise RunnerError(f"Size mismatch for asset {asset_id!r}: expected {exp_size}, got {got_size}")


def _write_out_or_return(dest_file: Path | None, data: bytes) -> tuple[bytes | None, str, int]:
    digest = hashlib.sha256(data).hexdigest()
    if dest_file is None:
        return data, digest, len(data)
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(data)
    return None, digest, len(data)


def _download_asset_data(
    http_client: HttpClient,
    url: str,
    *,
    expected_size: int | None,
    expected_sha256: str,
    range_workers: int,
    chunk_bytes: int,
    aesgcm: Any | None,
    job_id: str,
    dest_file: Path | None,
) -> tuple[bytes | None, str, int]:
    chunk_size = max(1, min(int(chunk_bytes), MAX_RANGE_BYTES))
    workers = max(1, min(int(range_workers), 8))

    if expected_size == 0:
        return _write_out_or_return(dest_file, b"")
    if expected_size is not None and 0 < expected_size <= chunk_size:
        _, data, _, _, _ = _fetch_chunk(http_client, url, 0, (expected_size - 1) if aesgcm else None, aesgcm=aesgcm, job_id=job_id, expected_sha256=expected_sha256)
        return _write_out_or_return(dest_file, data)

    first_end = min(chunk_size, expected_size) - 1 if (expected_size and expected_size > 0) else (chunk_size - 1)
    status0, data0, r_start0, r_end0, disc_total = _fetch_chunk(http_client, url, 0, first_end, aesgcm=aesgcm, job_id=job_id, expected_sha256=expected_sha256)
    total_size = expected_size if (expected_size and expected_size > 0) else disc_total

    if status0 == 200 or (total_size is not None and (r_end0 + 1) >= total_size):
        if aesgcm is not None and (r_start0 != 0 or (total_size is not None and len(data0) != total_size)):
            raise RunnerError(f"Incomplete encrypted response for {url}")
        return _write_out_or_return(dest_file, data0)
    if total_size is None:
        raise RunnerError(f"Unable to determine total size for {url}")

    ranges: list[tuple[int, int]] = []
    pos = r_end0 + 1
    while pos < total_size:
        re_ = min(total_size - 1, pos + chunk_size - 1)
        ranges.append((pos, re_))
        pos = re_ + 1

    def _run_parallel(write_fn: Callable[[int, bytes], None]) -> None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_fetch_chunk, http_client, url, s, e, aesgcm=aesgcm, job_id=job_id, expected_sha256=expected_sha256): (s, e) for s, e in ranges}
            for fut in as_completed(futs):
                _, chunk, rs, re_, _ = fut.result()
                if (rs, re_) != futs[fut]:
                    raise RunnerError(f"Chunk range mismatch: expected {futs[fut]}, got {(rs, re_)}")
                write_fn(rs, chunk)

    if dest_file is not None:
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        wlock = threading.Lock()
        with open(dest_file, "wb") as fh:
            fh.write(data0)
            def _write_file(offset: int, chunk: bytes) -> None:
                with wlock:
                    fh.seek(offset)
                    fh.write(chunk)
            _run_parallel(_write_file)
            fh.flush()
        digest, written = _sha256_file(dest_file)
        return None, digest, written

    buf = bytearray(total_size)
    buf[0 : len(data0)] = data0
    def _write_mem(offset: int, chunk: bytes) -> None:
        buf[offset : offset + len(chunk)] = chunk
    _run_parallel(_write_mem)
    out = bytes(buf)
    del buf
    return out, hashlib.sha256(out).hexdigest(), len(out)


def _validate_tar_member_name(name: str) -> str | None:
    if "\x00" in name or "\\" in name:
        raise RunnerError(f"Forbidden character in tar entry: {name!r}")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise RunnerError(f"Absolute path in tar entry: {name!r}")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        raise RunnerError(f"Path traversal in tar entry: {name!r}")
    return "/".join(parts)


def safe_extract_tar(tf: tarfile.TarFile, dest_root: Path, *, ephemeral: bool = False) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_real = Path(os.path.realpath(str(dest_root)))
    dir_mode = 0o700 if ephemeral else 0o755
    for m in tf.getmembers():
        if m.issym() or m.islnk() or m.isfifo() or m.ischr() or m.isblk() or not (m.isreg() or m.isdir()):
            raise RunnerError(f"Forbidden tar member type: {m.name!r}")
        rel = _validate_tar_member_name(m.name)
        if rel is None:
            continue
        target = dest_real.joinpath(*rel.split("/"))
        if not _is_within_dir(target, dest_real, allow_equal=False):
            raise RunnerError(f"Tar entry escapes dest root: {m.name!r}")
        cur = dest_real
        for part in rel.split("/")[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise RunnerError(f"Refusing to traverse symlink: {str(cur)!r}")
            if not cur.exists():
                cur.mkdir(mode=dir_mode)
        if target.is_symlink():
            raise RunnerError(f"Refusing to overwrite symlink: {str(target)!r}")
        if m.isdir():
            target.mkdir(mode=dir_mode, exist_ok=True)
            continue
        src = tf.extractfile(m)
        if src is None:
            raise RunnerError(f"Unable to extract tar member: {m.name!r}")
        with src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        exec_bit = bool(m.mode & 0o111)
        os.chmod(target, (0o700 if exec_bit else 0o600) if ephemeral else (0o755 if exec_bit else 0o644))


def download_all_assets(creds: dict[str, Any], http_client: HttpClient, assets_dir: Path, ephemeral_dir: Path | None) -> dict[str, Path]:
    assets = creds.get("assets") or []
    if not isinstance(assets, list):
        raise RunnerError("creds.assets must be a list")
    job_id, coord_url = str(creds["job_id"]), str(creds["coordinator_url"])
    global_enc = bool(creds.get("encrypt_assets"))
    workers = int(creds.get("range_workers") or DEFAULT_RANGE_WORKERS)
    chunk_bytes = int(creds.get("range_chunk_bytes") or DEFAULT_RANGE_CHUNK_BYTES)
    aes_key_b64 = creds.get("aes_key_b64")
    aesgcm_cached: Any | None = None
    assets_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}

    for asset in assets:
        if not isinstance(asset, dict):
            raise RunnerError("Each asset entry must be an object")
        aid = validate_safe_id(str(asset.get("id") or ""), "asset.id")
        if aid in resolved:
            raise RunnerError(f"Duplicate asset id: {aid!r}")
        url = resolve_asset_url(coord_url, str(asset.get("url") or ""))
        exp_sha = str(asset.get("sha256") or "").strip().lower()
        if exp_sha and not SHA256_RE.fullmatch(exp_sha):
            raise RunnerError(f"Invalid sha256 for asset {aid!r}")
        raw_sz = asset.get("sizeBytes")
        exp_sz = int(raw_sz) if isinstance(raw_sz, (int, float)) and raw_sz >= 0 else None
        ephemeral = bool(asset.get("ephemeralRamOnly"))
        require_enc = (asset.get("encryption") == "aes256gcm") or global_enc
        aesgcm = None
        if require_enc:
            if aesgcm_cached is None:
                aesgcm_cached = _init_aesgcm(aes_key_b64)
            aesgcm = aesgcm_cached
        if ephemeral and ephemeral_dir is None:
            raise RunnerError("ephemeralRamOnly asset requested without verified RAM dir")
        base = ephemeral_dir if ephemeral else assets_dir
        assert base is not None

        if _is_tar_asset(asset, url):
            dest_dir = base / aid
            if ephemeral or (exp_sz is not None and exp_sz <= IN_RAM_TAR_THRESHOLD):
                data, got_sha, got_sz = _download_asset_data(http_client, url, expected_size=exp_sz, expected_sha256=exp_sha, range_workers=workers, chunk_bytes=chunk_bytes, aesgcm=aesgcm, job_id=job_id, dest_file=None)
                assert data is not None
                try:
                    _verify_sha_and_size(aid, got_sha, got_sz, exp_sha, exp_sz)
                    buf = io.BytesIO(data)
                    data = b""
                    try:
                        with tarfile.open(fileobj=buf, mode="r:") as tf:
                            safe_extract_tar(tf, dest_dir, ephemeral=ephemeral)
                    finally:
                        buf.close()
                finally:
                    del data
            else:
                fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_{aid}_", suffix=".tar", dir=str(assets_dir))
                os.close(fd)
                tmp_tar = Path(tmp_name)
                try:
                    _, got_sha, got_sz = _download_asset_data(http_client, url, expected_size=exp_sz, expected_sha256=exp_sha, range_workers=workers, chunk_bytes=chunk_bytes, aesgcm=aesgcm, job_id=job_id, dest_file=tmp_tar)
                    _verify_sha_and_size(aid, got_sha, got_sz, exp_sha, exp_sz)
                    with tarfile.open(name=str(tmp_tar), mode="r:") as tf:
                        safe_extract_tar(tf, dest_dir, ephemeral=False)
                finally:
                    try:
                        tmp_tar.unlink()
                    except OSError:
                        pass
            resolved[aid] = dest_dir
        else:
            dest_file = base / aid
            part_file = base / f".part_{aid}_{os.getpid()}"
            try:
                _, got_sha, got_sz = _download_asset_data(http_client, url, expected_size=exp_sz, expected_sha256=exp_sha, range_workers=workers, chunk_bytes=chunk_bytes, aesgcm=aesgcm, job_id=job_id, dest_file=part_file)
                _verify_sha_and_size(aid, got_sha, got_sz, exp_sha, exp_sz)
                if ephemeral:
                    os.chmod(part_file, 0o600)
                os.replace(str(part_file), str(dest_file))
            except Exception:
                try:
                    part_file.unlink()
                except OSError:
                    pass
                raise
            resolved[aid] = dest_file
    return resolved


def _put_upload_part(http_client: HttpClient, enc_upload_id: str, part_num: int, data: bytes) -> dict[str, Any]:
    part_sha = hashlib.sha256(data).hexdigest()
    url = f"{http_client.coordinator_url}/api/assets/upload/{enc_upload_id}/{part_num}"
    status, _, body = http_client.request("PUT", url, data=data, headers={"Content-Type": "application/octet-stream", "X-Part-Sha256": part_sha})
    if not (200 <= status < 300):
        raise RunnerError(f"Upload part {part_num} failed with HTTP {status}")
    try:
        resp_sha = str(json.loads(body.decode("utf-8")).get("sha256") or "").strip().lower()
        if resp_sha and resp_sha != part_sha:
            raise RunnerError(f"Part {part_num} sha256 mismatch: expected {part_sha}, got {resp_sha}")
    except RunnerError:
        raise
    except Exception:
        pass
    return {"partNumber": part_num, "sha256": part_sha}


def upload_file_multipart(http_client: HttpClient, file_path: Path, *, artifact_name: str, job_id: str, part_size_bytes: int) -> dict[str, Any]:
    file_sha, total_size = _sha256_file(file_path)
    req_part = max(1, min(int(part_size_bytes), MAX_UPLOAD_PART_BYTES))
    init = http_client.json_post(
        f"{http_client.coordinator_url}/api/assets/upload/init",
        {"partSizeBytes": req_part, "totalSizeBytes": total_size, "expectedSha256": file_sha, "filename": artifact_name, "jobId": job_id},
    )
    upload_id = str(init.get("uploadId") or "").strip()
    if not upload_id:
        raise RunnerError("Upload init response missing uploadId")
    srv_max = init.get("maxPartBytes")
    eff_part = max(1, min(req_part, int(srv_max), MAX_UPLOAD_PART_BYTES)) if isinstance(srv_max, (int, float)) and srv_max > 0 else req_part
    enc_id = urllib.parse.quote(upload_id, safe="")
    parts: list[dict[str, Any]] = []
    if total_size == 0:
        parts.append(_put_upload_part(http_client, enc_id, 1, b""))
    else:
        with open(file_path, "rb") as f:
            num = 1
            while (data := f.read(eff_part)):
                parts.append(_put_upload_part(http_client, enc_id, num, data))
                num += 1
    comp = http_client.json_post(
        f"{http_client.coordinator_url}/api/assets/upload/{enc_id}/complete",
        {"parts": parts, "expectedSha256": file_sha},
    )
    return {
        "name": artifact_name,
        "sha256": str(comp.get("sha256") or file_sha),
        "bytes": int(comp.get("bytes") if comp.get("bytes") is not None else total_size),
        "url": str(comp.get("url") or f"/api/assets/cas/{file_sha}"),
    }


def collect_output_files(out_dir: Path, extra_outputs: list[str], base_cwd: Path) -> list[tuple[str, Path]]:
    seen: set[str] = set()
    results: list[tuple[str, Path]] = []

    def _add(name: str, p: Path) -> None:
        if p.is_symlink() or not p.is_file():
            return
        real = os.path.normcase(os.path.realpath(str(p)))
        if real not in seen:
            seen.add(real)
            results.append((name, p))

    if out_dir.exists():
        for root, dirs, files in os.walk(str(out_dir), followlinks=False):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(root, d)))
            for fname in sorted(files):
                fpath = Path(root) / fname
                _add(fpath.relative_to(out_dir).as_posix(), fpath)
    for raw in extra_outputs:
        if not isinstance(raw, str) or not raw.strip():
            continue
        cand = Path(raw.strip())
        if not cand.is_absolute():
            cand = base_cwd / cand
        if cand.exists():
            try:
                name = cand.relative_to(base_cwd).as_posix()
            except ValueError:
                name = cand.name
            _add(name, cand)
    return results


def _parse_metric_val(raw: str) -> Any:
    s = raw.strip()
    for fn in (int, float):
        try:
            return fn(s)
        except ValueError:
            pass
    return s


def _update_metrics(compiled: re.Pattern[str], line: str, metrics: dict[str, Any]) -> bool:
    m = compiled.search(line)
    if not m:
        return False
    gd = m.groupdict()
    if gd:
        changed = False
        for k, v in gd.items():
            if v is not None:
                metrics[k] = _parse_metric_val(v)
                changed = True
        return changed
    groups = m.groups()
    if len(groups) >= 2 and groups[0] is not None and groups[1] is not None:
        metrics[groups[0].strip()] = _parse_metric_val(groups[1])
        return True
    token = (groups[0] if len(groups) == 1 and groups[0] is not None else m.group(0)).strip()
    if "=" in token:
        k, v = token.split("=", 1)
        metrics[k.strip()] = _parse_metric_val(v)
        return True
    if len(groups) == 1 and groups[0] is not None:
        metrics["metric"] = _parse_metric_val(token)
        return True
    return False


def execute_task(
    task: dict[str, Any],
    *,
    creds: dict[str, Any],
    http_client: HttpClient,
    asset_paths: dict[str, Path],
    assets_dir: Path,
    ephemeral_dir: Path | None,
    work_dir: Path,
    guard: EphemeralWipeGuard | None,
    redactor: SecretRedactor,
) -> bool:
    task_id = str(task.get("task_id") or "")
    task_key = str(task.get("task_key") or task_id)
    executor = str(task.get("executor") or "command")
    payload = task.get("payload") or {}
    t0 = time.monotonic()

    def _fail(err: str, rc: int = 1, retryable: bool = False, out_tail: str = "", err_tail: str = "") -> bool:
        emit("TASK_FAIL", {"taskId": task_id, "error": err, "exitCode": rc, "durationMs": int((time.monotonic() - t0) * 1000), "retryable": retryable, "stdoutTail": out_tail, "stderrTail": err_tail}, redactor)
        return False

    if not task_id:
        return _fail("Task missing task_id")
    if executor != "command" or not isinstance(payload, dict):
        return _fail(f"Unsupported executor or invalid payload: {executor!r}")
    raw_cmd = payload.get("command")
    if not isinstance(raw_cmd, str) or not raw_cmd.strip():
        return _fail("Task payload missing command")
    cmd = raw_cmd.strip()
    if cmd in ("python", "python3"):
        found = shutil.which(cmd)
        if found is None or (sys.platform == "win32" and "windowsapps" in found.lower()):
            cmd = sys.executable
    args = [str(a) for a in (payload.get("args") or [])]

    if payload.get("scriptAsset"):
        sa_id = str(payload["scriptAsset"])
        if sa_id not in asset_paths:
            return _fail(f"Referenced scriptAsset not found: {sa_id!r}")
        sp = str(asset_paths[sa_id])
        sp_real = os.path.realpath(sp)
        if not any(a == sp or ("\x00" not in a and os.path.realpath(a) == sp_real) for a in args):
            args = [sp] + args

    raw_cwd = payload.get("cwd")
    cwd_path = (Path(str(raw_cwd)) if Path(str(raw_cwd)).is_absolute() else work_dir / str(raw_cwd)) if raw_cwd else work_dir
    if not cwd_path.exists() or not cwd_path.is_dir():
        return _fail(f"Task cwd does not exist: {str(cwd_path)!r}")

    metric_re: re.Pattern[str] | None = None
    if payload.get("metricPattern"):
        try:
            metric_re = re.compile(str(payload["metricPattern"]))
        except re.error as exc:
            return _fail(f"Invalid metricPattern: {exc}")

    out_dir = work_dir / "out" / re.sub(r"[^A-Za-z0-9._-]", "_", task_id)
    if out_dir.exists():
        shutil.rmtree(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    if isinstance(payload.get("env"), dict):
        env.update({str(k): str(v) for k, v in payload["env"].items() if v is not None})
    env.update({
        "TABGRID_JOB_ID": str(creds["job_id"]),
        "TABGRID_TASK_ID": task_id,
        "TABGRID_TASK_KEY": task_key,
        "TABGRID_ASSETS_DIR": str(assets_dir),
        "TABGRID_EPHEMERAL_DIR": str(ephemeral_dir) if ephemeral_dir is not None else "",
        "TABGRID_OUT_DIR": str(out_dir),
    })
    for aid, apath in asset_paths.items():
        env[f"TABGRID_ASSET_{sanitize_env_id(aid)}"] = str(apath)

    raw_timeout = payload.get("timeoutMs")
    timeout_ms = int(raw_timeout) if isinstance(raw_timeout, (int, float)) and raw_timeout > 0 else 3600000
    stdout_tail, stderr_tail = TailBuffer(), TailBuffer()
    metrics: dict[str, Any] = {}
    mlock = threading.Lock()
    state = {"last_emit": 0.0, "progress": 0.0}
    prog_prefix, ckpt_prefix = f"{RUNNER_TAG} PROGRESS ", f"{RUNNER_TAG} CHECKPOINT "

    def _drain(stream: Any, tail: TailBuffer) -> None:
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace")
                tail.append(line)
                stripped = line.strip()
                for prefix, kind in ((prog_prefix, "PROGRESS"), (ckpt_prefix, "CHECKPOINT")):
                    if stripped.startswith(prefix):
                        try:
                            obj = json.loads(stripped[len(prefix) :])
                            if isinstance(obj, dict):
                                obj["taskId"] = task_id
                                if isinstance(obj.get("progress"), (int, float)):
                                    with mlock:
                                        state["progress"] = float(obj["progress"])
                                emit(kind, obj, redactor)
                                break
                        except Exception:
                            pass
                else:
                    if metric_re is not None:
                        with mlock:
                            if _update_metrics(metric_re, line, metrics):
                                now = time.monotonic()
                                if (now - state["last_emit"]) >= METRIC_PROGRESS_INTERVAL_S:
                                    state["last_emit"] = now
                                    emit("PROGRESS", {"taskId": task_id, "progress": state["progress"], "message": "", "metrics": dict(metrics)}, redactor)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    try:
        proc = subprocess.Popen([cmd] + args, cwd=str(cwd_path), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False)
    except OSError as exc:
        return _fail(f"Failed to start command {cmd!r}: {exc}", rc=127)
    if guard is not None:
        guard.set_active_proc(proc)
    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_tail), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_tail), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        rc = proc.wait(timeout=timeout_ms / 1000.0)
    except subprocess.TimeoutExpired:
        timed_out, rc = True, 124
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        except OSError:
            pass
    finally:
        if guard is not None:
            guard.set_active_proc(None)
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)

    if timed_out:
        return _fail(f"Task timed out after {timeout_ms}ms", rc=rc, retryable=True, out_tail=stdout_tail.value(), err_tail=stderr_tail.value())
    if rc != 0:
        return _fail(f"Command exited with code {rc}", rc=rc, out_tail=stdout_tail.value(), err_tail=stderr_tail.value())

    extra_out = [str(v) for k in ("verifyOutputs", "uploadOutputs") if isinstance(payload.get(k), list) for v in payload[k] if isinstance(v, str)]
    part_bytes = int(creds.get("upload_part_bytes") or DEFAULT_UPLOAD_PART_BYTES)
    uploaded: list[dict[str, Any]] = []
    try:
        for name, fpath in collect_output_files(out_dir, extra_out, cwd_path):
            uploaded.append(upload_file_multipart(http_client, fpath, artifact_name=name, job_id=str(creds["job_id"]), part_size_bytes=part_bytes))
    except RunnerError as exc:
        return _fail(f"Artifact upload failed: {exc}", retryable=exc.retryable, out_tail=stdout_tail.value(), err_tail=stderr_tail.value())
    except Exception as exc:
        return _fail(f"Artifact upload failed: {exc}", out_tail=stdout_tail.value(), err_tail=stderr_tail.value())

    with mlock:
        final_metrics = dict(metrics)
    emit("TASK_DONE", {"taskId": task_id, "exitCode": 0, "durationMs": int((time.monotonic() - t0) * 1000), "stdoutTail": stdout_tail.value(), "stderrTail": stderr_tail.value(), "uploadedArtifacts": uploaded, "metrics": final_metrics}, redactor)
    return True


def _fail_all_tasks(tasks: list[Any], error: str, *, retryable: bool, redactor: SecretRedactor) -> None:
    for task in tasks:
        if isinstance(task, dict) and task.get("task_id"):
            emit("TASK_FAIL", {"taskId": str(task["task_id"]), "error": error, "exitCode": 1, "durationMs": 0, "retryable": retryable, "stdoutTail": "", "stderrTail": ""}, redactor)


def _compute_ephemeral_required_bytes(assets: list[Any], coord_url: str) -> tuple[bool, int]:
    has_eph, total = False, 0
    for asset in assets:
        if isinstance(asset, dict) and asset.get("ephemeralRamOnly"):
            has_eph = True
            sz = asset.get("sizeBytes")
            if isinstance(sz, (int, float)) and sz > 0:
                raw_url = str(asset.get("url") or "")
                resolved = resolve_asset_url(coord_url, raw_url) if raw_url else ""
                total += int(sz) * (2 if _is_tar_asset(asset, resolved) else 1)
    return has_eph, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TabGrid pure-Python cloud runner")
    parser.add_argument("--creds", default=os.environ.get("TABGRID_CLOUD_CREDS_PATH") or DEFAULT_CREDS_PATH)
    parser.add_argument("--keep-creds", action="store_true")
    parser.add_argument("--allow-non-tmpfs-for-tests", action="store_true")
    args = parser.parse_args(argv)

    redactor = SecretRedactor()
    guard: EphemeralWipeGuard | None = None
    exit_code, tasks = 1, []
    try:
        creds = load_and_unlink_creds(args.creds, keep_creds=args.keep_creds)
        redactor = SecretRedactor([str(creds.get(k) or "") for k in ("asset_token", "cf_access_client_secret", "aes_key_b64")])
        tasks = creds["tasks"] if isinstance(creds.get("tasks"), list) else []
        job_id = str(creds["job_id"])
        work_dir = Path(str(creds.get("work_dir") or "/tmp/tabgrid_work"))
        assets_dir = work_dir / "assets"
        shm_root = str(creds.get("shm_root") or "/dev/shm")
        assets = creds["assets"] if isinstance(creds.get("assets"), list) else []

        has_eph, req_bytes = _compute_ephemeral_required_bytes(assets, str(creds["coordinator_url"]))
        ephemeral_dir: Path | None = None
        if has_eph:
            ephemeral_dir = validate_ephemeral_ram_dir(job_id, req_bytes, shm_root=shm_root, _allow_non_tmpfs_for_tests=args.allow_non_tmpfs_for_tests)
            guard = EphemeralWipeGuard(ephemeral_dir, Path(os.path.realpath(shm_root)), expected_name=f"tabgrid_{validate_safe_id(job_id, 'job_id')}")
            guard.register()
            ephemeral_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        http_client = HttpClient(
            coordinator_url=str(creds["coordinator_url"]),
            asset_token=creds.get("asset_token"),
            cf_access_client_id=creds.get("cf_access_client_id"),
            cf_access_client_secret=creds.get("cf_access_client_secret"),
            redactor=redactor,
        )
        asset_paths = download_all_assets(creds, http_client, assets_dir, ephemeral_dir)
        all_ok = True
        for task in tasks:
            if not isinstance(task, dict):
                all_ok = False
                continue
            if not execute_task(task, creds=creds, http_client=http_client, asset_paths=asset_paths, assets_dir=assets_dir, ephemeral_dir=ephemeral_dir, work_dir=work_dir, guard=guard, redactor=redactor):
                all_ok = False
        exit_code = 0 if all_ok else 1
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else 1
    except RunnerError as exc:
        _fail_all_tasks(tasks, str(exc), retryable=exc.retryable, redactor=redactor)
        sys.stderr.write(f"{RUNNER_TAG} ERROR: {redactor.scrub_text(str(exc))}\n")
        sys.stderr.flush()
    except Exception as exc:
        _fail_all_tasks(tasks, str(exc), retryable=False, redactor=redactor)
        sys.stderr.write(f"{RUNNER_TAG} ERROR: {redactor.scrub_text(str(exc))}\n")
        sys.stderr.flush()
    finally:
        if guard is not None:
            guard.terminate_active_proc()
            guard.wipe()
            guard.unregister()
        emit_exit(exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
