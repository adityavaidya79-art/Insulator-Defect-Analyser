"""Helpers for connecting mobile cameras over the local Wi-Fi network.

Supports two ways to connect a phone on the same Wi-Fi:
1. IP camera streams (MJPEG video streams like IP Webcam / DroidCam / ESP32-CAM, or JPEG snapshot URLs).
2. Built-in /mobile browser companion page that sends captured or streamed frames to the dashboard.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from io import BytesIO
import ipaddress
from pathlib import Path
import socket
import tempfile
import threading
import time
from urllib.parse import urlparse, urlunparse

import httpx
from PIL import Image

COMMON_CAMERA_PORTS = (
    (8080, "IP Webcam", "/video"),
    (4747, "DroidCam", "/video"),
    (8081, "IP Camera", "/video"),
    (81, "ESP32-CAM", "/stream"),
)
COMMON_CAMERA_PATHS = ("/video", "/shot.jpg", "/mjpegfeed", "/stream", "/capture", "/cam.jpg")
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
MAX_MJPEG_BUFFER = 10 * 1024 * 1024


def get_local_ip():
    """Return the active LAN IPv4 address for this machine."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def _tcp_open(ip, port, timeout):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def scan_wifi_cameras(timeout=0.3):
    """Scan the local /24 Wi-Fi subnet for common mobile IP camera ports.
    Returns a list of (label, url) tuples."""
    local_ip = get_local_ip()
    parts = local_ip.split(".")
    if len(parts) != 4 or local_ip.startswith("127."):
        return []
    prefix = ".".join(parts[:3])
    targets = [
        (f"{prefix}.{host}", port, name, path)
        for host in range(1, 255)
        if f"{prefix}.{host}" != local_ip
        for port, name, path in COMMON_CAMERA_PORTS
    ]
    found = []
    with ThreadPoolExecutor(max_workers=64) as pool:
        futures = {pool.submit(_tcp_open, ip, port, timeout): (ip, port, name, path)
                   for ip, port, name, path in targets}
        for fut in as_completed(futures):
            if fut.result():
                ip, port, name, path = futures[fut]
                found.append((f"{name} ({ip}:{port})", f"http://{ip}:{port}{path}"))
    found.sort(key=lambda item: item[1])
    return found


def _iter_mjpeg_jpegs(byte_chunks):
    """Extract complete JPEG payloads from an MJPEG byte stream."""
    buf = bytearray()
    for chunk in byte_chunks:
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > MAX_MJPEG_BUFFER:
            del buf[:-MAX_MJPEG_BUFFER // 2]
        while True:
            start = buf.find(JPEG_SOI)
            if start < 0:
                buf.clear()
                break
            if start > 0:
                del buf[:start]
            end = buf.find(JPEG_EOI, 2)
            if end < 0:
                break
            jpeg = bytes(buf[:end + 2])
            del buf[:end + 2]
            yield jpeg


def _decode_jpeg(raw_bytes):
    return Image.open(BytesIO(raw_bytes)).convert("RGB")


def _probe_url(client, url):
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").lower()
        if ctype.startswith("image/"):
            return str(resp.url), "snapshot", _decode_jpeg(resp.read())
        if "multipart/x-mixed-replace" in ctype or "application/octet-stream" in ctype:
            for jpeg in _iter_mjpeg_jpegs(resp.iter_bytes(chunk_size=16384)):
                return str(resp.url), "mjpeg", _decode_jpeg(jpeg)
            raise RuntimeError("Stream ended before a JPEG frame was received.")
        if "text/html" in ctype:
            return str(resp.url), "html", None
        # Some camera servers omit or mislabel content-type; sniff first JPEG bytes.
        for jpeg in _iter_mjpeg_jpegs(resp.iter_bytes(chunk_size=16384)):
            return str(resp.url), "mjpeg", _decode_jpeg(jpeg)
        raise RuntimeError(f"Unsupported stream content-type: {ctype or 'unknown'}")


def resolve_and_grab(url, timeout=4.0):
    """Validate an HTTP camera URL, resolve bare host:port URLs if needed, and return (resolved_url, mode, PIL.Image)."""
    clean = (url or "").strip()
    if not clean:
        raise ValueError("Enter a camera URL (for example http://192.168.1.42:8080/video).")
    if "://" not in clean:
        clean = f"http://{clean}"
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'. Use an http:// MJPEG or snapshot URL (e.g. /video or /shot.jpg).")

    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        resolved, mode, img = _probe_url(client, clean)
        if mode != "html":
            return resolved, mode, img

        # Bare base URL (e.g. http://ip:8080): probe common IP camera endpoints automatically.
        base = urlparse(resolved)
        for path in COMMON_CAMERA_PATHS:
            candidate = urlunparse((base.scheme, base.netloc, path, "", "", ""))
            try:
                cand_url, cand_mode, cand_img = _probe_url(client, candidate)
                if cand_mode in ("snapshot", "mjpeg") and cand_img is not None:
                    return cand_url, cand_mode, cand_img
            except (httpx.HTTPError, RuntimeError, OSError):
                continue
        raise RuntimeError("URL returned an HTML page instead of a video/image stream. Append /video or /shot.jpg.")


def iter_stream_frames(url, stop_event, min_interval=0.15, timeout=5.0):
    """Continuously yield PIL.Image frames from an HTTP MJPEG or snapshot camera URL until stop_event is set."""
    resolved, mode, first_img = resolve_and_grab(url, timeout=timeout)
    yield first_img
    last_yield = time.perf_counter()

    if mode == "snapshot":
        failures = 0
        with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
            while not stop_event.is_set():
                wait = min_interval - (time.perf_counter() - last_yield)
                if wait > 0:
                    stop_event.wait(wait)
                if stop_event.is_set():
                    break
                try:
                    resp = client.get(resolved, follow_redirects=True)
                    resp.raise_for_status()
                    img = _decode_jpeg(resp.content)
                    failures = 0
                    last_yield = time.perf_counter()
                    yield img
                except (httpx.HTTPError, OSError) as exc:
                    failures += 1
                    if failures >= 4:
                        raise RuntimeError(f"Lost connection to camera snapshot URL: {exc}") from exc
        return

    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        with client.stream("GET", resolved, follow_redirects=True) as resp:
            resp.raise_for_status()
            for jpeg in _iter_mjpeg_jpegs(resp.iter_bytes(chunk_size=16384)):
                if stop_event.is_set():
                    break
                now = time.perf_counter()
                if now - last_yield < min_interval:
                    continue
                try:
                    img = _decode_jpeg(jpeg)
                except OSError:
                    continue
                last_yield = now
                yield img


class MobileFrameHub:
    """Thread-safe buffer connecting /mobile browser uploads to the Live monitoring tab."""

    def __init__(self):
        self._cond = threading.Condition()
        self._seq = 0
        self._image = None
        self._updated_at = 0.0
        self._listener_seen_at = 0.0
        self._last_result = None

    def push(self, img):
        with self._cond:
            self._seq += 1
            self._image = img
            self._updated_at = time.time()
            self._cond.notify_all()
            return self._seq

    def set_result(self, result):
        with self._cond:
            self._last_result = {
                "faulty": result["faulty"],
                "defect_type": result["defect_type"],
                "fault_probability": result["fault_probability"],
            }

    def get_result(self):
        with self._cond:
            return dict(self._last_result) if self._last_result else None

    def has_active_listener(self, max_age=2.0):
        with self._cond:
            return (time.time() - self._listener_seen_at) <= max_age

    def wait_next(self, last_seq, stop_event, timeout=0.25):
        with self._cond:
            self._listener_seen_at = time.time()
            if self._seq <= last_seq and not stop_event.is_set():
                self._cond.wait(timeout=timeout)
            self._listener_seen_at = time.time()
            if stop_event.is_set() or self._seq <= last_seq or self._image is None:
                return last_seq, None
            return self._seq, self._image


def ensure_local_tls_cert(lan_ip):
    """Generate (or reuse) a self-signed TLS cert/key covering localhost and lan_ip for HTTPS mobile camera streaming."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        return None, None

    tls_dir = Path(tempfile.gettempdir()) / "insulator_defect_tls"
    tls_dir.mkdir(parents=True, exist_ok=True)
    tag = lan_ip.replace(".", "_")
    cert_path = tls_dir / f"cert_{tag}.pem"
    key_path = tls_dir / f"key_{tag}.pem"
    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, lan_ip)])
    san_items = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    try:
        san_items.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))
    except ValueError:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_items), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


def render_mobile_html():
    """Responsive companion web page opened on a phone over the same Wi-Fi."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
  <title>Live Mobile Camera · Insulator Defect Analyser</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; padding: 14px; }
    .card { max-width: 520px; margin: 0 auto; background: #1e293b; border-radius: 16px; padding: 16px; box-shadow: 0 8px 28px rgba(0,0,0,.35); }
    h1 { font-size: 1.2rem; margin: 0 0 6px; }
    p { font-size: .9rem; color: #cbd5e1; margin: 0 0 12px; line-height: 1.45; }
    .row { display: flex; gap: 8px; margin-bottom: 10px; }
    .btn { flex: 1; border: 0; border-radius: 12px; padding: 13px 10px; font-size: .98rem; font-weight: 700; cursor: pointer; }
    .btn-primary { background: #2563eb; color: #fff; }
    .btn-secondary { background: #334155; color: #f8fafc; }
    .btn-danger { background: #dc2626; color: #fff; }
    .hidden { display: none; }
    video, img.preview { width: 100%; border-radius: 12px; background: #020617; margin: 8px 0; max-height: 360px; object-fit: contain; }
    .verdict { border-radius: 12px; padding: 14px; text-align: center; font-weight: 700; margin-top: 8px; }
    .verdict.ok { background: #166534; }
    .verdict.faulty { background: #b91c1c; }
    .verdict.idle { background: #334155; color: #cbd5e1; font-weight: 500; }
    .meta { font-size: .82rem; color: #94a3b8; margin-top: 8px; line-height: 1.4; text-align: center; }
  </style>
</head>
<body>
  <div class="card">
    <h1>⚡ Live Mobile Camera</h1>
    <p>Stream live video from this phone camera directly to the laptop dashboard over Wi-Fi.</p>

    <div id="liveControls" class="hidden">
      <div class="row">
        <button id="toggleLiveBtn" class="btn btn-primary">▶ Start Live Camera</button>
        <button id="flipBtn" class="btn btn-secondary" style="flex:0 0 auto;padding:13px 14px;">🔄 Flip</button>
      </div>
      <video id="video" autoplay playsinline muted class="hidden"></video>
    </div>

    <div id="httpNotice" class="hidden" style="margin-bottom:10px;padding:10px 12px;border-radius:10px;background:#334155;font-size:.86rem;line-height:1.45;">
      Live browser camera requires HTTPS. Open the <b>https://...:7861/mobile</b> link shown in the laptop dashboard (tap <i>Advanced → Proceed</i> once on the certificate prompt).
    </div>

    <label class="btn btn-secondary" style="display:block;text-align:center;box-sizing:border-box;">
      📷 Fallback: Capture Single Photo
      <input id="fileInput" type="file" accept="image/*" capture="environment" class="hidden" />
    </label>

    <img id="preview" class="preview hidden" alt="Last sent frame" />
    <div id="verdict" class="verdict idle">Ready — tap Start Live Camera above</div>
    <div id="meta" class="meta"></div>
  </div>

  <script>
    const liveControls = document.getElementById("liveControls");
    const httpNotice = document.getElementById("httpNotice");
    const toggleLiveBtn = document.getElementById("toggleLiveBtn");
    const flipBtn = document.getElementById("flipBtn");
    const video = document.getElementById("video");
    const fileInput = document.getElementById("fileInput");
    const preview = document.getElementById("preview");
    const verdict = document.getElementById("verdict");
    const meta = document.getElementById("meta");
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");

    let stream = null;
    let streaming = false;
    let facingMode = "environment";
    let sentFrames = 0;
    let streamStartedAt = 0;

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      liveControls.classList.remove("hidden");
    } else {
      httpNotice.classList.remove("hidden");
    }

    function showVerdict(data) {
      sentFrames += 1;
      const elapsed = Math.max(0.1, (performance.now() - streamStartedAt) / 1000);
      const fps = (sentFrames / elapsed).toFixed(1);
      if (data && typeof data.fault_probability === "number") {
        verdict.className = "verdict " + (data.faulty ? "faulty" : "ok");
        const pct = (data.fault_probability * 100).toFixed(1) + "%";
        verdict.textContent = data.faulty
          ? `⚠ FAULTY (${data.defect_type}) · ${pct}`
          : `✔ NOT FAULTY · ${pct}`;
      } else {
        verdict.className = "verdict idle";
        verdict.textContent = "Streaming live to dashboard...";
      }
      meta.textContent = `Frames streamed: ${sentFrames} · ${fps} FPS`;
    }

    async function postBlob(blob) {
      const fd = new FormData();
      fd.append("file", blob, "mobile.jpg");
      const res = await fetch("/api/mobile-frame", { method: "POST", body: fd });
      if (!res.ok) throw new Error("HTTP " + res.status);
      showVerdict(await res.json());
    }

    function captureCanvasBlob() {
      return new Promise((resolve) => {
        const w = video.videoWidth;
        const h = video.videoHeight;
        if (!w || !h) return resolve(null);
        const scale = Math.min(1, 480 / Math.max(w, h));
        canvas.width = Math.max(1, Math.round(w * scale));
        canvas.height = Math.max(1, Math.round(h * scale));
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(resolve, "image/jpeg", 0.72);
      });
    }

    async function streamLoop() {
      while (streaming) {
        const t0 = performance.now();
        try {
          const blob = await captureCanvasBlob();
          if (blob && streaming) await postBlob(blob);
        } catch (err) {
          verdict.className = "verdict idle";
          verdict.textContent = "Stream error: " + err.message;
        }
        const wait = Math.max(15, 100 - (performance.now() - t0));
        await new Promise((r) => setTimeout(r, wait));
      }
    }

    async function startCamera() {
      stopCamera();
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: facingMode }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15, max: 20 } },
          audio: false,
        });
        video.srcObject = stream;
        await video.play();
        video.classList.remove("hidden");
        preview.classList.add("hidden");
        sentFrames = 0;
        streamStartedAt = performance.now();
        streaming = true;
        toggleLiveBtn.textContent = "⏹ Stop Live Camera";
        toggleLiveBtn.className = "btn btn-danger";
        streamLoop();
      } catch (err) {
        verdict.className = "verdict idle";
        verdict.textContent = "Camera access denied or unavailable: " + err.message;
      }
    }

    function stopCamera() {
      streaming = false;
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }
      video.classList.add("hidden");
      toggleLiveBtn.textContent = "▶ Start Live Camera";
      toggleLiveBtn.className = "btn btn-primary";
    }

    toggleLiveBtn.addEventListener("click", () => {
      if (streaming) stopCamera();
      else startCamera();
    });

    flipBtn.addEventListener("click", () => {
      facingMode = facingMode === "environment" ? "user" : "environment";
      if (streaming) startCamera();
    });

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = async () => {
        preview.src = url;
        preview.classList.remove("hidden");
        const scale = Math.min(1, 960 / Math.max(img.naturalWidth, img.naturalHeight));
        canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(async (blob) => { if (blob) await postBlob(blob); }, "image/jpeg", 0.85);
      };
      img.src = url;
      fileInput.value = "";
    });
  </script>
</body>
</html>"""
