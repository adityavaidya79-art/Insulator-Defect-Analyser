"""Web UI for the transmission-line defect classifier.

Run locally:        python app.py
Temporary share:    python app.py --share     (public *.gradio.live link, valid ~1 week while this runs)
Render / Hugging Face: this file is the entry point (see DEPLOY.md)
"""
import argparse
import csv
from io import BytesIO
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import fastapi
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
import gradio as gr
from PIL import Image, ImageOps
import uvicorn

from camera_stream import (
    MobileFrameHub,
    ensure_local_tls_cert,
    get_local_ip,
    iter_stream_frames,
    render_mobile_html,
    resolve_and_grab,
    scan_wifi_cameras,
)
from config import ROOT
from localize import draw_regions, heatmap_overlay
from predict import FaultDetector
from report import build_report

# Prefer the TorchScript export (much lower RAM on the server); fall back to the training checkpoint.
MODEL_PATH = ROOT / "models" / "best_traced.pt"
detector = FaultDetector(MODEL_PATH if MODEL_PATH.exists() else ROOT / "models" / "best.pt")

DEFECT_NAMES = {"good": "Good", "rust": "Rust / corrosion", "missing-cap": "Missing cap", "bird-nest": "Bird nest"}
BOX_LABELS = {"rust": "rust", "missing-cap": "missing cap", "bird-nest": "bird nest"}
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))
OUT_ROOT = Path(tempfile.gettempdir()) / "fault_reports"   # per-request folders, removed after an hour
LIVE_STREAM_EVERY = 0.25
LIVE_WIFI_INTERVAL = 0.15
LIVE_AUTO_LOG_COOLDOWN = 3.0
MAX_LIVE_LOG = 100
SOURCE_LAPTOP = "Laptop webcam"
SOURCE_WIFI = "Wi-Fi IP camera (Phone app)"
SOURCE_MOBILE = "Phone browser (/mobile)"
SERVER_PORT = int(os.environ.get("PORT", 7860))
MOBILE_HTTPS_PORT = int(os.environ.get("MOBILE_HTTPS_PORT", SERVER_PORT + 1))

MOBILE_HUB = MobileFrameHub()
STREAM_STOPS: dict[str, threading.Event] = {}
STREAM_STOPS_LOCK = threading.Lock()

CSS = """
.verdict {border-radius: 14px; padding: 22px 24px; color: #fff; text-align: center;}
.verdict.faulty {background: #c62828;}
.verdict.ok {background: #2e7d32;}
.verdict .title {font-size: 2.1rem; font-weight: 800; letter-spacing: .04em; line-height: 1.1;}
.verdict .sub {font-size: 1.05rem; margin-top: 8px; opacity: .95;}
.verdict.empty {background: transparent; color: inherit; border: 2px dashed #9e9e9e; opacity: .7;}
.live-stats {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 8px 0;}
.live-stat {border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 10px 12px;}
.live-stat .k {font-size: .78rem; opacity: .75; text-transform: uppercase; letter-spacing: .04em;}
.live-stat .v {font-size: 1.2rem; font-weight: 700; margin-top: 2px;}
.live-stat.alert .v {color: #d32f2f;}
"""

EMPTY_VERDICT = '<div class="verdict empty"><div class="sub">Upload an image to see the result</div></div>'
LIVE_EMPTY_VERDICT = '<div class="verdict empty"><div class="sub">Start the webcam to begin real-time monitoring</div></div>'


def verdict_html(r, latency_ms=None):
    pct = f"{r['fault_probability'] * 100:.1f}%"
    timing = f" · {latency_ms:.0f} ms" if latency_ms is not None else ""
    if r["faulty"]:
        return (f'<div class="verdict faulty"><div class="title">⚠ FAULTY</div>'
                f'<div class="sub">Defect: <b>{DEFECT_NAMES[r["defect_type"]]}</b> · fault probability {pct}{timing}</div></div>')
    return (f'<div class="verdict ok"><div class="title">✔ NOT FAULTY</div>'
            f'<div class="sub">Fault probability {pct}{timing}</div></div>')


def new_output_dir():
    """A fresh folder for this request's files; folders older than an hour are deleted."""
    OUT_ROOT.mkdir(exist_ok=True)
    cutoff = time.time() - 3600
    for d in OUT_ROOT.iterdir():
        try:
            if d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except FileNotFoundError:
            pass
    return Path(tempfile.mkdtemp(dir=OUT_ROOT))


def safe_stem(path):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(path).stem).strip("_")[:60] or "image"


def _probs_dict(r):
    return {DEFECT_NAMES[c]: p for c, p in r["class_probabilities"].items()}


def _render_overlays(img, r, include_heatmap=True, max_side=1280):
    marked_img = draw_regions(img, r["regions"], BOX_LABELS.get(r["defect_type"], ""), max_side=max_side)
    heat_img = heatmap_overlay(img, r["activation_map"], max_side=max_side) if include_heatmap and r["activation_map"] is not None else None
    return marked_img, heat_img


def _save_entry(name, r, marked_img, heat_img, out_dir, stem):
    marked_path = out_dir / f"{stem}_marked.jpg"
    marked_img.save(marked_path, quality=90)
    heat_path = None
    if heat_img is not None:
        heat_path = out_dir / f"{stem}_heatmap.jpg"
        heat_img.save(heat_path, quality=90)
    return {"name": name, "result": r, "image": str(marked_path),
            "heatmap": str(heat_path) if heat_path else None}


def analyse(path, out_dir, prefix=""):
    """Classify one image; save a copy with the defect marked by red boxes and, if faulty, a heatmap.
    Returns a report entry."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    r = detector.predict(img, locate=True)
    marked_img, heat_img = _render_overlays(img, r, include_heatmap=True)
    return _save_entry(Path(path).name, r, marked_img, heat_img, out_dir, f"{prefix}{safe_stem(path)}")


def empty_outputs():
    return (EMPTY_VERDICT, None, None, gr.Image(value=None, visible=False),
            gr.DownloadButton(value=None, interactive=False))


def classify(path):
    if path is None:
        return empty_outputs()
    out = new_output_dir()
    e = analyse(path, out)
    r = e["result"]
    pdf = build_report([e], out / f"defect_report_{safe_stem(path)}.pdf")
    heat = gr.Image(value=e["heatmap"], visible=e["heatmap"] is not None)
    return verdict_html(r), _probs_dict(r), e["image"], heat, gr.DownloadButton(value=pdf, interactive=True)


def _write_csv(rows, out_path, headers=("image", "verdict", "defect", "fault_probability")):
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(headers))
        w.writerows(rows)
    return str(out_path)


def classify_batch(files):
    if not files:
        return [], None, [], None
    out = new_output_dir()
    entries, rows = [], []
    for i, f in enumerate(files, 1):
        path = Path(f if isinstance(f, str) else f.name)
        e = analyse(path, out, prefix=f"{i:03d}_")
        r = e["result"]
        entries.append(e)
        rows.append([e["name"], r["label"], DEFECT_NAMES[r["defect_type"]] if r["faulty"] else "—",
                     round(r["fault_probability"], 3)])
    csv_path = _write_csv(rows, out / "fault_predictions.csv")
    gallery = []
    for e in entries:
        if e["result"]["faulty"]:
            caption = f"{e['name']}: {DEFECT_NAMES[e['result']['defect_type']]}"
            gallery += [(e["image"], caption), (e["heatmap"], f"{caption} (heatmap)")]
    pdf = build_report(entries, out / "defect_report.pdf")
    return rows, csv_path, gallery, pdf


def _empty_live_state():
    return {
        "stream_id": uuid.uuid4().hex,
        "out_dir": None,
        "frames": 0,
        "faults": 0,
        "last_log_ts": 0.0,
        "last_alert": "None",
        "entries": [],
        "rows": [],
        "gallery": [],
        "last_frame": None,
    }


def _new_stream_stop(state):
    sid = state["stream_id"]
    ev = threading.Event()
    with STREAM_STOPS_LOCK:
        prev = STREAM_STOPS.get(sid)
        if prev is not None:
            prev.set()
        STREAM_STOPS[sid] = ev
    return ev


def _stop_stream(state):
    if not state or "stream_id" not in state:
        return
    with STREAM_STOPS_LOCK:
        ev = STREAM_STOPS.get(state["stream_id"])
        if ev is not None:
            ev.set()


def live_stats_html(state):
    frames = state["frames"]
    faults = state["faults"]
    rate = f"{(faults / frames * 100):.1f}%" if frames else "0.0%"
    alert_cls = " alert" if faults else ""
    return (
        '<div class="live-stats">'
        f'<div class="live-stat"><div class="k">Frames analysed</div><div class="v">{frames}</div></div>'
        f'<div class="live-stat{alert_cls}"><div class="k">Faults detected</div><div class="v">{faults}</div></div>'
        f'<div class="live-stat"><div class="k">Fault rate</div><div class="v">{rate}</div></div>'
        f'<div class="live-stat{alert_cls}"><div class="k">Last alert</div><div class="v">{state["last_alert"]}</div></div>'
        '</div>'
    )


def _append_live_log(state, img, r, marked_img, heat_img, ts_label):
    if state["out_dir"] is None:
        state["out_dir"] = str(new_output_dir())
    out_dir = Path(state["out_dir"])
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
    idx = len(state["entries"]) + 1
    if heat_img is None and r["activation_map"] is not None:
        heat_img = heatmap_overlay(img, r["activation_map"])
    stem = f"frame_{idx:04d}"
    name = f"webcam_{ts_label.replace(':', '-')}.jpg"
    entry = _save_entry(name, r, marked_img, heat_img, out_dir, stem)
    defect_label = DEFECT_NAMES[r["defect_type"]] if r["faulty"] else "—"
    state["entries"].append(entry)
    state["rows"].append([ts_label, r["label"], defect_label, round(r["fault_probability"], 3)])
    caption = f"{ts_label} · {r['label']}" + (f" ({defect_label})" if r["faulty"] else "")
    state["gallery"].append((entry["image"], caption))
    if len(state["entries"]) > MAX_LIVE_LOG:
        state["entries"] = state["entries"][-MAX_LIVE_LOG:]
        state["rows"] = state["rows"][-MAX_LIVE_LOG:]
        state["gallery"] = state["gallery"][-MAX_LIVE_LOG:]


def _evaluate_live_pil(img, show_heatmap, auto_log, threshold, state):
    state = state or _empty_live_state()
    t0 = time.perf_counter()
    r = detector.predict(img, locate=True, threshold=threshold, tta=False)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    marked_img, heat_img = _render_overlays(img, r, include_heatmap=show_heatmap, max_side=640)
    now = time.time()
    ts_label = datetime.now().strftime("%H:%M:%S")
    logged = False

    state["frames"] += 1
    state["last_frame"] = img
    if r["faulty"]:
        state["faults"] += 1
        state["last_alert"] = f"{DEFECT_NAMES[r['defect_type']]} ({ts_label})"
        if auto_log and (now - state["last_log_ts"] >= LIVE_AUTO_LOG_COOLDOWN):
            state["last_log_ts"] = now
            _append_live_log(state, img, r, marked_img, heat_img, ts_label)
            logged = True

    MOBILE_HUB.set_result({
        "faulty": r["faulty"],
        "defect_type": DEFECT_NAMES[r["defect_type"]] if r["faulty"] else None,
        "fault_probability": r["fault_probability"],
    })
    heat_out = gr.Image(value=heat_img, visible=bool(show_heatmap and heat_img is not None))
    return (
        verdict_html(r, latency_ms=latency_ms),
        _probs_dict(r),
        marked_img,
        heat_out,
        live_stats_html(state),
        list(reversed(state["rows"])) if logged else gr.skip(),
        list(reversed(state["gallery"])) if logged else gr.skip(),
        state,
    )


def process_live_frame(frame, show_heatmap, auto_log, threshold, state):
    if frame is None:
        return (gr.skip(),) * 8
    img = Image.fromarray(frame).convert("RGB")
    return _evaluate_live_pil(img, show_heatmap, auto_log, threshold, state)


def switch_camera_source(source, state):
    _stop_stream(state)
    return (
        gr.Group(visible=source == SOURCE_LAPTOP),
        gr.Group(visible=source == SOURCE_WIFI),
        gr.Group(visible=source == SOURCE_MOBILE),
    )


def scan_wifi_handler():
    found = scan_wifi_cameras()
    if not found:
        return (
            gr.Dropdown(choices=[], value=None),
            gr.skip(),
            f"No cameras found on local subnet (`{get_local_ip()}`). Make sure IP Webcam / DroidCam is running on the same Wi-Fi, or enter the URL manually.",
        )
    first_url = found[0][1]
    return (
        gr.Dropdown(choices=found, value=first_url),
        first_url,
        f"Found **{len(found)}** candidate camera(s) on Wi-Fi. Selected `{first_url}`.",
    )


def test_wifi_handler(url):
    try:
        resolved, mode, img = resolve_and_grab(url)
        return resolved, f"Connected to `{resolved}` ({mode}, {img.width}x{img.height})."
    except Exception as exc:
        return gr.skip(), f"Connection failed: {exc}"


def stream_wifi_camera(url, show_heatmap, auto_log, threshold, state):
    state = state or _empty_live_state()
    stop_event = _new_stream_stop(state)
    try:
        for img in iter_stream_frames(url, stop_event, min_interval=LIVE_WIFI_INTERVAL):
            if stop_event.is_set():
                break
            outputs = _evaluate_live_pil(img, show_heatmap, auto_log, threshold, state)
            state = outputs[-1]
            yield (*outputs, f"Streaming from `{url.strip()}`")
    except Exception as exc:
        yield (*(gr.skip(),) * 8, f"Wi-Fi camera error: {exc}")


def stop_wifi_handler(state):
    _stop_stream(state)
    return "Wi-Fi stream stopped."


def _mobile_live_url():
    render_url = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
    if render_url:
        return f"{render_url}/mobile", True
    return f"https://{get_local_ip()}:{MOBILE_HTTPS_PORT}/mobile", False


def listen_mobile_camera(show_heatmap, auto_log, threshold, state):
    state = state or _empty_live_state()
    stop_event = _new_stream_stop(state)
    last_seq = 0
    mobile_url, _ = _mobile_live_url()
    yield (*(gr.skip(),) * 8, f"Listening for live phone video from `{mobile_url}`...")
    while not stop_event.is_set():
        last_seq, img = MOBILE_HUB.wait_next(last_seq, stop_event, timeout=0.25)
        if stop_event.is_set():
            break
        if img is None:
            continue
        outputs = _evaluate_live_pil(img, show_heatmap, auto_log, threshold, state)
        state = outputs[-1]
        yield (*outputs, f"Live phone camera active ({datetime.now().strftime('%H:%M:%S')})")


def stop_mobile_handler(state):
    _stop_stream(state)
    return "Stopped listening for phone frames."


def mobile_companion_html():
    https_url, is_hosted = _mobile_live_url()
    if is_hosted:
        extra_note = "3. Allow camera access on your phone and tap <b>▶ Start Live Camera</b>."
    else:
        http_url = f"http://{get_local_ip()}:{SERVER_PORT}/mobile"
        extra_note = (
            f'3. On the one-time local certificate prompt, tap <b>Advanced → Proceed</b>, then tap <b>▶ Start Live Camera</b>.<br/>'
            f'<span style="opacity:.75;">(Photo-capture fallback over plain HTTP: <code>{http_url}</code>)</span>'
        )
    return (
        f'<div style="border:1px solid rgba(128,128,128,.3);border-radius:10px;padding:12px 14px;">'
        f'<div style="font-weight:700;margin-bottom:6px;">Live mobile camera URL (HTTPS):</div>'
        f'<div style="font-family:monospace;font-size:1.05rem;padding:8px 10px;border-radius:8px;'
        f'background:rgba(37,99,235,.14);word-break:break-all;">{https_url}</div>'
        f'<div style="font-size:.85rem;opacity:.88;margin-top:8px;line-height:1.45;">'
        f'1. Click <b>Start listening</b> below.<br/>'
        f'2. Open the <b>https://</b> link above on your phone browser.<br/>'
        f'{extra_note}'
        f'</div></div>'
    )


def capture_live_snapshot(threshold, state):
    if not state or state.get("last_frame") is None:
        gr.Info("Start the webcam stream first to capture a snapshot.")
        return gr.skip(), gr.skip(), gr.skip()
    img = state["last_frame"]
    r = detector.predict(img, locate=True, threshold=threshold)
    marked_img, heat_img = _render_overlays(img, r, include_heatmap=True)
    ts_label = datetime.now().strftime("%H:%M:%S")
    _append_live_log(state, img, r, marked_img, heat_img, ts_label)
    return list(reversed(state["rows"])), list(reversed(state["gallery"])), state


def clear_live_session():
    state = _empty_live_state()
    return (
        LIVE_EMPTY_VERDICT,
        None,
        None,
        gr.Image(value=None, visible=False),
        live_stats_html(state),
        [],
        [],
        None,
        None,
        state,
    )


def export_live_report(state):
    if not state or not state.get("entries"):
        gr.Warning("No captured detections to export yet.")
        return None, None
    out_dir = Path(state["out_dir"]) if state.get("out_dir") else new_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = _write_csv(
        state["rows"],
        out_dir / "live_monitoring_log.csv",
        headers=("time", "verdict", "defect", "fault_probability"),
    )
    pdf_path = build_report(state["entries"], out_dir / "live_monitoring_report.pdf")
    return csv_path, pdf_path


with gr.Blocks(title="Transmission Line Defect Classifier", delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        "# ⚡ Transmission Line Defect Classifier\n"
        "Upload a drone image of a power-line component and the model tells you whether it is "
        "**faulty** or **not faulty**, and which defect it found. Defects are marked with **red boxes** and shown on "
        "a **heatmap**, and you can download a **PDF report** for the image.\n\n"
        "Works best on **cropped images of a single component**: glass insulator, lightning-rod suspension, "
        "polymer-insulator upper shackle, vari-grip or yoke suspension."
    )
    with gr.Tab("Single image"):
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="filepath", label="Component image", sources=["upload", "clipboard", "webcam"],
                               height=380)
                with gr.Row():
                    clear_btn = gr.Button("Clear")
                    run_btn = gr.Button("Check for faults", variant="primary")
            with gr.Column(scale=1):
                verdict = gr.HTML(EMPTY_VERDICT)
                with gr.Row():
                    marked = gr.Image(label="Defects marked (red boxes)", height=380, interactive=False)
                    heatmap = gr.Image(label="Heatmap (red = defect area)", height=380,
                                       interactive=False, visible=False)
                report_btn = gr.DownloadButton("Download report (PDF)", variant="primary", interactive=False)
                probs = gr.Label(label="Class probabilities", num_top_classes=4)
        if EXAMPLES:
            gr.Examples(EXAMPLES, inputs=img, label="Try an example (from the unseen test set)")
        outputs = [verdict, probs, marked, heatmap, report_btn]
        run_btn.click(classify, img, outputs)
        img.upload(classify, img, outputs)
        clear_btn.click(lambda: (None, *empty_outputs()), None, [img, *outputs])

    with gr.Tab("Live monitoring"):
        live_state = gr.State(_empty_live_state)
        gr.Markdown(
            "Inspect live frames from your laptop webcam, a mobile IP camera app on the same Wi-Fi (e.g. IP Webcam / DroidCam), "
            "or a phone browser via `/mobile`. Faulty detections are automatically logged (every 3 seconds) and exportable to CSV/PDF."
        )
        with gr.Row():
            with gr.Column(scale=1):
                cam_source = gr.Radio(
                    [SOURCE_LAPTOP, SOURCE_WIFI, SOURCE_MOBILE],
                    value=SOURCE_LAPTOP,
                    label="Camera source",
                )
                with gr.Group(visible=True) as laptop_panel:
                    cam = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Live laptop webcam",
                        height=340,
                        webcam_options=gr.WebcamOptions(mirror=False),
                    )
                with gr.Group(visible=False) as wifi_panel:
                    wifi_url = gr.Textbox(
                        label="Mobile / Wi-Fi camera URL (MJPEG or snapshot)",
                        placeholder="http://192.168.1.42:8080/video",
                    )
                    with gr.Row():
                        scan_btn = gr.Button("Scan Wi-Fi")
                        discovered_cams = gr.Dropdown(label="Discovered cameras", choices=[], interactive=True)
                    with gr.Row():
                        test_wifi_btn = gr.Button("Test connection")
                        start_wifi_btn = gr.Button("Start Wi-Fi stream", variant="primary")
                        stop_wifi_btn = gr.Button("Stop")
                    wifi_status = gr.Markdown("Enter an IP Webcam (`/video` or `/shot.jpg`) or DroidCam (`/video`) URL on the same Wi-Fi.")
                with gr.Group(visible=False) as mobile_panel:
                    gr.HTML(mobile_companion_html())
                    with gr.Row():
                        start_mobile_btn = gr.Button("Start listening", variant="primary")
                        stop_mobile_btn = gr.Button("Stop")
                    mobile_status = gr.Markdown("Click **Start listening**, then send frames from `/mobile` on your phone.")

                threshold_slider = gr.Slider(
                    0.10, 0.95,
                    value=round(float(detector.threshold), 3),
                    step=0.01,
                    label="Alert threshold (fault probability)",
                )
                with gr.Row():
                    show_heatmap = gr.Checkbox(label="Show live heatmap", value=True)
                    auto_log = gr.Checkbox(label="Auto-log faulty frames", value=True)
                with gr.Row():
                    snap_btn = gr.Button("Capture snapshot", variant="secondary")
                    live_clear_btn = gr.Button("Clear log")
            with gr.Column(scale=1):
                live_verdict = gr.HTML(LIVE_EMPTY_VERDICT)
                with gr.Row():
                    live_marked = gr.Image(label="Live detection (red boxes)", height=340, interactive=False, format="jpeg")
                    live_heatmap = gr.Image(label="Live heatmap", height=340, interactive=False, visible=False, format="jpeg")
                live_probs = gr.Label(label="Live class probabilities", num_top_classes=4)

        live_stats = gr.HTML(live_stats_html(_empty_live_state()))
        live_table = gr.Dataframe(
            headers=["time", "verdict", "defect", "fault probability"],
            label="Captured detections",
            interactive=False,
        )
        live_gallery = gr.Gallery(label="Captured snapshots", columns=4, height="auto")
        export_live_btn = gr.Button("Export session report (CSV + PDF)", variant="primary")
        with gr.Row():
            live_csv = gr.File(label="Session log (CSV)")
            live_pdf = gr.File(label="Session report (PDF)")

        live_outputs = [
            live_verdict, live_probs, live_marked, live_heatmap,
            live_stats, live_table, live_gallery, live_state,
        ]
        cam.stream(
            process_live_frame,
            inputs=[cam, show_heatmap, auto_log, threshold_slider, live_state],
            outputs=live_outputs,
            stream_every=LIVE_STREAM_EVERY,
            show_progress="hidden",
        )
        scan_btn.click(scan_wifi_handler, None, [discovered_cams, wifi_url, wifi_status])
        discovered_cams.change(lambda v: v or gr.skip(), discovered_cams, wifi_url)
        test_wifi_btn.click(test_wifi_handler, wifi_url, [wifi_url, wifi_status])
        wifi_evt = start_wifi_btn.click(
            stream_wifi_camera,
            inputs=[wifi_url, show_heatmap, auto_log, threshold_slider, live_state],
            outputs=[*live_outputs, wifi_status],
            show_progress="hidden",
        )
        mobile_evt = start_mobile_btn.click(
            listen_mobile_camera,
            inputs=[show_heatmap, auto_log, threshold_slider, live_state],
            outputs=[*live_outputs, mobile_status],
            show_progress="hidden",
        )
        stop_wifi_btn.click(stop_wifi_handler, live_state, wifi_status, cancels=[wifi_evt])
        stop_mobile_btn.click(stop_mobile_handler, live_state, mobile_status, cancels=[mobile_evt])
        cam_source.change(
            switch_camera_source,
            inputs=[cam_source, live_state],
            outputs=[laptop_panel, wifi_panel, mobile_panel],
            cancels=[wifi_evt, mobile_evt],
        )
        show_heatmap.change(lambda v: gr.Image(visible=v), show_heatmap, live_heatmap)
        snap_btn.click(capture_live_snapshot, [threshold_slider, live_state], [live_table, live_gallery, live_state])
        live_clear_btn.click(
            clear_live_session,
            None,
            [live_verdict, live_probs, live_marked, live_heatmap, live_stats,
             live_table, live_gallery, live_csv, live_pdf, live_state],
        )
        export_live_btn.click(export_live_report, live_state, [live_csv, live_pdf])

    with gr.Tab("Many images"):
        files = gr.File(file_count="multiple", file_types=["image"], label="Upload several images")
        batch_btn = gr.Button("Check all", variant="primary")
        table = gr.Dataframe(headers=["image", "verdict", "defect", "fault probability"], label="Results",
                             interactive=False)
        gallery = gr.Gallery(label="Faulty images: defects marked with red boxes, each followed by its heatmap",
                             columns=4, height="auto")
        with gr.Row():
            csv_out = gr.File(label="Download results (CSV)")
            pdf_out = gr.File(label="Download report (PDF)")
        batch_btn.click(classify_batch, files, [table, csv_out, gallery, pdf_out])

    gr.Markdown(
        f"<small>Model: EfficientNet-B0 trained on the InsPLAD dataset · test ROC-AUC 0.995 · "
        f"catches 96% of faults · decision threshold {detector.threshold:.3f} · "
        f"red boxes are approximate (from the model's activation map) · "
        f"running on {detector.device.type.upper()}</small>"
    )


def _register_mobile_routes(web):
    @web.get("/mobile", response_class=HTMLResponse)
    def mobile_page():
        return HTMLResponse(render_mobile_html())

    @web.post("/api/mobile-frame")
    async def mobile_frame(file: fastapi.UploadFile = fastapi.File(...)):
        raw = await file.read()
        img = ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
        MOBILE_HUB.push(img)
        if MOBILE_HUB.has_active_listener():
            latest = MOBILE_HUB.get_result()
            return JSONResponse(latest or {"status": "streaming"})
        r = detector.predict(img, locate=False, tta=False)
        return JSONResponse({
            "faulty": r["faulty"],
            "defect_type": DEFECT_NAMES[r["defect_type"]] if r["faulty"] else None,
            "fault_probability": r["fault_probability"],
        })


def create_web_app():
    web = fastapi.FastAPI()
    _register_mobile_routes(web)
    return gr.mount_gradio_app(web, demo, path="/", theme=gr.themes.Soft(), css=CSS)


def create_mobile_https_app():
    web = fastapi.FastAPI()

    @web.get("/")
    def mobile_root():
        return RedirectResponse(url="/mobile")

    _register_mobile_routes(web)
    return web


def _start_mobile_https_server(host, port, lan_ip):
    cert_path, key_path = ensure_local_tls_cert(lan_ip)
    if not cert_path or not key_path:
        return None
    config = uvicorn.Config(
        create_mobile_https_app(),
        host=host,
        port=port,
        ssl_certfile=cert_path,
        ssl_keyfile=key_path,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=SERVER_PORT)
    ap.add_argument("--mobile-https-port", type=int, default=MOBILE_HTTPS_PORT)
    args = ap.parse_args()
    SERVER_PORT = args.port
    MOBILE_HTTPS_PORT = args.mobile_https_port
    if args.share:
        demo.launch(share=True, server_name=args.host, server_port=args.port, theme=gr.themes.Soft(), css=CSS)
    else:
        lan_ip = get_local_ip()
        print(f"Dashboard: http://127.0.0.1:{args.port}/")
        if "PORT" not in os.environ:
            _start_mobile_https_server(args.host, args.mobile_https_port, lan_ip)
            print(f"Live mobile camera (HTTPS): https://{lan_ip}:{args.mobile_https_port}/mobile")
        uvicorn.run(create_web_app(), host=args.host, port=args.port)
