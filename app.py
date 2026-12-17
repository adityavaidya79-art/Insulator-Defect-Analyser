"""Web UI for the transmission-line defect classifier.

Run locally:        python app.py
Temporary share:    python app.py --share     (public *.gradio.live link, valid ~1 week while this runs)
Render / Hugging Face: this file is the entry point (see DEPLOY.md)
"""
import argparse
import csv
import os
import re
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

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
LIVE_STREAM_EVERY = 0.5
LIVE_AUTO_LOG_COOLDOWN = 3.0
MAX_LIVE_LOG = 100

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


def _render_overlays(img, r, include_heatmap=True):
    marked_img = draw_regions(img, r["regions"], BOX_LABELS.get(r["defect_type"], ""))
    heat_img = heatmap_overlay(img, r["activation_map"]) if include_heatmap and r["activation_map"] is not None else None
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


def process_live_frame(frame, show_heatmap, auto_log, threshold, state):
    if frame is None:
        return (gr.skip(),) * 8
    state = state or _empty_live_state()
    img = Image.fromarray(frame).convert("RGB")
    t0 = time.perf_counter()
    r = detector.predict(img, locate=True, threshold=threshold)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    marked_img, heat_img = _render_overlays(img, r, include_heatmap=show_heatmap)
    now = time.time()
    ts_label = datetime.now().strftime("%H:%M:%S")

    state["frames"] += 1
    state["last_frame"] = img
    if r["faulty"]:
        state["faults"] += 1
        state["last_alert"] = f"{DEFECT_NAMES[r['defect_type']]} ({ts_label})"
        if auto_log and (now - state["last_log_ts"] >= LIVE_AUTO_LOG_COOLDOWN):
            state["last_log_ts"] = now
            _append_live_log(state, img, r, marked_img, heat_img, ts_label)

    heat_out = gr.Image(value=heat_img, visible=bool(show_heatmap and heat_img is not None))
    return (
        verdict_html(r, latency_ms=latency_ms),
        _probs_dict(r),
        marked_img,
        heat_out,
        live_stats_html(state),
        list(reversed(state["rows"])),
        list(reversed(state["gallery"])),
        state,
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
            "Stream live frames from your laptop webcam for real-time defect inspection. "
            "Faulty detections are automatically logged (at most once every 3 seconds) and can be exported to CSV or PDF."
        )
        with gr.Row():
            with gr.Column(scale=1):
                cam = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    type="numpy",
                    label="Live webcam feed",
                    height=380,
                    webcam_options=gr.WebcamOptions(mirror=False),
                )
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
                    live_marked = gr.Image(label="Live detection (red boxes)", height=340, interactive=False)
                    live_heatmap = gr.Image(label="Live heatmap", height=340, interactive=False, visible=False)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    args = ap.parse_args()
    # On a host like Render, PORT is set and the app must listen on all interfaces.
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    demo.launch(share=args.share, server_name=host, server_port=args.port, theme=gr.themes.Soft(), css=CSS)
