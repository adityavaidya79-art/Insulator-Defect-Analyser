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

CSS = """
.verdict {border-radius: 14px; padding: 22px 24px; color: #fff; text-align: center;}
.verdict.faulty {background: #c62828;}
.verdict.ok {background: #2e7d32;}
.verdict .title {font-size: 2.1rem; font-weight: 800; letter-spacing: .04em; line-height: 1.1;}
.verdict .sub {font-size: 1.05rem; margin-top: 8px; opacity: .95;}
.verdict.empty {background: transparent; color: inherit; border: 2px dashed #9e9e9e; opacity: .7;}
"""

EMPTY_VERDICT = '<div class="verdict empty"><div class="sub">Upload an image to see the result</div></div>'


def verdict_html(r):
    pct = f"{r['fault_probability'] * 100:.1f}%"
    if r["faulty"]:
        return (f'<div class="verdict faulty"><div class="title">⚠ FAULTY</div>'
                f'<div class="sub">Defect: <b>{DEFECT_NAMES[r["defect_type"]]}</b> · fault probability {pct}</div></div>')
    return (f'<div class="verdict ok"><div class="title">✔ NOT FAULTY</div>'
            f'<div class="sub">Fault probability {pct}</div></div>')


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


def analyse(path, out_dir, prefix=""):
    """Classify one image; save a copy with the defect marked by red boxes and, if faulty, a heatmap.
    Returns a report entry."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    r = detector.predict(img, locate=True)
    stem = f"{prefix}{safe_stem(path)}"
    marked_path = out_dir / f"{stem}_marked.jpg"
    draw_regions(img, r["regions"], BOX_LABELS.get(r["defect_type"], "")).save(marked_path, quality=90)
    heat_path = None
    if r["activation_map"] is not None:
        heat_path = out_dir / f"{stem}_heatmap.jpg"
        heatmap_overlay(img, r["activation_map"]).save(heat_path, quality=90)
    return {"name": Path(path).name, "result": r, "image": str(marked_path),
            "heatmap": str(heat_path) if heat_path else None}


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
    probs = {DEFECT_NAMES[c]: p for c, p in r["class_probabilities"].items()}
    heat = gr.Image(value=e["heatmap"], visible=e["heatmap"] is not None)
    return verdict_html(r), probs, e["image"], heat, gr.DownloadButton(value=pdf, interactive=True)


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
    csv_path = out / "fault_predictions.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "verdict", "defect", "fault_probability"])
        w.writerows(rows)
    gallery = []
    for e in entries:
        if e["result"]["faulty"]:
            caption = f"{e['name']}: {DEFECT_NAMES[e['result']['defect_type']]}"
            gallery += [(e["image"], caption), (e["heatmap"], f"{caption} (heatmap)")]
    pdf = build_report(entries, out / "defect_report.pdf")
    return rows, str(csv_path), gallery, pdf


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
