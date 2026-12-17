"""Predict whether power-line component images are faulty.

Usage:
  python predict.py path/to/image.jpg [more images or folders ...] [--model models/best.pt] [--csv out.csv]

Input images should be crops of a single component (as in the InsPLAD fault-classification set),
e.g. a glass insulator, lightning-rod suspension, polymer-insulator upper shackle, vari-grip or yoke suspension.
"""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import torch

from common import ROOT, WithCAM, build_model, eval_transform, load_rgb
from localize import find_regions

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_torchscript(path):
    with zipfile.ZipFile(path) as z:
        return any("/code/" in n for n in z.namelist())


class FaultDetector:
    """Loads either a training checkpoint (models/best.pt) or the TorchScript export (models/best_traced.pt,
    made by export_traced.py), which runs without timm/torchvision and so needs much less RAM."""

    def __init__(self, model_path=ROOT / "models" / "best.pt", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if is_torchscript(model_path):
            extra = {"meta.json": ""}
            self.model = torch.jit.load(model_path, map_location=self.device, _extra_files=extra).eval()
            meta = json.loads(extra["meta.json"])
        else:
            meta = torch.load(model_path, map_location=self.device)
            model = build_model(meta["arch"], pretrained=False)
            model.load_state_dict(meta["state_dict"])
            self.model = WithCAM(model).to(self.device).eval()
        self.classes, self.threshold = meta["classes"], meta["threshold"]
        self.tf = eval_transform(meta["img_size"])

    @torch.no_grad()
    def predict(self, image, locate=False, threshold=None, tta=True):
        """image: file path or PIL image. Returns a dict with the verdict and probabilities.
        With locate=True it also returns the image size and, for a faulty image, "regions" (boxes around
        the defect) and "activation_map" (the model's class activation map, for a heatmap); see localize.py."""
        thresh = self.threshold if threshold is None else float(threshold)
        img = load_rgb(image) if isinstance(image, (str, Path)) else image.convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        out = self.model(x)
        if tta:
            out_flip = self.model(torch.flip(x, dims=[3]))
            if isinstance(out, tuple):  # (logits, cams); older TorchScript exports return logits only
                (logits, cams), (logits_f, cams_f) = out, out_flip
                cams = (cams.relu() + torch.flip(cams_f.relu(), dims=[3])) / 2
            else:
                logits, logits_f, cams = out, out_flip, None
            logits = (logits + logits_f) / 2
        else:
            if isinstance(out, tuple):
                logits, cams = out
                cams = cams.relu()
            else:
                logits, cams = out, None
        probs = torch.softmax(logits.float(), 1)[0].cpu()
        p_fault = float(1 - probs[0])
        faulty = p_fault >= thresh
        defect = int(probs[1:].argmax()) + 1
        result = {
            "faulty": faulty,
            "label": "FAULTY" if faulty else "NOT FAULTY",
            "fault_probability": round(p_fault, 4),
            "defect_type": self.classes[defect] if faulty else None,
            "class_probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
        }
        if locate:
            result["width"], result["height"] = img.size
            result["threshold"] = round(thresh, 4)
            located = faulty and cams is not None
            cam = cams[0, defect].cpu() if located else None
            result["regions"] = find_regions(cam, *img.size) if located else []
            # coarse map (img_size/32 cells per side) of where the defect score came from, scaled to 0..1
            result["activation_map"] = ((cam / cam.max().clamp(min=1e-8)).round(decimals=4).tolist()
                                        if located else None)
        return result


def collect(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("--model", default=ROOT / "models" / "best.pt")
    ap.add_argument("--csv", help="optional path to write results as CSV")
    args = ap.parse_args()

    det = FaultDetector(args.model)
    results = []
    for path in collect(args.inputs):
        r = det.predict(path)
        results.append({"image": str(path), **r})
        extra = f" ({r['defect_type']})" if r["faulty"] else ""
        print(f"{r['label']:10s}{extra:15s} p_fault={r['fault_probability']:.3f}  {path}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "label", "fault_probability", "defect_type"])
            for r in results:
                w.writerow([r["image"], r["label"], r["fault_probability"], r["defect_type"] or ""])
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
