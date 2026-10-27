"""
train_fastsam.py

Fine-tuning di FastSAM (architettura YOLOv8-seg) sul dataset yolo_dataset,
poi valutazione pixel-level (foreground vs background) a risoluzione originale,
con le STESSE metriche e le STESSE immagini di esempio dei modelli semantici.

Esempi:
    python train_fastsam.py
    python train_fastsam.py --weights FastSAM-x.pt --batch 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from seg_common import (
    DATASET_DIR, OUTPUT_ROOT, PixelMetrics, SegDataset, draw_overlay,
    format_metrics, read_image_rgb, read_label_polygons, rasterize,
    save_image_rgb, select_visual_images, set_seed,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="FastSAM-s.pt", help="FastSAM-s.pt oppure FastSAM-x.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conf", type=float, default=0.25, help="soglia di confidenza in inferenza")
    ap.add_argument("--iou", type=float, default=0.7, help="soglia NMS")
    ap.add_argument("--data", type=Path, default=DATASET_DIR)
    ap.add_argument("--yaml", type=Path, default=None,
                    help="data.yaml esistente (se omesso ne viene creato uno)")
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    ap.add_argument("--name", default="fastsam_s_50ep")
    return ap.parse_args()


def make_yaml(data_dir: Path, out_path: Path) -> Path:
    out_path.write_text(
        f"path: {data_dir.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: a_element\n",
        encoding="utf-8",
    )
    return out_path


@torch.no_grad()
def predict_mask(model, img_path: Path, imgsz, conf, iou, device) -> np.ndarray:
    img_rgb = read_image_rgb(img_path)
    h, w = img_rgb.shape[:2]
    bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])
    r = model.predict(bgr, imgsz=imgsz, conf=conf, iou=iou, retina_masks=False,
                      device=device, verbose=False)[0]
    mask = np.zeros((h, w), dtype=np.uint8)
    if r.masks is not None and len(r.masks.xy) > 0:
        polys = [np.round(p).astype(np.int32) for p in r.masks.xy if len(p) >= 3]
        if polys:
            cv2.fillPoly(mask, polys, 1)
    return mask.astype(bool)


def evaluate_pixel(model, ds: SegDataset, args, device) -> dict:
    pm = PixelMetrics()
    for i, p in enumerate(ds.images):
        pred = predict_mask(model, p, args.imgsz, args.conf, args.iou, device)
        h, w = pred.shape
        gt = rasterize(read_label_polygons(ds.labels[i]), w, h)
        pm.update(pred, gt)
    return pm.compute()


def main():
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        print("ATTENZIONE: GPU CUDA non disponibile, il training sara' molto lento.")
        device = "cpu"
    else:
        device = 0
        print("GPU:", torch.cuda.get_device_name(0))

    args.out.mkdir(parents=True, exist_ok=True)
    data_yaml = args.yaml or make_yaml(args.data, args.out / "fastsam_data.yaml")

    # ---------------- training ----------------
    # NB: si usa YOLO(), non FastSAM(): la classe FastSAM non ha il trainer.
    model = YOLO(args.weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        device=device,
        project=str(args.out),
        name=args.name,
        plots=True,
    )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    print("Pesi migliori:", best)

    # ---------------- valutazione pixel-level ----------------
    model = YOLO(str(best))
    final = {}
    for split in ("val", "test"):
        ds = SegDataset(split, args.imgsz, train=False, root=args.data)
        final[split] = evaluate_pixel(model, ds, args, device)
        print("\n" + format_metrics(split.upper(), final[split]))

    final["model"] = "fastsam"
    final["weights"] = args.weights
    (run_dir / "test_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (run_dir / "test_report.txt").write_text(
        f"Modello: FastSAM ({args.weights})\n\n"
        + format_metrics("VALIDATION", final["val"]) + "\n"
        + format_metrics("TEST", final["test"]),
        encoding="utf-8",
    )

    # ---------------- immagini di esempio (le stesse degli altri modelli) ----------------
    test_ds = SegDataset("test", args.imgsz, train=False, root=args.data)
    out_dir = run_dir / "test_outputs"
    for p in select_visual_images(test_ds.images, n=4, seed=args.seed):
        idx = test_ds.images.index(p)
        pred = predict_mask(model, p, args.imgsz, args.conf, args.iou, device)
        h, w = pred.shape
        gt = rasterize(read_label_polygons(test_ds.labels[idx]), w, h).astype(bool)
        save_image_rgb(out_dir / p.name, draw_overlay(read_image_rgb(p), pred, gt))
        print("  OK -", p.name)

    print(f"\nTutto salvato in: {run_dir}")


if __name__ == "__main__":
    main()