"""
eval_fastsam.py - valutazione pixel-level di un FastSAM gia' addestrato (senza ri-addestrare).

    python eval_fastsam.py
    python eval_fastsam.py --conf 0.15
"""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from seg_common import (
    DATASET_DIR, OUTPUT_ROOT, SegDataset, draw_overlay, format_metrics,
    read_image_rgb, read_label_polygons, rasterize, save_image_rgb, select_visual_images,
)
from train_fastsam import predict_mask, evaluate_pixel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=OUTPUT_ROOT / "fastsam_s_50ep")
    ap.add_argument("--data", type=Path, default=DATASET_DIR)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.run / "weights" / "best.pt"))

    final = {}
    for split in ("val", "test"):
        ds = SegDataset(split, args.imgsz, train=False, root=args.data)
        final[split] = evaluate_pixel(model, ds, args, device)
        print("\n" + format_metrics(split.upper(), final[split]))

    final["model"] = "fastsam"
    final["conf"] = args.conf
    (args.run / "test_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (args.run / "test_report.txt").write_text(
        f"Modello: FastSAM | conf={args.conf}\n\n"
        + format_metrics("VALIDATION", final["val"]) + "\n"
        + format_metrics("TEST", final["test"]),
        encoding="utf-8",
    )

    test_ds = SegDataset("test", args.imgsz, train=False, root=args.data)
    out_dir = args.run / "test_outputs"
    for p in select_visual_images(test_ds.images, n=4, seed=args.seed):
        idx = test_ds.images.index(p)
        pred = predict_mask(model, p, args.imgsz, args.conf, args.iou, device)
        h, w = pred.shape
        gt = rasterize(read_label_polygons(test_ds.labels[idx]), w, h).astype(bool)
        save_image_rgb(out_dir / p.name, draw_overlay(read_image_rgb(p), pred, gt))
        print("  OK -", p.name)

    print(f"\nSalvato in: {args.run}")


if __name__ == "__main__":
    main()