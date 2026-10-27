"""
train_seg.py

Addestra un modello di segmentazione semantica (foreground / background) con
lo stesso protocollo usato per YOLOv8n-seg, poi valuta sul TEST SET.

Esempi:
    python train_seg.py --model unet
    python train_seg.py --model segformer

Se la GPU va in out-of-memory, mantieni il batch EFFETTIVO a 8 ma dividilo:
    python train_seg.py --model segformer --batch 8 --accum 2   # micro-batch 4
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from seg_common import (
    DATASET_DIR, MODELS, OUTPUT_ROOT, SegDataset, build_model, draw_overlay,
    evaluate, format_metrics, predict_full_res, save_image_rgb,
    seed_worker, select_visual_images, set_seed, autocast_ctx,
)


# ============================================================
# ARGOMENTI (default = stesso setup del training YOLO)
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--encoder", default=None, help="encoder (default: dipende dal modello)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="batch size EFFETTIVO")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation: micro-batch = batch / accum")
    ap.add_argument("--lr", type=float, default=None, help="learning rate iniziale")
    ap.add_argument("--lrf", type=float, default=0.01, help="LR finale = lr * lrf")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--save-period", type=int, default=10)
    ap.add_argument("--thr", type=float, default=0.5, help="soglia di binarizzazione")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="non scaricare i pesi ImageNet (solo per debug)")
    ap.add_argument("--data", type=Path, default=DATASET_DIR)
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    ap.add_argument("--name", default=None)
    return ap.parse_args()


def unique_run_dir(root: Path, name: str) -> Path:
    """Come YOLO: se la cartella esiste, aggiunge -2, -3, ..."""
    d = root / name
    k = 2
    while d.exists():
        d = root / f"{name}-{k}"
        k += 1
    return d


# ============================================================
# CHECKPOINT
# ============================================================

def save_ckpt(path: Path, model, args, encoder, epoch, metrics):
    torch.save(
        {
            "model_name": args.model,
            "encoder": encoder,
            "imgsz": args.imgsz,
            "epoch": epoch,
            "val_metrics": metrics,
            "state_dict": model.state_dict(),
        },
        path,
    )


# ============================================================
# GRAFICO ANDAMENTO
# ============================================================

def plot_results(csv_path: Path, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows])
    ax[0].set_title("Train loss (BCE + Dice)")
    ax[1].plot(ep, [float(r["val_iou"]) for r in rows], label="IoU")
    ax[1].plot(ep, [float(r["val_f1_dice"]) for r in rows], label="Dice")
    ax[1].set_title("Validation")
    ax[1].legend()
    ax[2].plot(ep, [float(r["val_precision"]) for r in rows], label="Precision")
    ax[2].plot(ep, [float(r["val_recall"]) for r in rows], label="Recall")
    ax[2].set_title("Validation")
    ax[2].legend()
    for a in ax:
        a.set_xlabel("epoca")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if args.batch % args.accum != 0:
        raise SystemExit("--batch deve essere divisibile per --accum")
    micro_batch = args.batch // args.accum

    cfg = MODELS[args.model]
    lr0 = args.lr if args.lr is not None else cfg["lr"]

    set_seed(args.seed)

    print("=" * 70)
    print("VERIFICA DISPOSITIVO")
    print("=" * 70)
    if torch.cuda.is_available():
        device = torch.device("cuda", 0)
        print("GPU CUDA disponibile!")
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA:", torch.version.cuda)
    else:
        device = torch.device("cpu")
        print("ATTENZIONE: GPU CUDA non disponibile. Il training verra' eseguito sulla CPU.")
    use_amp = device.type == "cuda"
    print("=" * 70)

    # ---------------- dataset ----------------
    train_ds = SegDataset("train", args.imgsz, train=True, root=args.data)
    val_ds = SegDataset("val", args.imgsz, train=False, root=args.data)
    test_ds = SegDataset("test", args.imgsz, train=False, root=args.data)

    print(f"\nTrain: {len(train_ds)} immagini ({train_ds.n_without_label()} senza label = solo background)")
    print(f"Val  : {len(val_ds)} immagini ({val_ds.n_without_label()} senza label)")
    print(f"Test : {len(test_ds)} immagini ({test_ds.n_without_label()} senza label)")

    g = torch.Generator()
    g.manual_seed(args.seed)
    # come YOLO: evita un ultimo batch di dimensione 1 (problematico per BatchNorm)
    drop_last = len(train_ds) % micro_batch == 1
    train_loader = DataLoader(
        train_ds, batch_size=micro_batch, shuffle=True, num_workers=args.workers,
        worker_init_fn=seed_worker, generator=g, drop_last=drop_last,
        pin_memory=device.type == "cuda",
    )

    # ---------------- modello ----------------
    model, encoder = build_model(args.model, args.encoder, pretrained=not args.no_pretrained)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\nModello: {args.model} | encoder: {encoder} | parametri: {n_params:.1f} M")

    # ---------------- cartelle ----------------
    name = args.name or f"{args.model}_{args.epochs}ep"
    run_dir = unique_run_dir(args.out, name)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(
        json.dumps({**{k: str(v) for k, v in vars(args).items()},
                    "encoder": encoder, "lr0": lr0, "micro_batch": micro_batch},
                   indent=2),
        encoding="utf-8",
    )
    print(f"Risultati in: {run_dir}")

    # ---------------- ottimizzatore / loss ----------------
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr0, betas=(0.9, 0.999),
    )
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # LR: warmup lineare + decadimento lineare fino a lr0*lrf (schema di YOLO)
    steps_per_epoch = max(1, -(-len(train_loader) // args.accum))
    warmup_steps = max(round(args.warmup_epochs * steps_per_epoch), 100)

    def lr_now(step: int, epoch: int) -> float:
        warm = min(1.0, (step + 1) / warmup_steps)
        lf = (1 - epoch / args.epochs) * (1 - args.lrf) + args.lrf
        return lr0 * warm * lf

    # ---------------- training ----------------
    csv_path = run_dir / "results.csv"
    fields = ["epoch", "train_loss", "val_precision", "val_recall",
              "val_f1_dice", "val_iou", "val_mean_image_iou", "lr", "time_s"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_iou, best_epoch, step = -1.0, -1, 0
    t_start = time.time()

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        running, n_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for bi, (x, y, _) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with autocast_ctx(device, use_amp):
                logits = model(x)
            logits = logits.float()
            loss = bce_loss(logits, y) + dice_loss(logits, y)

            scaler.scale(loss / args.accum).backward()
            running += loss.item()
            n_batches += 1

            last_batch = bi == len(train_loader) - 1
            if (bi + 1) % args.accum == 0 or last_batch:
                lr = lr_now(step, epoch)
                for gr in optimizer.param_groups:
                    gr["lr"] = lr
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

        train_loss = running / max(1, n_batches)
        val = evaluate(model, val_ds, device, batch_size=max(1, micro_batch),
                       thr=args.thr, amp=use_amp, workers=args.workers)
        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow({
                "epoch": epoch + 1, "train_loss": f"{train_loss:.5f}",
                "val_precision": f"{val['precision']:.5f}",
                "val_recall": f"{val['recall']:.5f}",
                "val_f1_dice": f"{val['f1_dice']:.5f}",
                "val_iou": f"{val['iou']:.5f}",
                "val_mean_image_iou": f"{val['mean_image_iou']:.5f}",
                "lr": f"{cur_lr:.6f}", "time_s": f"{dt:.1f}",
            })

        is_best = val["iou"] > best_iou
        if is_best:
            best_iou, best_epoch = val["iou"], epoch + 1
            save_ckpt(weights_dir / "best.pt", model, args, encoder, epoch + 1, val)
        save_ckpt(weights_dir / "last.pt", model, args, encoder, epoch + 1, val)
        if args.save_period > 0 and (epoch + 1) % args.save_period == 0:
            save_ckpt(weights_dir / f"epoch{epoch + 1}.pt", model, args, encoder, epoch + 1, val)

        print(
            f"Epoca {epoch + 1:3d}/{args.epochs} | loss {train_loss:.4f} | "
            f"val P {val['precision']:.3f} R {val['recall']:.3f} "
            f"Dice {val['f1_dice']:.3f} IoU {val['iou']:.3f} | "
            f"lr {cur_lr:.2e} | {dt:.0f}s" + ("  *best*" if is_best else "")
        )

    print("=" * 70)
    print("TRAINING TERMINATO")
    print("=" * 70)
    print(f"Tempo totale: {(time.time() - t_start) / 60:.1f} min")
    print(f"Miglior epoca (val IoU): {best_epoch}  ->  IoU {best_iou:.4f}")

    plot_results(csv_path, run_dir / "results.png")

    # ---------------- valutazione finale: best.pt ----------------
    print("\n" + "=" * 70)
    print("VALUTAZIONE FINALE (best.pt, risoluzione originale)")
    print("=" * 70)

    ckpt = torch.load(weights_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    final = {}
    for split_name, ds in (("val", val_ds), ("test", test_ds)):
        final[split_name] = evaluate(model, ds, device, batch_size=max(1, micro_batch),
                                     thr=args.thr, amp=use_amp, workers=args.workers)
        print("\n" + format_metrics(split_name.upper(), final[split_name]))

    final["best_epoch"] = best_epoch
    final["model"] = args.model
    final["encoder"] = encoder
    (run_dir / "test_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (run_dir / "test_report.txt").write_text(
        f"Modello: {args.model} ({encoder}) | miglior epoca: {best_epoch}\n\n"
        + format_metrics("VALIDATION", final["val"]) + "\n"
        + format_metrics("TEST", final["test"]),
        encoding="utf-8",
    )

    # ---------------- immagini di esempio (stesse 4 di eval_yolo_pixel.py) ----------------
    out_dir = run_dir / "test_outputs"
    chosen = select_visual_images(test_ds.images, n=4, seed=args.seed)
    print("\nSalvataggio predizioni di esempio:")
    for p in chosen:
        idx = test_ds.images.index(p)
        try:
            img, pred, gt = predict_full_res(model, test_ds, idx, device, args.thr, use_amp)
            save_image_rgb(out_dir / p.name, draw_overlay(img, pred, gt))
            print("  OK -", p.name)
        except Exception as e:  # es. CUDA OOM su un'immagine
            print("  ERRORE -", p.name, ":", e)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nTutto salvato in: {run_dir}")
    print("  weights/best.pt, weights/last.pt, results.csv, results.png,")
    print("  test_metrics.json, test_report.txt, test_outputs/")


if __name__ == "__main__":
    main()
