"""
ablation_dwatt.py

Ablation study di DWAttNet sullo STESSO dataset, split, augmentation, loss,
ottimizzatore e metriche di train_seg.py. Ogni variante toglie (o cambia) UN
solo componente rispetto al modello completo.

Varianti:
  full          modello completo
  no_cross      niente cross-attention nel decoder (solo concatenazione skip)
  no_mhsa       niente self-attention nel bottleneck
  no_attention  ne' cross-attention ne' MHSA (decoder solo convoluzionale)
  no_dw         blocchi residuali con conv 3x3 standard al posto delle depthwise
  mlp_head      head non lineare (conv3x3 + BN + GELU + conv1x1)
  no_pretrain   encoder inizializzato a caso (nessun peso ImageNet)

Esempi:
    python ablation_dwatt.py
    python ablation_dwatt.py --variants full no_cross no_mhsa
    python ablation_dwatt.py --seeds 42 43 44          # media +- std su 3 seed
    python ablation_dwatt.py --epochs 1 --variants full no_cross   # smoke test

Le varianti gia' completate (esiste test_metrics.json) vengono SALTATE: se il
processo si interrompe puoi rilanciare lo stesso comando e riprende da dove era.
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
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder
from torch.utils.data import DataLoader

from dwatt_net import AttnBlock, DWResBlock
from seg_common import (
    DATASET_DIR, OUTPUT_ROOT, SegDataset, autocast_ctx, evaluate,
    format_metrics, seed_worker, set_seed,
)


# ============================================================
# MODELLO CON INTERRUTTORI
# ============================================================

class ResConvBlock(nn.Module):
    """Residuo con due conv 3x3 standard (usato solo nella variante no_dw)."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.body(x))


class AblDecoderStage(nn.Module):
    def __init__(self, enc_ch, dim, heads, sr, use_cross, block):
        super().__init__()
        self.skip = nn.Sequential(nn.Conv2d(enc_ch, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.cross = AttnBlock(dim, heads, sr=sr, cross=True) if use_cross else None
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * dim, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.GELU()
        )
        self.res = nn.Sequential(block(dim), block(dim))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        sk = self.skip(skip)
        if self.cross is not None:
            x = self.cross(x, sk)
        x = self.fuse(torch.cat([x, sk], dim=1))
        return self.res(x)


class AblDWAttNet(nn.Module):
    def __init__(self, encoder_name="resnet34", pretrained=True, classes=1,
                 dim=128, heads=8, use_cross=True, use_mhsa=True,
                 use_dw=True, head="linear"):
        super().__init__()
        self.encoder = get_encoder(
            encoder_name, in_channels=3, depth=5,
            weights="imagenet" if pretrained else None,
        )
        ch = list(self.encoder.out_channels)[-4:]
        block = DWResBlock if use_dw else ResConvBlock

        self.bottleneck_in = nn.Sequential(
            nn.Conv2d(ch[3], dim, 1, bias=False), nn.BatchNorm2d(dim)
        )
        self.bottleneck = nn.ModuleList(
            [AttnBlock(dim, heads, sr=1, cross=False) for _ in range(2)] if use_mhsa else []
        )
        self.bottleneck_res = block(dim)

        self.dec16 = AblDecoderStage(ch[2], dim, heads, 2, use_cross, block)
        self.dec8 = AblDecoderStage(ch[1], dim, heads, 4, use_cross, block)
        self.dec4 = AblDecoderStage(ch[0], dim, heads, 8, use_cross, block)

        if head == "linear":
            self.head = nn.Conv2d(dim, classes, 1)
        else:
            self.head = nn.Sequential(
                nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim),
                nn.GELU(), nn.Conv2d(dim, classes, 1),
            )

    def forward(self, x):
        H, W = x.shape[-2:]
        f4, f8, f16, f32 = self.encoder(x)[-4:]
        y = self.bottleneck_in(f32)
        for blk in self.bottleneck:
            y = blk(y)
        y = self.bottleneck_res(y)
        y = self.dec16(y, f16)
        y = self.dec8(y, f8)
        y = self.dec4(y, f4)
        return F.interpolate(self.head(y), size=(H, W), mode="bilinear", align_corners=False)


# nome -> argomenti del modello (solo quelli che differiscono dal default)
VARIANTS = {
    "full": {},
    "no_cross": {"use_cross": False},
    "no_mhsa": {"use_mhsa": False},
    "no_attention": {"use_cross": False, "use_mhsa": False},
    "no_dw": {"use_dw": False},
    "mlp_head": {"head": "mlp"},
    "no_pretrain": {"pretrained": False},
}


# ============================================================
# ARGOMENTI
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="batch size EFFETTIVO")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4, help="usa 1e-4 con encoder mit_*")
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--data", type=Path, default=DATASET_DIR)
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "ablation_dwatt")
    return ap.parse_args()


# ============================================================
# TRAINING DI UNA VARIANTE (stesso protocollo di train_seg.py)
# ============================================================

def train_one(variant, seed, args, device, train_ds, val_ds, test_ds):
    run_dir = args.out / f"{variant}_s{seed}"
    done = run_dir / "test_metrics.json"
    if done.exists():
        print(f"[SKIP] {variant} seed {seed}: gia' completata")
        return json.loads(done.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    micro_batch = args.batch // args.accum
    use_amp = device.type == "cuda"
    set_seed(seed)

    kw = {"encoder_name": args.encoder, "pretrained": True, **VARIANTS[variant]}
    model = AblDWAttNet(**kw).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print("\n" + "=" * 70)
    print(f"VARIANTE: {variant} | seed {seed} | parametri {n_params:.1f} M")
    print("=" * 70)

    g = torch.Generator()
    g.manual_seed(seed)
    drop_last = len(train_ds) % micro_batch == 1
    loader = DataLoader(
        train_ds, batch_size=micro_batch, shuffle=True, num_workers=args.workers,
        worker_init_fn=seed_worker, generator=g, drop_last=drop_last,
        pin_memory=device.type == "cuda",
    )

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.999),
    )
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_epoch = max(1, -(-len(loader) // args.accum))
    warmup_steps = max(round(args.warmup_epochs * steps_per_epoch), 100)

    def lr_now(step, epoch):
        warm = min(1.0, (step + 1) / warmup_steps)
        lf = (1 - epoch / args.epochs) * (1 - args.lrf) + args.lrf
        return args.lr * warm * lf

    csv_path = run_dir / "results.csv"
    fields = ["epoch", "train_loss", "val_precision", "val_recall",
              "val_f1_dice", "val_iou", "lr", "time_s"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_iou, best_epoch, step = -1.0, -1, 0
    t_start = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        running, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)

        for bi, (x, y, _) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast_ctx(device, use_amp):
                logits = model(x)
            logits = logits.float()
            loss = bce_loss(logits, y) + dice_loss(logits, y)
            scaler.scale(loss / args.accum).backward()
            running += loss.item()
            nb += 1

            if (bi + 1) % args.accum == 0 or bi == len(loader) - 1:
                lr = lr_now(step, epoch)
                for gr in opt.param_groups:
                    gr["lr"] = lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1

        val = evaluate(model, val_ds, device, batch_size=max(1, micro_batch),
                       thr=args.thr, amp=use_amp, workers=args.workers)
        dt = time.time() - t0
        train_loss = running / max(1, nb)

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow({
                "epoch": epoch + 1, "train_loss": f"{train_loss:.5f}",
                "val_precision": f"{val['precision']:.5f}",
                "val_recall": f"{val['recall']:.5f}",
                "val_f1_dice": f"{val['f1_dice']:.5f}",
                "val_iou": f"{val['iou']:.5f}",
                "lr": f"{opt.param_groups[0]['lr']:.6f}", "time_s": f"{dt:.1f}",
            })

        is_best = val["iou"] > best_iou
        if is_best:
            best_iou, best_epoch = val["iou"], epoch + 1
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"[{variant} s{seed}] ep {epoch + 1:3d}/{args.epochs} | loss {train_loss:.4f} | "
              f"val IoU {val['iou']:.3f} Dice {val['f1_dice']:.3f} | {dt:.0f}s"
              + ("  *best*" if is_best else ""))

    train_min = (time.time() - t_start) / 60

    # valutazione finale con i pesi della miglior epoca (scelta sul VALIDATION)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    final = {}
    for split_name, ds in (("val", val_ds), ("test", test_ds)):
        final[split_name] = evaluate(model, ds, device, batch_size=max(1, micro_batch),
                                     thr=args.thr, amp=use_amp, workers=args.workers)
        print("\n" + format_metrics(f"{variant} s{seed} - {split_name.upper()}", final[split_name]))

    final.update({"variant": variant, "seed": seed, "best_epoch": best_epoch,
                  "params_M": n_params, "train_min": train_min,
                  "encoder": args.encoder, "epochs": args.epochs})
    done.write_text(json.dumps(final, indent=2), encoding="utf-8")

    del model, opt, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return final


# ============================================================
# RIEPILOGO
# ============================================================

def ms(vals):
    a = np.array(vals, dtype=float)
    sd = a.std(ddof=1) if len(a) > 1 else 0.0
    return a.mean(), sd


def summarize(args):
    rows = []
    for v in args.variants:
        runs = []
        for s in args.seeds:
            p = args.out / f"{v}_s{s}" / "test_metrics.json"
            if p.exists():
                runs.append(json.loads(p.read_text(encoding="utf-8")))
        if not runs:
            continue
        row = {"variant": v, "n_seeds": len(runs), "params_M": runs[0]["params_M"],
               "train_min": float(np.mean([r["train_min"] for r in runs]))}
        for key in ("iou", "f1_dice", "precision", "recall", "mean_image_iou"):
            row[f"test_{key}"] = ms([r["test"][key] for r in runs])
        row["val_iou"] = ms([r["val"]["iou"] for r in runs])
        rows.append(row)
    if not rows:
        return

    ref = next((r["test_iou"][0] for r in rows if r["variant"] == "full"), None)
    cols = ["variant", "n_seeds", "params_M", "val_iou", "test_iou", "d_iou_vs_full",
            "test_f1_dice", "test_precision", "test_recall", "test_mean_image_iou", "train_min"]

    def fmt(r, c):
        if c == "variant":
            return r["variant"]
        if c == "n_seeds":
            return str(r["n_seeds"])
        if c == "params_M":
            return f"{r['params_M']:.1f}"
        if c == "train_min":
            return f"{r['train_min']:.0f}"
        if c == "d_iou_vs_full":
            return "-" if ref is None else f"{r['test_iou'][0] - ref:+.4f}"
        m, sd = r[c]
        return f"{m:.4f} +- {sd:.4f}" if r["n_seeds"] > 1 else f"{m:.4f}"

    with open(args.out / "ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r, c) for c in cols])

    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(fmt(r, c) for c in cols) + " |")
    (args.out / "ablation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "=" * 70)
    print("RIEPILOGO ABLATION (metriche su TEST, epoca scelta sul VALIDATION)")
    print("=" * 70)
    print("\n".join(md))
    print(f"\nSalvato in: {args.out / 'ablation_summary.csv'} e .md")


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    if args.batch % args.accum != 0:
        raise SystemExit("--batch deve essere divisibile per --accum")

    if torch.cuda.is_available():
        device = torch.device("cuda", 0)
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("ATTENZIONE: GPU CUDA non disponibile, il training sara' molto lento.")

    args.out.mkdir(parents=True, exist_ok=True)
    train_ds = SegDataset("train", args.imgsz, train=True, root=args.data)
    val_ds = SegDataset("val", args.imgsz, train=False, root=args.data)
    test_ds = SegDataset("test", args.imgsz, train=False, root=args.data)
    print(f"Train {len(train_ds)} | Val {len(val_ds)} | Test {len(test_ds)} immagini")
    print(f"Varianti: {args.variants} | seed: {args.seeds}")

    for seed in args.seeds:
        for v in args.variants:
            train_one(v, seed, args, device, train_ds, val_ds, test_ds)
            summarize(args)  # riepilogo aggiornato dopo ogni run

    summarize(args)


if __name__ == "__main__":
    main()