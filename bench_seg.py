#!/usr/bin/env python
"""
Esperimenti di segmentazione: Oxford-IIIT Pet (trimap, 3 classi), Pascal VOC binario,
CamVid (11 classi, strade urbane) e Kvasir-SEG (binario, polipi).
Modelli: U-Net, DeepLabV3, SegFormer-B0 e un modello custom (es. dwatt_net).

Installazione:
    pip install torch torchvision segmentation-models-pytorch transformers

Esempi:
    python run_experiments.py --dataset pets       --model unet
    python run_experiments.py --dataset voc_binary --model deeplabv3 --seeds 0 1 2
    python run_experiments.py --dataset camvid     --model unet --epochs 100
    python run_experiments.py --dataset kvasir     --model custom --custom-model dwatt_net.py:DWAttNet --epochs 100

Il modello custom deve avere un costruttore con l'argomento `num_classes` (o `classes`;
se presenti vengono passati anche `encoder_name` e `pretrained`) e un forward
che prende (B,3,H,W) e restituisce logits (B,num_classes,H,W) (o una tupla/dict il cui
primo elemento sono i logits).

I dataset vengono scaricati automaticamente da torchvision in --data-root.
"""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import datasets
from torchvision.datasets.utils import download_and_extract_archive

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IGNORE = 255
# Batch size del paper: 20 per U-Net e DeepLabV3, 8 per SegFormer-B0 (per la memoria).
# Per il modello custom uso 20 come per U-Net; cambialo con --batch-size.
DEFAULT_BS = {"unet": 20, "deeplabv3": 20, "segformer_b0": 8, "custom": 20}


# ----------------------------------------------------------------------------- dati
class SegDS(Dataset):
    """Resize congiunto immagine/maschera, flip orizzontale in training."""

    def __init__(self, base, kind, size, train):
        self.base, self.kind, self.size, self.train = base, kind, size, train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, mask = self.base[i]
        s = list(self.size)
        img = TF.resize(img.convert("RGB"), s, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, s, interpolation=TF.InterpolationMode.NEAREST)
        if self.train and random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        x = TF.normalize(TF.to_tensor(img), MEAN, STD)
        m = torch.from_numpy(np.array(mask)).long()
        if self.kind == "pets":
            m = m - 1  # trimap 1,2,3 -> 0=pet, 1=sfondo, 2=bordo
        elif self.kind == "camvid":
            m[m >= 11] = IGNORE  # classe 11 = void -> ignorata
        elif self.kind == "kvasir":
            m = (m > 127).long()  # maschere jpg: soglia -> 0/1
        else:
            fg = ((m > 0) & (m != IGNORE)).long()  # tutte le 20 classi -> foreground
            fg[m == IGNORE] = IGNORE  # i pixel "void" di VOC restano ignorati
            m = fg
        return x, m


CAMVID_URL = "https://codeload.github.com/alexgkendall/SegNet-Tutorial/zip/refs/heads/master"
KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
CAMVID_CLASSES = ["sky", "building", "pole", "road", "pavement", "tree",
                  "signsymbol", "fence", "car", "pedestrian", "bicyclist"]


class CamVid(Dataset):
    """CamVid 11 classi, split standard SegNet: 367 train / 101 val / 233 test (360x480).
    Etichette 0..10, 11 = void (diventa IGNORE in SegDS)."""

    def __init__(self, root, split):
        base = Path(root) / "camvid"
        d = base / "SegNet-Tutorial-master" / "CamVid"
        if not d.exists():
            download_and_extract_archive(CAMVID_URL, str(base), filename="segnet.zip")
        self.imgs = sorted((d / split).glob("*.png"))
        self.anns = sorted((d / f"{split}annot").glob("*.png"))
        assert len(self.imgs) == len(self.anns) > 0

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return Image.open(self.imgs[i]).convert("RGB"), Image.open(self.anns[i])


class Kvasir(Dataset):
    """Kvasir-SEG: 1000 immagini, binario. Split fisso 880/120 (seed 1234, indipendente
    dal seed di training). Per confrontarti con un paper usa il SUO split."""

    def __init__(self, root, train, n_test=120):
        d = Path(root) / "Kvasir-SEG"
        if not d.exists():
            download_and_extract_archive(KVASIR_URL, str(root), filename="kvasir-seg.zip")
        names = sorted(p.name for p in (d / "images").glob("*.jpg"))
        perm = np.random.RandomState(1234).permutation(len(names))
        sel = perm[:-n_test] if train else perm[-n_test:]
        self.d, self.names = d, [names[i] for i in sorted(sel)]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        return (Image.open(self.d / "images" / n).convert("RGB"),
                Image.open(self.d / "masks" / n).convert("L"))


def build_data(name, root, size):
    if name == "camvid":
        return (SegDS(CamVid(root, "train"), "camvid", size, True),
                SegDS(CamVid(root, "test"), "camvid", size, False), 11)
    if name == "kvasir":
        return (SegDS(Kvasir(root, True), "kvasir", size, True),
                SegDS(Kvasir(root, False), "kvasir", size, False), 2)
    if name == "pets":
        tr = datasets.OxfordIIITPet(root, split="trainval", target_types="segmentation", download=True)
        te = datasets.OxfordIIITPet(root, split="test", target_types="segmentation", download=False)
        return SegDS(tr, "pets", size, True), SegDS(te, "pets", size, False), 3
    tr = datasets.VOCSegmentation(root, year="2012", image_set="train", download=True)
    va = datasets.VOCSegmentation(root, year="2012", image_set="val", download=False)
    return SegDS(tr, "voc", size, True), SegDS(va, "voc", size, False), 2


# --------------------------------------------------------------------------- modelli
class SegFormerWrap(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.m = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/mit-b0", num_labels=num_classes, ignore_mismatched_sizes=True
            )
        else:
            cfg = SegformerConfig.from_pretrained("nvidia/mit-b0", num_labels=num_classes)
            self.m = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        logits = self.m(pixel_values=x).logits  # risoluzione 1/4
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def load_custom(spec, num_classes, encoder=None, pretrained=True):
    """Carica la classe custom adattandosi ai nomi degli argomenti del costruttore:
    num_classes|classes, encoder_name (se presente), pretrained (se presente)."""
    import inspect

    path, cls = spec.split(":")
    s = importlib.util.spec_from_file_location("custom_mod", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    klass = getattr(mod, cls)
    params = inspect.signature(klass.__init__).parameters
    kw = {}
    if "num_classes" in params:
        kw["num_classes"] = num_classes
    elif "classes" in params:
        kw["classes"] = num_classes
    else:
        raise TypeError(f"{cls}.__init__ deve avere un argomento 'num_classes' o 'classes'")
    if encoder and "encoder_name" in params:
        kw["encoder_name"] = encoder
    if "pretrained" in params:
        kw["pretrained"] = pretrained
    return klass(**kw)


def build_model(args, num_classes):
    weights = None if args.no_pretrained else "imagenet"
    if args.model == "unet":
        import segmentation_models_pytorch as smp
        return smp.Unet(args.encoder, encoder_weights=weights, classes=num_classes)
    if args.model == "deeplabv3":
        import segmentation_models_pytorch as smp
        return smp.DeepLabV3(args.encoder, encoder_weights=weights, classes=num_classes)
    if args.model == "segformer_b0":
        return SegFormerWrap(num_classes, pretrained=not args.no_pretrained)
    return load_custom(args.custom_model, num_classes, args.encoder, not args.no_pretrained)


def forward(model, x):
    out = model(x)
    if isinstance(out, dict):
        out = next(iter(out.values()))
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.shape[-2:] != x.shape[-2:]:
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return out


# -------------------------------------------------------------------------- metriche
class Confusion:
    def __init__(self, c, device):
        self.c = c
        self.mat = torch.zeros(c, c, dtype=torch.long, device=device)

    def update(self, pred, target):
        k = target != IGNORE
        idx = target[k] * self.c + pred[k]
        self.mat += torch.bincount(idx, minlength=self.c ** 2).reshape(self.c, self.c)

    def compute(self):
        m = self.mat.double()
        tp, row, col = m.diag(), m.sum(1), m.sum(0)
        iou = (tp / (row + col - tp).clamp(min=1)).cpu().numpy()
        dice = (2 * tp / (row + col).clamp(min=1)).cpu().numpy()
        return iou, dice


@torch.no_grad()
def evaluate(model, loader, c, device):
    model.eval()
    conf = Confusion(c, device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        conf.update(forward(model, x).argmax(1), y)
    iou, dice = conf.compute()
    res = {"mIoU": float(iou.mean()), "mDice": float(dice.mean()), "per_class_IoU": iou.tolist()}
    if c == 2:
        res["BG_IoU"], res["FG_IoU"] = float(iou[0]), float(iou[1])
        res["FG_Dice"] = float(dice[1])
    return res


# ------------------------------------------------------------------------ training
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def run_once(args, seed):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, test_ds, c = build_data(args.dataset, args.data_root, args.size)
    bs = args.batch_size or (8 if args.dataset in ('camvid', 'kvasir') else DEFAULT_BS[args.model])
    tl = DataLoader(train_ds, bs, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=True)
    el = DataLoader(test_ds, bs, shuffle=False, num_workers=args.workers)

    model = build_model(args, c).to(device)
    params = model.parameters()
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adam":
        opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tl))
             if args.scheduler == "cosine" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.cross_entropy(forward(model, x), y, ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            tot += loss.item()
        print(f"[seed {seed}] epoca {ep + 1}/{args.epochs}  loss {tot / len(tl):.4f}", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    runtime = (time.time() - t0) / 60

    res = evaluate(model, el, c, device)  # valutazione solo a fine training, nessuna selezione sul test
    res["runtime_min"], res["seed"] = runtime, seed
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["pets", "voc_binary", "camvid", "kvasir"], required=True)
    p.add_argument("--model", choices=["unet", "deeplabv3", "segformer_b0", "custom"], required=True)
    p.add_argument("--custom-model", default=None, help="percorso.py:NomeClasse (con --model custom)")
    p.add_argument("--encoder", default="resnet34", help="encoder per U-Net/DeepLabV3 (smp)")
    p.add_argument("--no-pretrained", action="store_true", help="niente pesi ImageNet")
    p.add_argument("--img-size", type=int, nargs="+", default=None,
                   help="N (quadrato) oppure H W. Default: 128 pets/voc, 352 480 camvid, 352 352 kvasir "
                        "(lati multipli di 32 per DWAttNet)")
    p.add_argument("--epochs", type=int, default=20)  # paper: 20 epoche per i baseline
    p.add_argument("--batch-size", type=int, default=None,
                   help="default per modello: 20 (U-Net, DeepLabV3, custom), 8 (SegFormer-B0)")
    p.add_argument("--lr", type=float, default=1e-3)  # paper: 0.001
    p.add_argument("--weight-decay", type=float, default=1e-3)  # paper: 0.001
    # Il paper (per quanto ho letto) non dice quale ottimizzatore e quale scheduler usa:
    p.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="adamw")
    p.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--out", default="./results")
    args = p.parse_args()
    default_size = {"pets": [128], "voc_binary": [128], "camvid": [352, 480], "kvasir": [352, 352]}
    sz = args.img_size or default_size[args.dataset]
    args.size = tuple(sz * 2 if len(sz) == 1 else sz)
    if args.model == "custom" and not args.custom_model:
        p.error("--model custom richiede --custom-model percorso.py:NomeClasse")

    runs = [run_once(args, s) for s in args.seeds]

    keys = ["mIoU", "mDice", "runtime_min"] + (
        ["BG_IoU", "FG_IoU", "FG_Dice"] if args.dataset in ("voc_binary", "kvasir") else [])
    print(f"\n=== {args.dataset} | {args.model} | {len(runs)} seed ===")
    for k in keys:
        v = np.array([r[k] for r in runs])
        print(f"{k:12s} {v.mean():.3f} ± {v.std():.3f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.dataset}_{args.model}.json").write_text(
        json.dumps({"args": vars(args), "runs": runs}, indent=2)
    )


if __name__ == "__main__":
    main()