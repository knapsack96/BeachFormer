import json
import math
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

# ============================================================
# CONFIGURAZIONE PARAMETRI & PERCORSI
# ============================================================

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cartella sorgente CP_100 e relativo JSON
BASE_DIR = Path(r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset\CP_100")
JSON_FILE = BASE_DIR.parent / "dataset_100.json"

# Cartella di output indipendente per l'esperimento CP_100
OUTPUT_DIR = BASE_DIR.parent / "yolo_dataset_CP100"

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

# Mappatura delle classi (modifica o aggiungi classi se ne hai più di una)
CLASS_MAPPING = {"a_element": 0}


# ============================================================
# FUNZIONI UTILI
# ============================================================


def normalize_labelstudio_filename(filename):
    """Rimuove l'hash generato da Label Studio all'inizio del nome file."""
    filename = Path(filename).name
    match = re.search(
        r"((?:CP|MS|TC|TGN|TGS)_.*)$", filename, flags=re.IGNORECASE
    )
    if match:
        return match.group(1)
    return filename


def convert_polygon_to_yolo_seg(task):
    """Converte i poligoni da Label Studio al formato YOLO v8 Segmentation."""
    yolo_lines = []
    annotations_list = task.get("annotations", [])

    for ann in annotations_list:
        for result in ann.get("result", []):
            if result.get("type") == "polygonlabels":
                val = result.get("value", {})
                points = val.get("points", [])
                labels = val.get("polygonlabels", [])

                if not points or not labels:
                    continue

                label_name = labels[0]
                class_id = CLASS_MAPPING.get(label_name, 0)

                # Conversione percentuali Label Studio [0..100] -> coordinate normalizzate YOLO [0..1]
                normalized_coords = []
                for pt in points:
                    px = pt[0] / 100.0
                    py = pt[1] / 100.0
                    normalized_coords.extend([f"{px:.6f}", f"{py:.6f}"])

                line = f"{class_id} " + " ".join(normalized_coords)
                yolo_lines.append(line)

    return yolo_lines


def calculate_split_counts(n):
    """Calcola il numero esatto di elementi per Train, Val e Test."""
    if n <= 0:
        return 0, 0, 0
    raw = [n * TRAIN_RATIO, n * VAL_RATIO, n * TEST_RATIO]
    counts = [math.floor(v) for v in raw]
    remainder = n - sum(counts)
    fractions = [raw[i] - counts[i] for i in range(3)]
    order = sorted(range(3), key=lambda i: fractions[i], reverse=True)
    for i in range(remainder):
        counts[order[i]] += 1
    return tuple(counts)


# ============================================================
# MAIN
# ============================================================


def main():
    print("=" * 70)
    print("ELABORAZIONE INDIPENDENTE DATASET CP_100")
    print("=" * 70)

    if not JSON_FILE.exists():
        raise FileNotFoundError(
            f"Impossibile trovare il file JSON:\n{JSON_FILE}"
        )

    # 1. Creazione cartelle YOLO di destinazione
    for split in ["train", "val", "test"]:
        (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    # 2. Lettura del JSON di Label Studio
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    # 3. Mappatura delle immagini fisiche presenti in CP_100
    images = [
        p
        for p in BASE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    img_map = {p.name.lower(): p for p in images}

    groups = defaultdict(list)
    unmatched = 0

    # 4. Matching e conversione delle annotazioni
    for task in tasks:
        fname = task.get("file_upload")
        if not fname:
            data = task.get("data", {})
            img_val = data.get("image")
            if img_val:
                fname = Path(img_val).name

        if not fname:
            unmatched += 1
            continue

        normalized_name = normalize_labelstudio_filename(fname)
        real_img_path = img_map.get(normalized_name.lower())

        if real_img_path is None:
            unmatched += 1
            continue

        labels_yolo = convert_polygon_to_yolo_seg(task)

        # Raggruppamento per sottocartella per mantenere lo split stratificato
        try:
            rel_p = real_img_path.relative_to(BASE_DIR)
            folder_group = rel_p.parts[0] if len(rel_p.parts) > 1 else "root"
        except ValueError:
            folder_group = "root"

        groups[folder_group].append(
            {
                "img_path": real_img_path,
                "labels": labels_yolo,
                "filename": real_img_path.name,
            }
        )

    if unmatched > 0:
        print(
            f"Attenzione: {unmatched} task non sono stati associati ad un'immagine."
        )

    # 5. Split stratificato (70% Train, 15% Val, 15% Test)
    rng = random.Random(SEED)
    train_items, val_items, test_items = [], [], []

    for folder in sorted(groups.keys()):
        items = list(groups[folder])
        rng.shuffle(items)
        n = len(items)
        n_tr, n_va, n_te = calculate_split_counts(n)

        train_items.extend(items[:n_tr])
        val_items.extend(items[n_tr : n_tr + n_va])
        test_items.extend(items[n_tr + n_va :])

    # 6. Copia immagini e salvataggio file .txt delle etichette
    for split_name, items in [
        ("train", train_items),
        ("val", val_items),
        ("test", test_items),
    ]:
        dest_img_dir = OUTPUT_DIR / split_name / "images"
        dest_lbl_dir = OUTPUT_DIR / split_name / "labels"

        for item in items:
            # Copia immagine
            shutil.copy2(item["img_path"], dest_img_dir / item["filename"])

            # Salva etichetta YOLO .txt
            txt_name = item["img_path"].stem + ".txt"
            with open(
                dest_lbl_dir / txt_name, "w", encoding="utf-8"
            ) as f_out:
                f_out.write("\n".join(item["labels"]))

    # 7. Creazione automatica del file data.yaml
    yaml_path = OUTPUT_DIR / "data.yaml"
    yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: train/images
val: val/images
test: test/images

names:
  0: a_element
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")

    # 8. Report finale
    print("\nPROCESSO COMPLETATO!")
    print(f"Dataset YOLO generato in: {OUTPUT_DIR}")
    print(
        f"Totale immagini elaborate: {len(train_items) + len(val_items) + len(test_items)}"
    )
    print(
        f" - Train: {len(train_items)}\n - Val: {len(val_items)}\n - Test: {len(test_items)}"
    )


if __name__ == "__main__":
    main()