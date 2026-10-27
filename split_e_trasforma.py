from pathlib import Path
from collections import defaultdict
import json
import csv
import math
import random
import re
import shutil


# ============================================================
# CONFIGURAZIONE
# ============================================================

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ============================================================
# RICERCA AUTOMATICA DEL FILE JSON
# ============================================================

def find_dataset_json():

    base_dir = Path.cwd()

    candidates = []

    for path in base_dir.rglob("*.json"):

        # Ignora eventuali file generati dallo script
        if path.name.lower() in {
            "split_manifest.json"
        }:
            continue

        candidates.append(path)

    if not candidates:

        raise FileNotFoundError(
            "Non è stato trovato alcun file JSON "
            "nella cartella corrente o nelle sue sottocartelle.\n\n"
            f"Cartella cercata:\n{base_dir}"
        )

    # Preferenze automatiche
    preferred_names = [
        "dataset_40.json",
        "dataset.json",
    ]

    for preferred_name in preferred_names:

        for path in candidates:

            if path.name.lower() == preferred_name.lower():
                return path

    # Se c'è un solo JSON, usa quello
    if len(candidates) == 1:
        return candidates[0]

    # Altrimenti mostra i candidati
    print()
    print("=" * 70)
    print("SONO STATI TROVATI PIÙ FILE JSON")
    print("=" * 70)

    for i, path in enumerate(candidates, start=1):
        print(f"[{i}] {path}")

    print()

    raise RuntimeError(
        "Sono stati trovati più file JSON e non è stato possibile "
        "identificare automaticamente quello di Label Studio."
    )


JSON_FILE = find_dataset_json()

BASE_DIR = JSON_FILE.parent

OUTPUT_DIR = BASE_DIR / "yolo_dataset"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# NORMALIZZAZIONE NOME LABEL STUDIO
# ============================================================

def normalize_labelstudio_filename(filename):
    """
    Esempi:

    c84230e3-TC_40_74.jpg
        ->
    TC_40_74.jpg

    c84230e3-TC_40_74 - Copia.jpg
        ->
    TC_40_74 - Copia.jpg

    TC_40_74.jpg
        ->
    TC_40_74.jpg

    TC_40_74 - Copia.jpg
        ->
    TC_40_74 - Copia.jpg
    """

    filename = Path(filename).name

    match = re.search(
        r"((?:CP|MS|TC|TGN|TGS)_.*)$",
        filename,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1)

    return filename


# ============================================================
# RICERCA IMMAGINI
# ============================================================

def find_images():

    print()
    print("Ricerca immagini...")

    images = []

    for path in BASE_DIR.rglob("*"):

        if not path.is_file():
            continue

        # Non cercare dentro yolo_dataset
        try:
            path.relative_to(OUTPUT_DIR)
            continue
        except ValueError:
            pass

        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            images.append(path)

    images.sort(
        key=lambda p: str(p).lower()
    )

    print(
        f"Immagini fisiche trovate: {len(images)}"
    )

    return images


# ============================================================
# MAPPA IMMAGINI FISICHE
# ============================================================

def build_image_map(images):

    image_map = {}

    for image_path in images:

        key = image_path.name.lower()

        if key in image_map:

            raise RuntimeError(
                "ERRORE: esistono due file fisici "
                "con lo stesso nome:\n\n"
                f"  {image_map[key]}\n"
                f"  {image_path}\n"
            )

        image_map[key] = image_path

    return image_map


# ============================================================
# MATCHING LABEL STUDIO -> FILE FISICO
# ============================================================

def find_real_image(filename, image_map):

    normalized = normalize_labelstudio_filename(
        filename
    )

    return image_map.get(
        normalized.lower()
    )


# ============================================================
# LETTURA DATASET LABEL STUDIO
# ============================================================

def load_dataset():

    print()
    print("=" * 70)
    print("LETTURA LABEL STUDIO")
    print("=" * 70)

    print(
        f"File JSON:\n{JSON_FILE}"
    )

    with open(
        JSON_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        dataset = json.load(f)

    if not isinstance(dataset, list):

        raise ValueError(
            "Il file JSON non contiene una lista di task Label Studio."
        )

    print(
        f"Task Label Studio: {len(dataset)}"
    )

    return dataset


# ============================================================
# RAGGRUPPAMENTO PER CARTELLA
# ============================================================

def group_by_folder(
    dataset,
    images
):

    image_map = build_image_map(
        images
    )

    groups = defaultdict(list)

    unmatched = []

    for task in dataset:

        filename = task.get(
            "file_upload"
        )

        # Fallback su data.image
        if not filename:

            data = task.get(
                "data",
                {}
            )

            image_value = data.get(
                "image"
            )

            if image_value:

                filename = Path(
                    image_value
                ).name

        if not filename:

            unmatched.append({
                "task_id": task.get("id"),
                "filename": None,
            })

            continue

        image_path = find_real_image(
            filename,
            image_map
        )

        if image_path is None:

            unmatched.append({
                "task_id": task.get("id"),
                "filename": filename,
            })

            continue

        try:

            relative_path = image_path.relative_to(
                BASE_DIR
            )

        except ValueError:

            raise RuntimeError(
                f"L'immagine non appartiene alla cartella "
                f"del dataset:\n{image_path}"
            )

        parts = relative_path.parts

        if len(parts) < 2:

            raise RuntimeError(
                "Non è possibile determinare la cartella "
                f"di origine per:\n{image_path}"
            )

        source_folder = parts[0]

        groups[source_folder].append({

            "task": task,

            "image": image_path,

            "filename": image_path.name,

            "label_studio_filename": filename,

            "folder": source_folder,
        })

    # --------------------------------------------------------
    # TASK NON ASSOCIATI
    # --------------------------------------------------------

    if unmatched:

        print()
        print("=" * 70)
        print("TASK NON ASSOCIATI")
        print("=" * 70)

        print(
            f"Task senza corrispondente file fisico: "
            f"{len(unmatched)}"
        )

        for item in unmatched[:30]:

            print(
                f"  ID={item['task_id']} "
                f"FILE={item['filename']}"
            )

        if len(unmatched) > 30:

            print(
                f"  ... altri {len(unmatched) - 30}"
            )

        raise RuntimeError(
            "Alcuni task Label Studio non sono stati "
            "associati a un'immagine fisica."
        )

    return dict(groups)


# ============================================================
# CALCOLO NUMERI SPLIT
# ============================================================

def calculate_split_counts(n):

    if n <= 0:
        return 0, 0, 0

    raw = [
        n * TRAIN_RATIO,
        n * VAL_RATIO,
        n * TEST_RATIO,
    ]

    counts = [
        math.floor(value)
        for value in raw
    ]

    remainder = n - sum(counts)

    fractions = [
        raw[i] - counts[i]
        for i in range(3)
    ]

    order = sorted(
        range(3),
        key=lambda i: fractions[i],
        reverse=True,
    )

    for i in range(remainder):

        counts[
            order[i]
        ] += 1

    return tuple(counts)


# ============================================================
# SPLIT STRATIFICATO PER CARTELLA
# ============================================================

def create_stratified_split(groups):

    rng = random.Random(
        SEED
    )

    train = []
    val = []
    test = []

    for folder in sorted(
        groups.keys()
    ):

        items = list(
            groups[folder]
        )

        rng.shuffle(
            items
        )

        n = len(items)

        n_train, n_val, n_test = (
            calculate_split_counts(n)
        )

        train.extend(
            items[:n_train]
        )

        val.extend(
            items[
                n_train:
                n_train + n_val
            ]
        )

        test.extend(
            items[
                n_train + n_val:
            ]
        )

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test


# ============================================================
# CREAZIONE CARTELLE YOLO
# ============================================================

def create_yolo_directories():

    for split in [
        "train",
        "val",
        "test",
    ]:

        (
            OUTPUT_DIR /
            split /
            "images"
        ).mkdir(
            parents=True,
            exist_ok=True
        )

        (
            OUTPUT_DIR /
            split /
            "labels"
        ).mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# COPIA IMMAGINI
# ============================================================

def copy_images(
    items,
    split
):

    destination = (
        OUTPUT_DIR /
        split /
        "images"
    )

    for item in items:

        source = item["image"]

        target = (
            destination /
            source.name
        )

        shutil.copy2(
            source,
            target
        )


# ============================================================
# MANIFEST JSON
# ============================================================

def save_manifest(
    train,
    val,
    test
):

    manifest = {

        "seed": SEED,

        "ratios": {
            "train": TRAIN_RATIO,
            "validation": VAL_RATIO,
            "test": TEST_RATIO,
        },

        "train": [],
        "validation": [],
        "test": [],
    }

    for split_name, items in [
        ("train", train),
        ("validation", val),
        ("test", test),
    ]:

        for item in items:

            manifest[split_name].append({

                "image":
                    item["filename"],

                "label_studio_filename":
                    item["label_studio_filename"],

                "source_folder":
                    item["folder"],
            })

    path = (
        OUTPUT_DIR /
        "split_manifest.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False
        )

    return path


# ============================================================
# MANIFEST CSV
# ============================================================

def save_manifest_csv(
    train,
    val,
    test
):

    path = (
        OUTPUT_DIR /
        "split_manifest.csv"
    )

    rows = []

    for split_name, items in [
        ("train", train),
        ("validation", val),
        ("test", test),
    ]:

        for item in items:

            rows.append({

                "image":
                    item["filename"],

                "label_studio_filename":
                    item["label_studio_filename"],

                "source_folder":
                    item["folder"],

                "split":
                    split_name,
            })

    rows.sort(
        key=lambda row: (
            row["source_folder"].lower(),
            row["image"].lower(),
        )
    )

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "label_studio_filename",
                "source_folder",
                "split",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


# ============================================================
# REPORT TXT
# ============================================================

def save_split_report(
    train,
    val,
    test,
    groups
):

    path = (
        OUTPUT_DIR /
        "split_report.txt"
    )

    all_items = []

    for split_name, items in [
        ("TRAIN", train),
        ("VALIDATION", val),
        ("TEST", test),
    ]:

        for item in items:

            all_items.append({

                "image":
                    item["filename"],

                "label_studio":
                    item["label_studio_filename"],

                "folder":
                    item["folder"],

                "split":
                    split_name,
            })

    all_items.sort(
        key=lambda x: (
            x["folder"].lower(),
            x["image"].lower(),
        )
    )

    total = len(
        all_items
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "=" * 120 + "\n"
        )

        f.write(
            "REPORT SPLIT DATASET\n"
        )

        f.write(
            "=" * 120 + "\n\n"
        )

        f.write(
            f"File JSON: {JSON_FILE}\n"
        )

        f.write(
            f"Seed: {SEED}\n"
        )

        f.write(
            "Rapporti: 70% train / 15% validation / 15% test\n\n"
        )

        # ----------------------------------------------------
        # RIEPILOGO GLOBALE
        # ----------------------------------------------------

        f.write(
            "DISTRIBUZIONE GLOBALE\n"
        )

        f.write(
            "-" * 120 + "\n"
        )

        for name, items in [
            ("TRAIN", train),
            ("VALIDATION", val),
            ("TEST", test),
        ]:

            percentage = (
                len(items) / total * 100
                if total
                else 0
            )

            f.write(
                f"{name:<15} "
                f"{len(items):>5} "
                f"({percentage:6.2f}%)\n"
            )

        f.write(
            f"{'TOTALE':<15} "
            f"{total:>5}\n\n"
        )

        # ----------------------------------------------------
        # DISTRIBUZIONE PER CARTELLA
        # ----------------------------------------------------

        f.write(
            "DISTRIBUZIONE PER CARTELLA\n"
        )

        f.write(
            "-" * 120 + "\n"
        )

        for folder in sorted(groups):

            folder_total = len(
                groups[folder]
            )

            train_count = sum(
                1
                for item in train
                if item["folder"] == folder
            )

            val_count = sum(
                1
                for item in val
                if item["folder"] == folder
            )

            test_count = sum(
                1
                for item in test
                if item["folder"] == folder
            )

            f.write(
                f"\n{folder}\n"
            )

            f.write(
                f"  Totale: {folder_total}\n"
            )

            f.write(
                f"  Train : {train_count:>5} "
                f"({train_count / folder_total * 100:6.2f}%)\n"
            )

            f.write(
                f"  Val   : {val_count:>5} "
                f"({val_count / folder_total * 100:6.2f}%)\n"
            )

            f.write(
                f"  Test  : {test_count:>5} "
                f"({test_count / folder_total * 100:6.2f}%)\n"
            )

        # ----------------------------------------------------
        # ASSEGNAZIONE SINGOLE IMMAGINI
        # ----------------------------------------------------

        f.write(
            "\n\n"
        )

        f.write(
            "=" * 120 + "\n"
        )

        f.write(
            "ASSEGNAZIONE DELLE SINGOLE IMMAGINI\n"
        )

        f.write(
            "=" * 120 + "\n\n"
        )

        f.write(
            f"{'FILE FISICO':<35} "
            f"{'LABEL STUDIO':<45} "
            f"{'CARTELLA':<30} "
            f"SPLIT\n"
        )

        f.write(
            "-" * 120 + "\n"
        )

        for item in all_items:

            f.write(
                f"{item['image'][:34]:<35} "
                f"{item['label_studio'][:44]:<45} "
                f"{item['folder'][:29]:<30} "
                f"{item['split']}\n"
            )

        # ----------------------------------------------------
        # ELENCO PER SPLIT
        # ----------------------------------------------------

        for split_name, items in [
            ("TRAIN", train),
            ("VALIDATION", val),
            ("TEST", test),
        ]:

            f.write(
                "\n\n"
            )

            f.write(
                "=" * 120 + "\n"
            )

            f.write(
                f"ELENCO FILE - {split_name}\n"
            )

            f.write(
                "=" * 120 + "\n"
            )

            sorted_items = sorted(
                items,
                key=lambda x: (
                    x["folder"].lower(),
                    x["filename"].lower(),
                )
            )

            current_folder = None

            for item in sorted_items:

                if item["folder"] != current_folder:

                    current_folder = item["folder"]

                    f.write(
                        f"\n[{current_folder}]\n"
                    )

                f.write(
                    f"  {item['filename']}\n"
                )

        # ----------------------------------------------------
        # CONTROLLO DUPLICATI
        # ----------------------------------------------------

        f.write(
            "\n\n"
        )

        f.write(
            "=" * 120 + "\n"
        )

        f.write(
            "CONTROLLO FINALE\n"
        )

        f.write(
            "=" * 120 + "\n\n"
        )

        filenames = [
            item["image"]
            for item in all_items
        ]

        unique_names = {
            name.lower()
            for name in filenames
        }

        f.write(
            f"Immagini assegnate: {len(filenames)}\n"
        )

        f.write(
            f"Immagini uniche:    {len(unique_names)}\n"
        )

        if len(filenames) == len(unique_names):

            f.write(
                "Duplicati tra gli split: OK\n"
            )

        else:

            f.write(
                "ATTENZIONE: sono presenti duplicati.\n"
            )

    return path


# ============================================================
# DATA.YAML
# ============================================================

def save_data_yaml():

    path = (
        OUTPUT_DIR /
        "data.yaml"
    )

    content = f"""path: {OUTPUT_DIR.as_posix()}
train: train/images
val: val/images
test: test/images

names:
  0: a_element
"""

    path.write_text(
        content,
        encoding="utf-8"
    )

    return path


# ============================================================
# RIEPILOGO A VIDEO
# ============================================================

def print_split_summary(
    train,
    val,
    test,
    groups
):

    total = (
        len(train) +
        len(val) +
        len(test)
    )

    print()
    print(
        "=" * 70
    )

    print(
        "RISULTATO SPLIT"
    )

    print(
        "=" * 70
    )

    print(
        f"TRAIN       : {len(train):>4} "
        f"({len(train) / total * 100:.2f}%)"
    )

    print(
        f"VALIDATION  : {len(val):>4} "
        f"({len(val) / total * 100:.2f}%)"
    )

    print(
        f"TEST        : {len(test):>4} "
        f"({len(test) / total * 100:.2f}%)"
    )

    print(
        f"TOTALE      : {total:>4}"
    )

    print()
    print(
        "Distribuzione per cartella:"
    )

    for folder in sorted(groups):

        folder_total = len(
            groups[folder]
        )

        train_count = sum(
            1
            for item in train
            if item["folder"] == folder
        )

        val_count = sum(
            1
            for item in val
            if item["folder"] == folder
        )

        test_count = sum(
            1
            for item in test
            if item["folder"] == folder
        )

        print()
        print(
            f"  {folder}"
        )

        print(
            f"    Train: {train_count}/{folder_total}"
        )

        print(
            f"    Val:   {val_count}/{folder_total}"
        )

        print(
            f"    Test:  {test_count}/{folder_total}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 70
    )

    print(
        "LABEL STUDIO -> YOLOv8 SEGMENTATION"
    )

    print(
        "SPLIT STRATIFICATO 70 / 15 / 15"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Cartella dataset:"
    )

    print(
        f"  {BASE_DIR}"
    )

    print()
    print(
        f"File JSON utilizzato:"
    )

    print(
        f"  {JSON_FILE}"
    )

    print()
    print(
        f"Cartella output:"
    )

    print(
        f"  {OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # 1. LETTURA JSON
    # --------------------------------------------------------

    dataset = load_dataset()

    # --------------------------------------------------------
    # 2. RICERCA IMMAGINI
    # --------------------------------------------------------

    images = find_images()

    # --------------------------------------------------------
    # 3. MATCHING
    # --------------------------------------------------------

    print()
    print(
        "Matching Label Studio -> immagini fisiche..."
    )

    groups = group_by_folder(
        dataset,
        images
    )

    total_grouped = sum(
        len(items)
        for items in groups.values()
    )

    print(
        f"Task associati correttamente: "
        f"{total_grouped}"
    )

    # --------------------------------------------------------
    # 4. DISTRIBUZIONE CARTELLE
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "DISTRIBUZIONE PER CARTELLA"
    )

    print(
        "=" * 70
    )

    for folder in sorted(groups):

        print(
            f"{folder:<40} "
            f"{len(groups[folder])}"
        )

    # --------------------------------------------------------
    # 5. SPLIT
    # --------------------------------------------------------

    print()
    print(
        "Creazione split stratificato..."
    )

    train, val, test = (
        create_stratified_split(
            groups
        )
    )

    # --------------------------------------------------------
    # 6. CARTELLE
    # --------------------------------------------------------

    create_yolo_directories()

    # --------------------------------------------------------
    # 7. COPIA IMMAGINI
    # --------------------------------------------------------

    print()
    print(
        "Copia immagini..."
    )

    copy_images(
        train,
        "train"
    )

    copy_images(
        val,
        "val"
    )

    copy_images(
        test,
        "test"
    )

    # --------------------------------------------------------
    # 8. MANIFEST
    # --------------------------------------------------------

    print()
    print(
        "Creazione manifest..."
    )

    manifest_json = save_manifest(
        train,
        val,
        test
    )

    manifest_csv = save_manifest_csv(
        train,
        val,
        test
    )

    # --------------------------------------------------------
    # 9. REPORT
    # --------------------------------------------------------

    print(
        "Creazione report..."
    )

    report = save_split_report(
        train,
        val,
        test,
        groups
    )

    # --------------------------------------------------------
    # 10. DATA.YAML
    # --------------------------------------------------------

    yaml_file = save_data_yaml()

    # --------------------------------------------------------
    # 11. RIEPILOGO
    # --------------------------------------------------------

    print_split_summary(
        train,
        val,
        test,
        groups
    )

    # --------------------------------------------------------
    # 12. OUTPUT
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "FILE GENERATI"
    )

    print(
        "=" * 70
    )

    print(
        f"Manifest JSON:"
    )

    print(
        f"  {manifest_json}"
    )

    print()
    print(
        f"Manifest CSV:"
    )

    print(
        f"  {manifest_csv}"
    )

    print()
    print(
        f"Report TXT:"
    )

    print(
        f"  {report}"
    )

    print()
    print(
        f"Data YAML:"
    )

    print(
        f"  {yaml_file}"
    )

    print()
    print(
        "=" * 70
    )

    print(
        "OPERAZIONE COMPLETATA"
    )

    print(
        "=" * 70
    )


# ============================================================
# AVVIO
# ============================================================

if __name__ == "__main__":
    main()