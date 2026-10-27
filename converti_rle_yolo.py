import json
import re
import traceback
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURAZIONE
# ============================================================

JSON_FILE = Path("dataset_40.json")
OUTPUT_DIR = Path("yolo_dataset")
MANIFEST_FILE = OUTPUT_DIR / "split_manifest.json"

CLASS_ID = 0
CLASS_NAME = "a_element"

MIN_CONTOUR_AREA = 1.0

MAX_DETAILED_ERRORS = 10


# ============================================================
# DECODER RLE LABEL STUDIO
# ============================================================

class InputStream:

    def __init__(self, data):
        self.data = data
        self.i = 0

    def read(self, size):

        if self.i + size > len(self.data):
            raise ValueError(
                f"RLE non valido: lettura oltre il buffer "
                f"(posizione={self.i}, richiesta={size}, "
                f"lunghezza={len(self.data)})"
            )

        out = self.data[
            self.i:self.i + size
        ]

        self.i += size

        return int(out, 2)


def access_bit(data, num):

    base = num // 8
    shift = 7 - (num % 8)

    return (
        data[base]
        & (1 << shift)
    ) >> shift


def bytes_to_bits(data):

    return "".join(
        str(access_bit(data, i))
        for i in range(len(data) * 8)
    )


def decode_labelstudio_rle(rle):

    if not isinstance(rle, list):
        raise TypeError(
            "Il campo rle non è una lista."
        )

    if not rle:
        raise ValueError(
            "Il campo rle è vuoto."
        )

    data = bytes(rle)

    bits = bytes_to_bits(data)

    stream = InputStream(bits)

    num = stream.read(32)

    word_size = (
        stream.read(5) + 1
    )

    rle_sizes = [
        stream.read(4) + 1
        for _ in range(4)
    ]

    output = np.zeros(
        num,
        dtype=np.uint8
    )

    i = 0

    while i < num:

        repeated = stream.read(1)

        size_index = stream.read(2)

        run_length = (
            stream.read(
                rle_sizes[size_index]
            ) + 1
        )

        j = i + run_length

        if j > num:
            raise ValueError(
                "RLE non valido: "
                f"i={i}, "
                f"run_length={run_length}, "
                f"num={num}"
            )

        if repeated:

            value = stream.read(
                word_size
            )

            output[i:j] = value

            i = j

        else:

            while i < j:

                value = stream.read(
                    word_size
                )

                output[i] = value

                i += 1

    return output


def decode_mask(result):

    value = result.get(
        "value",
        {}
    )

    if value.get("format") != "rle":
        raise ValueError(
            "Result non RLE."
        )

    rle = value.get("rle")

    if not rle:
        raise ValueError(
            "RLE vuoto."
        )

    width = int(
        result["original_width"]
    )

    height = int(
        result["original_height"]
    )

    decoded = decode_labelstudio_rle(
        rle
    )

    expected = (
        width
        * height
        * 4
    )

    if len(decoded) != expected:

        raise ValueError(
            "Dimensione RLE inattesa:\n"
            f"width={width}\n"
            f"height={height}\n"
            f"decodificati={len(decoded)}\n"
            f"attesi={expected}"
        )

    rgba = decoded.reshape(
        height,
        width,
        4
    )

    alpha = rgba[:, :, 3]

    mask = np.where(
        alpha > 0,
        255,
        0
    ).astype(np.uint8)

    return mask


# ============================================================
# NOMI FILE
# ============================================================

def normalize_filename(filename):

    filename = Path(
        str(filename)
    ).name

    match = re.search(
        r"((?:CP|MS|TC|TGN|TGS)_.*)$",
        filename,
        flags=re.IGNORECASE
    )

    if match:
        return match.group(1)

    return filename


def filename_keys(filename):

    filename = Path(
        str(filename)
    ).name

    normalized = normalize_filename(
        filename
    )

    return {
        filename.lower(),
        normalized.lower()
    }


# ============================================================
# DATASET LABEL STUDIO
# ============================================================

def load_dataset():

    print()
    print("=" * 70)
    print("LETTURA DATASET LABEL STUDIO")
    print("=" * 70)

    with open(
        JSON_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    print(
        f"Task trovati: {len(data)}"
    )

    return data


def build_task_map(data):

    task_map = {}

    for task in data:

        filename = task.get(
            "file_upload"
        )

        if not filename:
            continue

        for key in filename_keys(
            filename
        ):

            task_map[key] = task

    return task_map


# ============================================================
# MANIFEST
# ============================================================

def load_manifest():

    print()
    print("=" * 70)
    print("LETTURA SPLIT MANIFEST")
    print("=" * 70)

    with open(
        MANIFEST_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        manifest = json.load(f)

    print(
        "Tipo manifest:",
        type(manifest).__name__
    )

    return manifest


def extract_entries(manifest):

    if isinstance(
        manifest,
        list
    ):

        return manifest

    if isinstance(
        manifest,
        dict
    ):

        # Caso 1:
        # {"items": [...]}

        if isinstance(
            manifest.get("items"),
            list
        ):

            return manifest["items"]

        # Caso 2:
        # {"train": [...],
        #  "val": [...],
        #  "test": [...]}

        entries = []

        for split_name in (
            "train",
            "val",
            "validation",
            "test"
        ):

            value = manifest.get(
                split_name
            )

            if isinstance(
                value,
                list
            ):

                for item in value:

                    if isinstance(
                        item,
                        dict
                    ):

                        copy = dict(item)

                        # Se lo split non è già
                        # presente nell'elemento,
                        # lo aggiungiamo.
                        if "split" not in copy:

                            copy["split"] = (
                                "val"
                                if split_name
                                == "validation"
                                else split_name
                            )

                        entries.append(
                            copy
                        )

        if entries:
            return entries

        # Caso 3:
        # dizionario contenente liste
        for value in manifest.values():

            if isinstance(
                value,
                list
            ):

                for item in value:

                    if isinstance(
                        item,
                        dict
                    ):

                        entries.append(
                            item
                        )

        if entries:
            return entries

    raise ValueError(
        "Struttura split_manifest.json "
        "non riconosciuta."
    )


# ============================================================
# LETTURA SPLIT
# ============================================================

def get_split(item):

    # Caso standard
    split = item.get(
        "split"
    )

    if split:
        return normalize_split(
            split
        )

    # Possibili nomi alternativi
    for key in (
        "dataset",
        "set",
        "subset",
        "partition"
    ):

        value = item.get(
            key
        )

        if value:
            return normalize_split(
                value
            )

    return None


def normalize_split(split):

    if split is None:
        return None

    split = str(
        split
    ).strip().lower()

    if split in (
        "train",
        "training"
    ):

        return "train"

    if split in (
        "val",
        "valid",
        "validation"
    ):

        return "val"

    if split in (
        "test",
        "testing"
    ):

        return "test"

    return None


# ============================================================
# TASK
# ============================================================

def find_task(
    filename,
    task_map
):

    for key in filename_keys(
        filename
    ):

        task = task_map.get(
            key
        )

        if task is not None:
            return task

    return None


# ============================================================
# RLE
# ============================================================

def get_rle_results(task):

    results = []

    for annotation in task.get(
        "annotations",
        []
    ):

        for result in annotation.get(
            "result",
            []
        ):

            value = result.get(
                "value",
                {}
            )

            if (
                isinstance(value, dict)
                and value.get("format")
                == "rle"
            ):

                results.append(
                    result
                )

    return results


# ============================================================
# MASCHERA -> POLIGONI
# ============================================================

def mask_to_yolo_polygons(mask):

    height, width = mask.shape

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    polygons = []

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < MIN_CONTOUR_AREA:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        epsilon = (
            0.001
            * perimeter
        )

        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        if len(approx) < 3:
            continue

        points = approx.reshape(
            -1,
            2
        )

        polygon = []

        for x, y in points:

            xn = (
                float(x)
                / float(width)
            )

            yn = (
                float(y)
                / float(height)
            )

            xn = max(
                0.0,
                min(1.0, xn)
            )

            yn = max(
                0.0,
                min(1.0, yn)
            )

            polygon.extend([
                xn,
                yn
            ])

        if len(polygon) >= 6:

            polygons.append(
                polygon
            )

    return polygons


# ============================================================
# SCRITTURA LABEL
# ============================================================

def write_label(
    path,
    polygons
):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        for polygon in polygons:

            values = [
                str(CLASS_ID)
            ]

            values.extend(
                f"{x:.6f}"
                for x in polygon
            )

            f.write(
                " ".join(values)
                + "\n"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    if not JSON_FILE.exists():

        raise FileNotFoundError(
            f"JSON non trovato:\n"
            f"{JSON_FILE.resolve()}"
        )

    if not MANIFEST_FILE.exists():

        raise FileNotFoundError(
            f"Manifest non trovato:\n"
            f"{MANIFEST_FILE.resolve()}"
        )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    data = load_dataset()

    task_map = build_task_map(
        data
    )

    print(
        f"Task indicizzati: "
        f"{len(data)}"
    )

    print(
        f"Chiavi filename indicizzate: "
        f"{len(task_map)}"
    )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest = load_manifest()

    entries = extract_entries(
        manifest
    )

    print(
        f"Entry manifest: "
        f"{len(entries)}"
    )

    # --------------------------------------------------------
    # Mostra struttura del primo elemento
    # --------------------------------------------------------

    if entries:

        print()
        print(
            "ESEMPIO PRIMA ENTRY MANIFEST:"
        )

        print(
            json.dumps(
                entries[0],
                indent=2,
                ensure_ascii=False
            )
        )

    # --------------------------------------------------------
    # Statistiche
    # --------------------------------------------------------

    converted = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    no_rle = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    empty = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    errors = []

    total_polygons = 0

    # --------------------------------------------------------
    # Conversione
    # --------------------------------------------------------

    for index, item in enumerate(
        entries,
        start=1
    ):

        filename = item.get(
            "image"
        )

        if filename:

            filename = Path(
                str(filename)
            ).name

        split = get_split(
            item
        )

        # ----------------------------------------------
        # DEBUG split
        # ----------------------------------------------

        if split is None:

            error = (
                f"[{index}] "
                f"{filename}: "
                f"split non determinabile. "
                f"Chiavi presenti: "
                f"{list(item.keys())}"
            )

            errors.append(
                error
            )

            if len(errors) <= MAX_DETAILED_ERRORS:

                print(
                    "DETTAGLIO ERRORE:",
                    error
                )

            continue

        # ----------------------------------------------
        # Task
        # ----------------------------------------------

        task = find_task(
            filename,
            task_map
        )

        if task is None:

            error = (
                f"[{index}] "
                f"{filename}: "
                "task Label Studio non trovato."
            )

            errors.append(
                error
            )

            if len(errors) <= MAX_DETAILED_ERRORS:

                print(
                    "DETTAGLIO ERRORE:",
                    error
                )

            continue

        # ----------------------------------------------
        # RLE
        # ----------------------------------------------

        rle_results = get_rle_results(
            task
        )

        if not rle_results:

            no_rle[split] += 1

            print(
                f"[NO RLE] {filename}"
            )

            continue

        # ----------------------------------------------
        # Decode
        # ----------------------------------------------

        try:

            combined_mask = None

            for result in rle_results:

                mask = decode_mask(
                    result
                )

                if combined_mask is None:

                    combined_mask = mask.copy()

                else:

                    if (
                        combined_mask.shape
                        != mask.shape
                    ):

                        raise ValueError(
                            "Dimensioni maschere "
                            "diverse."
                        )

                    combined_mask = np.maximum(
                        combined_mask,
                        mask
                    )

            # ------------------------------------------
            # Poligoni
            # ------------------------------------------

            polygons = (
                mask_to_yolo_polygons(
                    combined_mask
                )
            )

            label_dir = (
                OUTPUT_DIR
                / split
                / "labels"
            )

            label_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            label_path = (
                label_dir
                / (
                    Path(filename).stem
                    + ".txt"
                )
            )

            write_label(
                label_path,
                polygons
            )

            converted[split] += 1

            total_polygons += len(
                polygons
            )

            if not polygons:

                empty[split] += 1

                print(
                    f"[VUOTO] {filename}"
                )

            else:

                print(
                    f"[OK] {filename} "
                    f"-> {split} "
                    f"-> {len(polygons)} poligoni"
                )

        except Exception as exc:

            error = (
                f"[{index}] "
                f"{filename}: "
                f"task_id={task.get('id')}: "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            errors.append(
                error
            )

            if len(errors) <= MAX_DETAILED_ERRORS:

                print()
                print(
                    "=" * 70
                )

                print(
                    "DETTAGLIO ERRORE RLE"
                )

                print(
                    "=" * 70
                )

                print(
                    f"File: {filename}"
                )

                print(
                    f"Task: {task.get('id')}"
                )

                print(
                    f"Split: {split}"
                )

                print(
                    f"Numero RLE: "
                    f"{len(rle_results)}"
                )

                print(
                    f"Tipo errore: "
                    f"{type(exc).__name__}"
                )

                print(
                    f"Messaggio: {exc}"
                )

                print(
                    "\nTRACEBACK:"
                )

                traceback.print_exc()

                print(
                    "=" * 70
                )

    # ========================================================
    # REPORT
    # ========================================================

    report = (
        OUTPUT_DIR
        / "rle_conversion_report.txt"
    )

    with open(
        report,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "REPORT CONVERSIONE RLE -> YOLO\n"
        )

        f.write(
            "=" * 70
            + "\n\n"
        )

        f.write(
            f"Task dataset: "
            f"{len(data)}\n"
        )

        f.write(
            f"Entry manifest: "
            f"{len(entries)}\n"
        )

        f.write(
            f"File convertiti: "
            f"{sum(converted.values())}\n"
        )

        f.write(
            f"Poligoni: "
            f"{total_polygons}\n"
        )

        f.write(
            f"Errori: "
            f"{len(errors)}\n\n"
        )

        for split in (
            "train",
            "val",
            "test"
        ):

            f.write(
                f"{split.upper()}\n"
            )

            f.write(
                f"  Convertiti: "
                f"{converted[split]}\n"
            )

            f.write(
                f"  Senza RLE: "
                f"{no_rle[split]}\n"
            )

            f.write(
                f"  Senza poligoni: "
                f"{empty[split]}\n\n"
            )

        if errors:

            f.write(
                "\nERRORI\n"
            )

            f.write(
                "-" * 70
                + "\n"
            )

            for error in errors:

                f.write(
                    error + "\n"
                )

    # ========================================================
    # RISULTATO
    # ========================================================

    print()
    print("=" * 70)
    print("RISULTATO CONVERSIONE")
    print("=" * 70)

    print(
        f"File convertiti : "
        f"{sum(converted.values())}"
    )

    print(
        f"Poligoni totali : "
        f"{total_polygons}"
    )

    print()

    for split in (
        "train",
        "val",
        "test"
    ):

        print(
            f"{split.upper():5} "
            f"convertiti={converted[split]:4d}  "
            f"senza RLE={no_rle[split]:4d}  "
            f"vuoti={empty[split]:4d}"
        )

    print()

    if errors:

        print(
            f"ATTENZIONE: "
            f"{len(errors)} errori."
        )

    else:

        print(
            "Nessun errore."
        )

    print()

    print(
        "Report:"
    )

    print(
        report.resolve()
    )


if __name__ == "__main__":
    main()