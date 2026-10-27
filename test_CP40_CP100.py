import gc
from pathlib import Path
import random
import cv2
import torch
from ultralytics import YOLO

# ============================================================
# CONFIGURAZIONI GENERALI
# ============================================================

IMG_SIZE = 640
BATCH_SIZE = 8
NUM_IMAGES = 4
RANDOM_SEED = 42

BASE_DATASET_DIR = Path(
    r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset"
)
RUNS_DIR = BASE_DATASET_DIR / "runs"

# Definizione configurazioni per i due esperimenti
EXPERIMENTS = {
    "CP_40": {
        "yaml": BASE_DATASET_DIR / "yolo_dataset_CP40" / "data.yaml",
        "test_images": BASE_DATASET_DIR
        / "yolo_dataset_CP40"
        / "test"
        / "images",
        "output_dir": BASE_DATASET_DIR / "test_outputs_CP40",
        "exp_prefix": "exp_CP_40",
    },
    "CP_100": {
        "yaml": BASE_DATASET_DIR / "yolo_dataset_CP100" / "data.yaml",
        "test_images": BASE_DATASET_DIR
        / "yolo_dataset_CP100"
        / "test"
        / "images",
        "output_dir": BASE_DATASET_DIR / "test_outputs_CP100",
        "exp_prefix": "exp_CP_100",
    },
}


# ============================================================
# RICERCA RICORSIVA DEL MIGLIOR MODEL_PATH
# ============================================================


def find_best_model_path(prefix):
    """Cerca ricorsivamente qualsiasi file best.pt appartenente ad una run con il prefisso fornito."""
    # Trova tutti i file best.pt dentro le sottocartelle di RUNS_DIR
    candidates = list(RUNS_DIR.rglob("best.pt"))

    matching_weights = []
    for best_file in candidates:
        # Controlla se una delle cartelle padre contiene il prefisso (es. exp_CP_40_20260922...)
        for parent in best_file.parents:
            if parent.name.startswith(prefix):
                matching_weights.append(best_file)
                break

    if not matching_weights:
        raise FileNotFoundError(
            f"Nessun file best.pt trovato per l'esperimento '{prefix}' "
            f"dentro la struttura di cartelle in: {RUNS_DIR.resolve()}"
        )

    # Ordina per data di modifica e prende il più recente
    matching_weights.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    best_model_path = matching_weights[0]

    return best_model_path


# ============================================================
# FUNZIONE DI TEST PER SINGOLO ESPERIMENTO
# ============================================================


def run_experiment_test(exp_name, exp_cfg, device):
    print("\n" + "=" * 70)
    print(f"AVVIO EVALUATION TEST SET: {exp_name}")
    print("=" * 70)

    # 1. Ricerca del modello best.pt
    model_path = find_best_model_path(exp_cfg["exp_prefix"])
    print(f"Modello individuato e caricato:\n{model_path}")

    model = YOLO(str(model_path))

    # 2. Valutazione sul Test Set
    if not exp_cfg["yaml"].exists():
        raise FileNotFoundError(
            f"File YAML non trovato: {exp_cfg['yaml']}"
        )

    print("\nCalcolo metriche sul TEST SET...")
    results = model.val(
        data=str(exp_cfg["yaml"]),
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=device,
        project=str(RUNS_DIR),
        name=f"test_{exp_name}",
        plots=True,
        verbose=True,
    )

    # 3. Stampa Metriche Box & Segmentazione
    print("\n" + "-" * 40)
    print(f"RISULTATI METRICHE - {exp_name}")
    print("-" * 40)

    try:
        print("\n--- BOX ---")
        print(f"Precision : {results.box.mp:.4f}")
        print(f"Recall    : {results.box.mr:.4f}")
        print(f"mAP50     : {results.box.map50:.4f}")
        print(f"mAP50-95  : {results.box.map:.4f}")
    except Exception as e:
        print("Metriche BOX non disponibili:", e)

    try:
        print("\n--- SEGMENTAZIONE / MASK ---")
        print(f"Precision : {results.seg.mp:.4f}")
        print(f"Recall    : {results.seg.mr:.4f}")
        print(f"mAP50     : {results.seg.map50:.4f}")
        print(f"mAP50-95  : {results.seg.map:.4f}")
    except Exception as e:
        print("Metriche SEGMENTAZIONE non disponibili:", e)

    # 4. Selezione 4 immagini causali
    test_img_dir = exp_cfg["test_images"]
    if not test_img_dir.exists():
        raise FileNotFoundError(f"Cartella test/images non trovata: {test_img_dir}")

    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    image_files = []
    for ext in extensions:
        image_files.extend(test_img_dir.glob(ext))
        image_files.extend(test_img_dir.glob(ext.upper()))

    image_files = list(set(image_files))
    print(f"\nImmagini trovate nel test set: {len(image_files)}")

    if len(image_files) < NUM_IMAGES:
        raise RuntimeError(
            f"Trovate solo {len(image_files)} immagini. Ne servono almeno {NUM_IMAGES}."
        )

    random.seed(RANDOM_SEED)
    selected_images = random.sample(image_files, NUM_IMAGES)

    exp_cfg["output_dir"].mkdir(parents=True, exist_ok=True)
    print("\nGenerazione e salvataggio predizioni per 4 immagini campionate...")

    # 5. Esecuzione predizioni singolarmente (anti Out Of Memory)
    for img_path in selected_images:
        try:
            prediction_results = model.predict(
                source=str(img_path),
                imgsz=IMG_SIZE,
                device=device,
                save=False,
                verbose=False,
                batch=1,
            )

            res = prediction_results[0]
            plotted_image = res.plot()

            out_path = exp_cfg["output_dir"] / img_path.name
            cv2.imwrite(str(out_path), plotted_image)
            print(f"  [OK] Salvata predizione: {out_path.name}")

            del plotted_image, res, prediction_results
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        except Exception as err:
            print(f"  [ERRORE] Durante l'elaborazione di {img_path.name}: {err}")


# ============================================================
# MAIN
# ============================================================


def main():
    print("=" * 70)
    print("VERIFICA HARDWARE PER IL TEST")
    print("=" * 70)

    if torch.cuda.is_available():
        device = 0
        print("GPU CUDA disponibile:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("ATTENZIONE: GPU CUDA non disponibile. Il test verrà eseguito su CPU.")

    print("=" * 70)

    # Esegui il test sequenziale per CP_40 e CP_100
    for exp_name, exp_cfg in EXPERIMENTS.items():
        run_experiment_test(exp_name, exp_cfg, device)

    print("\n" + "=" * 70)
    print("TEST COMPLETATI CON SUCCESSO PER ENTRAMBI GLI ESPERIMENTI!")
    print("=" * 70)
    print(f"1. Risultati e immagini CP_40:  {EXPERIMENTS['CP_40']['output_dir']}")
    print(f"2. Risultati e immagini CP_100: {EXPERIMENTS['CP_100']['output_dir']}")
    print("=" * 70)


if __name__ == "__main__":
    main()