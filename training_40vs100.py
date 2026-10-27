from datetime import datetime
from pathlib import Path
import torch
from ultralytics import YOLO

# ============================================================
# 1. CONFIGURAZIONE PARAMETRI DI TRAINING
# ============================================================

EPOCHS = 50
IMG_SIZE = 640
BATCH_SIZE = 8
SEED = 42

# Percorsi dei file data.yaml già esistenti nei due dataset YOLO
BASE_DATASET_DIR = Path(
    r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset"
)

YAML_CP40 = BASE_DATASET_DIR / "yolo_dataset_CP40" / "data.yaml"
YAML_CP100 = BASE_DATASET_DIR / "yolo_dataset_CP100" / "data.yaml"

# Nomi unici con timestamp per le cartelle di output
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUNS_DIR = Path("runs")

NAME_RUN_CP40 = f"exp_CP_40_{TIMESTAMP}"
NAME_RUN_CP100 = f"exp_CP_100_{TIMESTAMP}"


# ============================================================
# 2. VERIFICA DISPOSITIVO (GPU / CPU)
# ============================================================


def check_hardware():
    print("=" * 70)
    print("VERIFICA HARDWARE DISPOSITIVO")
    print("=" * 70)
    if torch.cuda.is_available():
        device = 0
        print("GPU CUDA disponibile:", torch.cuda.get_device_name(0))
        print("Versione CUDA:", torch.version.cuda)
    else:
        device = "cpu"
        print("ATTENZIONE: GPU CUDA non rilevata, verrà usata la CPU.")
    print("=" * 70)
    return device


# ============================================================
# 3. TRAINING SEQUENZIALE
# ============================================================


def main():
    device = check_hardware()

    dir_run_cp40 = RUNS_DIR / NAME_RUN_CP40
    dir_weights_cp40 = dir_run_cp40 / "weights"

    dir_run_cp100 = RUNS_DIR / NAME_RUN_CP100
    dir_weights_cp100 = dir_run_cp100 / "weights"
    '''
    # --------------------------------------------------------
    # ESPERIMENTO 1: CP_40
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"AVVIO ADDESTRAMENTO 1/2: CP_40 -> Cartella: {NAME_RUN_CP40}")
    print("=" * 70)

    if not YAML_CP40.exists():
        raise FileNotFoundError(
            f"Impossibile trovare il file YAML per CP_40:\n{YAML_CP40}"
        )

    model_cp40 = YOLO("yolov8n-seg.pt")
    model_cp40.train(
        data=str(YAML_CP40),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=device,
        project=str(RUNS_DIR),
        name=NAME_RUN_CP40,
        exist_ok=False,
        save=True,
        save_period=10,
        workers=0,
        seed=SEED,
        verbose=True,
    )
    '''
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # ESPERIMENTO 2: CP_100
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"AVVIO ADDESTRAMENTO 2/2: CP_100 -> Cartella: {NAME_RUN_CP100}")
    print("=" * 70)

    if not YAML_CP100.exists():
        raise FileNotFoundError(
            f"Impossibile trovare il file YAML per CP_100:\n{YAML_CP100}"
        )

    model_cp100 = YOLO("yolov8n-seg.pt")
    model_cp100.train(
        data=str(YAML_CP100),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=device,
        project=str(RUNS_DIR),
        name=NAME_RUN_CP100,
        exist_ok=False,
        save=True,
        save_period=10,
        workers=0,
        seed=SEED,
        verbose=True,
    )

    # --------------------------------------------------------
    # RIEPILOGO FINALE
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("TUTTI GLI ESPERIMENTI SONO STATI COMPLETATI CON SUCCESSO!")
    print("=" * 70)
    '''
    print("\n1. RISULTATI ESPERIMENTO CP_40:")
    print(f"   Cartella run:     {dir_run_cp40}")
    print(f"   Cartella weights: {dir_weights_cp40}")
    print(f"   Miglior modello:  {dir_weights_cp40 / 'best.pt'}")
    print(f"   Ultimo modello:   {dir_weights_cp40 / 'last.pt'}")
    '''
    print("\n2. RISULTATI ESPERIMENTO CP_100:")
    print(f"   Cartella run:     {dir_run_cp100}")
    print(f"   Cartella weights: {dir_weights_cp100}")
    print(f"   Miglior modello:  {dir_weights_cp100 / 'best.pt'}")
    print(f"   Ultimo modello:   {dir_weights_cp100 / 'last.pt'}")
    print("=" * 70)


if __name__ == "__main__":
    main()