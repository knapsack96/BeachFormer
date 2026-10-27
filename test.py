from ultralytics import YOLO
import torch
from pathlib import Path
import random
import cv2
import gc


def main():

    # ============================================================
    # CONFIGURAZIONE
    # ============================================================

    DATA_YAML = r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset\yolo_dataset\data.yaml"

    MODEL_PATH = r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset\runs\segment\runs\yolov8n_seg_50ep-3\weights\best.pt"

    IMG_SIZE = 640
    BATCH_SIZE = 8

    # Cartella immagini del TEST SET
    TEST_IMAGES_DIR = Path(
        r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset\yolo_dataset\test\images"
    )

    # Cartella dove salvare le 4 immagini con le predizioni
    OUTPUT_DIR = Path(
        r"C:\Users\193768\Desktop\Tesi Campana\dataset\dataset\test_outputs"
    )

    # Numero di immagini da salvare
    NUM_IMAGES = 4

    # Seed per ottenere sempre le stesse 4 immagini
    RANDOM_SEED = 42


    # ============================================================
    # VERIFICA DISPOSITIVO
    # ============================================================

    print("=" * 70)
    print("VERIFICA DISPOSITIVO")
    print("=" * 70)

    if torch.cuda.is_available():

        DEVICE = 0

        print("GPU CUDA disponibile!")
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA PyTorch:", torch.version.cuda)

    else:

        DEVICE = "cpu"

        print("ATTENZIONE: GPU CUDA non disponibile.")
        print("Il test verrà eseguito sulla CPU.")

    print("=" * 70)


    # ============================================================
    # CONTROLLO MODELLO
    # ============================================================

    model_path = Path(MODEL_PATH)

    if not model_path.exists():

        raise FileNotFoundError(
            f"\nModello non trovato:\n{model_path}\n\n"
            "Controlla il percorso di best.pt."
        )

    print("\nCaricamento modello:")
    print(model_path)

    model = YOLO(str(model_path))


    # ============================================================
    # TEST SET
    # ============================================================

    print("\n")
    print("=" * 70)
    print("TEST SET")
    print("=" * 70)

    print("\nValutazione sul TEST SET...")
    print("Il test set contiene 75 immagini.\n")

    results = model.val(

        data=DATA_YAML,

        # IMPORTANTE:
        # usa il TEST SET e non validation
        split="test",

        imgsz=IMG_SIZE,

        batch=BATCH_SIZE,

        device=DEVICE,

        project="runs",

        name="test_yolov8n_seg",

        plots=True,

        verbose=True,
    )


    # ============================================================
    # RISULTATI TEST
    # ============================================================

    print("\n")
    print("=" * 70)
    print("RISULTATI TEST")
    print("=" * 70)


    # ------------------------------------------------------------
    # BOX
    # ------------------------------------------------------------

    try:

        print("\n--- BOX ---")

        print(f"Precision : {results.box.mp:.4f}")
        print(f"Recall    : {results.box.mr:.4f}")
        print(f"mAP50     : {results.box.map50:.4f}")
        print(f"mAP50-95  : {results.box.map:.4f}")

    except Exception as e:

        print("\nMetriche BOX non disponibili.")
        print("Errore:", e)


    # ------------------------------------------------------------
    # SEGMENTAZIONE
    # ------------------------------------------------------------

    try:

        print("\n--- SEGMENTAZIONE / MASK ---")

        print(f"Precision : {results.seg.mp:.4f}")
        print(f"Recall    : {results.seg.mr:.4f}")
        print(f"mAP50     : {results.seg.map50:.4f}")
        print(f"mAP50-95  : {results.seg.map:.4f}")

    except Exception as e:

        print("\nMetriche SEGMENTAZIONE non disponibili.")
        print("Errore:", e)


    # ============================================================
    # CARTELLA OUTPUT
    # ============================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ============================================================
    # CERCA LE IMMAGINI DEL TEST SET
    # ============================================================

    print("\n")
    print("=" * 70)
    print("SELEZIONE IMMAGINI")
    print("=" * 70)

    image_files = []

    extensions = [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.JPG",
        "*.JPEG",
        "*.PNG",
    ]

    for extension in extensions:

        image_files.extend(
            TEST_IMAGES_DIR.glob(extension)
        )


    # Elimina eventuali duplicati
    image_files = list(
        set(image_files)
    )


    print(
        f"\nImmagini trovate nel test set: {len(image_files)}"
    )


    if len(image_files) < NUM_IMAGES:

        raise RuntimeError(
            f"\nSono state trovate solo "
            f"{len(image_files)} immagini.\n"
            f"Ne servono almeno {NUM_IMAGES}."
        )


    # ============================================================
    # SELEZIONE CASUALE
    # ============================================================

    random.seed(RANDOM_SEED)

    selected_images = random.sample(
        image_files,
        NUM_IMAGES
    )


    print("\nImmagini selezionate:")

    for image_path in selected_images:

        print(" -", image_path.name)


    # ============================================================
    # PREDIZIONE
    # ============================================================

    print("\n")
    print("=" * 70)
    print("GENERAZIONE PREDIZIONI")
    print("=" * 70)


    # IMPORTANTISSIMO:
    # elaboriamo UNA SOLA immagine alla volta
    # per evitare CUDA OUT OF MEMORY.

    for image_path in selected_images:

        print("\n")
        print("-" * 70)
        print("Elaborazione:")
        print(image_path.name)
        print("-" * 70)


        try:

            # ----------------------------------------------------
            # PREDIZIONE
            # ----------------------------------------------------

            prediction_results = model.predict(

                source=str(image_path),

                imgsz=IMG_SIZE,

                device=DEVICE,

                save=False,

                verbose=False,

                batch=1,
            )


            # Primo e unico risultato
            result = prediction_results[0]


            # ----------------------------------------------------
            # CREAZIONE IMMAGINE CON PREDIZIONE
            # ----------------------------------------------------

            plotted_image = result.plot()


            # ----------------------------------------------------
            # PERCORSO OUTPUT
            # ----------------------------------------------------

            output_path = (
                OUTPUT_DIR / image_path.name
            )


            # ----------------------------------------------------
            # SALVATAGGIO
            # ----------------------------------------------------

            success = cv2.imwrite(
                str(output_path),
                plotted_image
            )


            if success:

                print(
                    "Immagine salvata:"
                )

                print(
                    output_path
                )

            else:

                print(
                    "ERRORE nel salvataggio:"
                )

                print(
                    output_path
                )


            # ----------------------------------------------------
            # LIBERA MEMORIA
            # ----------------------------------------------------

            del plotted_image
            del result
            del prediction_results

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

            gc.collect()


        except torch.OutOfMemoryError:

            print(
                "\nERRORE CUDA OUT OF MEMORY "
                f"durante {image_path.name}"
            )

            print(
                "Provo a liberare la memoria..."
            )

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

            gc.collect()


        except Exception as e:

            print(
                f"\nErrore durante "
                f"{image_path.name}:"
            )

            print(e)

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

            gc.collect()


    # ============================================================
    # RIEPILOGO FINALE
    # ============================================================

    print("\n")
    print("=" * 70)
    print("TEST COMPLETATO")
    print("=" * 70)


    print("\nModello utilizzato:")

    print(
        model_path
    )


    print("\nTest set:")

    print(
        TEST_IMAGES_DIR
    )


    print("\nRisultati metriche:")

    print(
        "runs\\test_yolov8n_seg\\"
    )


    print("\n4 immagini con predizioni:")

    print(
        OUTPUT_DIR
    )


    print("\nFile generati:")

    for image_path in selected_images:

        output_path = (
            OUTPUT_DIR / image_path.name
        )

        if output_path.exists():

            print(
                "  OK -",
                image_path.name
            )

        else:

            print(
                "  NON SALVATA -",
                image_path.name
            )


    print("\n")
    print("=" * 70)
    print("FINE")
    print("=" * 70)


# ================================================================
# AVVIO
# ================================================================

if __name__ == "__main__":

    main()