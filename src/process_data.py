import os
import shutil
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from PIL import Image
from tqdm import tqdm

RAW_DATA_DIR       = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
LABELS_DIR         = Path("data/labels")
CSV_PATH           = RAW_DATA_DIR / "class_names.xlsx - Sheet1.csv"

IMG_SIZE = 300
SPLITS   = {"train": 0.8, "val": 0.1, "test": 0.1}


def get_csv_info(csv_path: Path) -> None:
    try:
        df = pd.read_csv(csv_path)
        print(f"CSV chargé : {len(df)} entrées")
        print(df.head())
        print("Colonnes :", df.columns.tolist())
        print("Valeurs manquantes :\n", df.isnull().sum())
    except Exception as e:
        print(f"Erreur chargement CSV : {e}")
        raise


def load_class_names(csv_path: Path) -> dict:
    try:
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['Chinese Name of Dish', 'English Name of Dish'])
        df['Chinese Name of Dish'] = df['Chinese Name of Dish'].str.strip()
        df['English Name of Dish'] = df['English Name of Dish'].str.strip()

        class_map = {}
        for _, row in df.iterrows():
            folder_name = str(int(row['Index'])).zfill(3)
            label = f"{row['English Name of Dish']} ({row['Chinese Name of Dish']})"
            class_map[folder_name] = label

        print(f"{len(class_map)} classes chargées")
        print("Exemple :", list(class_map.items())[:3])
        return class_map

    except Exception as e:
        print(f"Erreur lecture classes : {e}")
        raise


def resize_and_save(src: Path, dst: Path) -> bool:
    try:
        with Image.open(src) as img:
            img = img.convert("RGB")  
            img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, quality=95)
        return True
    except Exception as e:
        print(f"Image ignorée {src.name} : {e}")
        return False


def split_class(class_dir: Path, class_name: str) -> dict:
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    images = [p for p in class_dir.iterdir()
              if p.suffix.lower() in extensions]

    if len(images) < 10:
        print(f"  Classe '{class_name}' ignorée — {len(images)} images seulement")
        return {}

    train_imgs, temp_imgs = train_test_split(
        images, test_size=(1 - SPLITS["train"]), random_state=42
    )
    val_ratio = SPLITS["val"] / (SPLITS["val"] + SPLITS["test"])
    val_imgs, test_imgs = train_test_split(
        temp_imgs, test_size=(1 - val_ratio), random_state=42
    )

    stats = {}
    for split, split_imgs in [("train", train_imgs),
                               ("val",   val_imgs),
                               ("test",  test_imgs)]:
        count = 0
        for img_path in split_imgs:
            dst = PROCESSED_DATA_DIR / split / class_name / img_path.name
            if resize_and_save(img_path, dst):
                count += 1
        stats[split] = count

    return stats


def save_classes_txt(class_map: dict) -> None:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    class_names = sorted([
        p.name for p in (PROCESSED_DATA_DIR / "train").iterdir()
        if p.is_dir()
    ])
    with open(LABELS_DIR / "classes.txt", "w", encoding="utf-8") as f:
        for name in class_names:
            label = class_map.get(name, name)
            f.write(f"{name},{label}\n")
    print(f"classes.txt sauvegardé — {len(class_names)} classes")


def prepare() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    get_csv_info(CSV_PATH)
    class_map = load_class_names(CSV_PATH)

    dataset_dir = RAW_DATA_DIR / "train600x600"
    print(f"Dataset trouvé : {dataset_dir}")

    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    print(f"{len(class_dirs)} classes à traiter\n")

    total = {"train": 0, "val": 0, "test": 0}
    skipped = 0

    for class_dir in tqdm(class_dirs, desc="Traitement des classes"):
        class_name = class_dir.name
        stats = split_class(class_dir, class_name)
        if not stats:
            skipped += 1
            continue
        for split, count in stats.items():
            total[split] += count

    save_classes_txt(class_map)

    print("\nRésumé :")
    print(f"  Classes ignorées : {skipped}")
    for split, count in total.items():
        print(f"  {split:5s} : {count} images")
    print(f"\nPrêt pour l'entraînement dans {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    prepare()