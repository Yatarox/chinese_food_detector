import os 
import kagglehub
import zipfile
from pathlib import Path

RAW_DATA_DIR = Path("data/raw")
DATASET_NAME = "zachaluza/cnfood-241"


def download_dataset(dataset_name: str, output_dir: Path) -> None:
    try:
        print(f"Downloading dataset {dataset_name}...")
        path = kagglehub.dataset_download(dataset_name, output_dir=output_dir)
        print(f"Dataset downloaded and extracted to {path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

if __name__ == "__main__":
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    download_dataset(DATASET_NAME, RAW_DATA_DIR)
