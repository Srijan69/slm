"""
data/download.py
----------------
Download free datasets and prepare them for training.

Free data sources (no account needed):
  - wikitext-103   : ~500MB, clean Wikipedia text, great for prototyping
  - wikitext-2     : ~10MB,  tiny version for quick tests
  - openwebtext    : ~40GB,  web text (only use subset on laptop)
  - The Pile (subset via HuggingFace): various domains

Usage:
  python -m data.download --dataset wikitext --config wikitext-103-raw-v1
"""

import argparse
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm


DATASET_OPTIONS = {
    # Fully-qualified namespace/name repo ids — newer huggingface_hub rejects
    # legacy canonical names ("wikitext") with HfUriError.
    "wikitext-tiny":  ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    "wikitext":       ("Salesforce/wikitext", "wikitext-103-raw-v1"),
    "openwebtext":    ("Skylion007/openwebtext", None),     # ~40GB, use a subset
}


def download_and_save(
    dataset_key: str = "wikitext-tiny",
    cache_dir: str = "./data/cache",
    output_dir: str = "./data/processed",
    max_train_samples: int = None,   # None = all
):
    """
    Download dataset from HuggingFace and save as plain text files.
    """
    name, config = DATASET_OPTIONS[dataset_key]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"[Data] Downloading {dataset_key} ({'config: ' + config if config else 'no config'})...")

    ds = load_dataset(name, config, cache_dir=cache_dir)

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue

        split = ds[split_name]
        if max_train_samples and split_name == "train":
            split = split.select(range(min(max_train_samples, len(split))))

        out_path = Path(output_dir) / f"{split_name}.txt"
        print(f"[Data] Writing {split_name} ({len(split)} examples) -> {out_path}")

        with open(out_path, "w", encoding="utf-8") as f:
            for example in tqdm(split, desc=split_name):
                text = example.get("text", "").strip()
                if text:
                    f.write(text + "\n")

    print("[Data] Done.")


def load_text_file(path: str) -> list[str]:
    """Load a processed text file as a list of lines."""
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="wikitext-tiny",
                        choices=list(DATASET_OPTIONS.keys()))
    parser.add_argument("--cache-dir", default="./data/cache")
    parser.add_argument("--output-dir", default="./data/processed")
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()

    download_and_save(
        dataset_key=args.dataset,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples,
    )
