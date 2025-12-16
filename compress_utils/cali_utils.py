import json
import os
import random
from typing import List, Optional

try:
    from datasets import Dataset, load_dataset
except ImportError as exc:  # pragma: no cover - import guard for CLI use
    raise ImportError(
        "datasets package is required for MJHQDataProcessor. Install via `pip install datasets`."
    ) from exc


josn_path = '/home/shaoyuantian/.cache/huggingface/hub/datasets--playgroundai--MJHQ-30K/snapshots/15b0a659e066e763d0e9a6cd8f00e25f8af5e084/'


class MJHQDataProcessor:
    """Utility wrapper around the MJHQ-30K dataset for prompt sampling."""

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        dataset_id: str = "playgroundai/MJHQ-30K",
        split: str = "train",
    ) -> None:
        self.dataset_path = dataset_path
        self.dataset_id = dataset_id
        self.split = split
        self.dataset = self._load_dataset()

    def _load_dataset(self) -> Dataset:
        """Load dataset from local json or Hugging Face hub."""
        if self.dataset_path:
            meta_path = self._resolve_meta_path(self.dataset_path)
            with open(meta_path, "r") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                records = [{"image_id": k, **v} for k, v in raw.items()]
            elif isinstance(raw, list):
                records = raw
            else:
                raise ValueError("Unsupported meta_data.json format; expected dict or list")
            return Dataset.from_list(records)
        return load_dataset(self.dataset_id, split=self.split)

    @staticmethod
    def _resolve_meta_path(path: str) -> str:
        """Return absolute path to meta_data.json whether path is dir or file."""
        abs_path = os.path.abspath(path)
        if os.path.isdir(abs_path):
            meta_file = os.path.join(abs_path, "meta_data.json")
        else:
            meta_file = abs_path
        if not os.path.exists(meta_file):
            raise FileNotFoundError(f"meta_data.json not found at {meta_file}")
        return meta_file

    def get_prompts(self, category: str = "people", num_samples: int = 128) -> List[str]:
        """Sample prompts for a target category."""
        filtered = self.dataset.filter(lambda example: example.get("category") == category)
        total = len(filtered)
        if total == 0:
            print(f"Warning: No samples found for category '{category}'.")
            return []

        if total <= num_samples:
            prompts = filtered["prompt"]
        else:
            indices = random.sample(range(total), num_samples)
            prompts = filtered.select(indices)["prompt"]
        return list(prompts)


if __name__ == "__main__":
    import argparse
    import json
    import tempfile
    import random

    parser = argparse.ArgumentParser(description="Test MJHQDataProcessor")
    parser.add_argument("--dataset_path", type=str, default=josn_path,
                        help="Local path to MJHQ root or meta_data.json")
    parser.add_argument("--dataset_id", type=str, default="playgroundai/MJHQ-30K", help="HF dataset repo id")
    parser.add_argument("--category", type=str, default="people", help="Category to sample prompts from")
    parser.add_argument("--num_samples", type=int, default=128, help="Number of prompts to fetch")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling prompts")
    args = parser.parse_args()

    def run_processor(path: Optional[str]) -> None:
        processor = MJHQDataProcessor(dataset_path=path, dataset_id=args.dataset_id)
        random.seed(args.seed)
        prompts = processor.get_prompts(category=args.category, num_samples=args.num_samples)
        print(f"Retrieved {len(prompts)} prompts from {'local dataset' if path else args.dataset_id}")
        for idx, prompt in enumerate(prompts, 1):
            print(f"{idx}: {prompt}")

    try:
        run_processor(args.dataset_path)
    except Exception as exc:
        print(f"Failed to load dataset at {args.dataset_path}: {exc}")
