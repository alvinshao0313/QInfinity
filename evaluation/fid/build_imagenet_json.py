import argparse
import json
import os
from datasets import load_dataset
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Build ImageNet validation JSONL from Hugging Face dataset")
    parser.add_argument("--output_jsonl", type=str, default="data/imagenet_val.jsonl",
                        help="Path to save the output JSONL file")
    parser.add_argument("--image_dir", type=str, default="data/imagenet_val_extracted",
                        help="Directory to save extracted images (required for evaluation script)")
    parser.add_argument("--cache_dir", type=str, default=None, help="Hugging Face cache directory (optional)")
    parser.add_argument("--dataset_name_or_path", type=str, default="ILSVRC/imagenet-1k",
                        help="Hugging Face dataset name or local path")
    args = parser.parse_args()

    print(f"Loading ImageNet-1k validation set from {args.dataset_name_or_path}...")
    # Load the dataset. This will use the default HF cache or the one specified.
    try:
        # Removed trust_remote_code=True as it is no longer supported/needed for this dataset
        dataset = load_dataset(args.dataset_name_or_path, split="validation", cache_dir=args.cache_dir)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Possible solutions:")
        print("1. If you are offline, ensure the dataset is correctly cached.")
        print("2. If you have a local copy (e.g. git clone), pass the path with --dataset_name_or_path.")
        print("3. Ensure you have access to the dataset on Hugging Face and are logged in.")
        return

    os.makedirs(args.image_dir, exist_ok=True)

    jsonl_data = []

    print(f"Processing {len(dataset)} images...")
    print(f"Images will be extracted to {args.image_dir} because the evaluation script requires physical files.")

    for i, item in tqdm(enumerate(dataset), total=len(dataset)):
        image = item['image']
        label = item['label']

        # Get label name from features
        # Format is usually "tench, Tinca tinca"
        label_name = dataset.features['label'].int2str(label)

        # Use the first synonym for the prompt
        simple_name = label_name.split(',')[0]

        # Construct a filename.
        # ImageNet validation images are typically named ILSVRC2012_val_00000001.JPEG
        # We'll use a similar 1-based index format to be safe and consistent.
        filename = f"ILSVRC2012_val_{i+1:08d}.JPEG"
        image_path = os.path.join(args.image_dir, filename)

        # Save image if it doesn't exist
        if not os.path.exists(image_path):
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(image_path)

        entry = {
            "image_path": os.path.abspath(image_path),
            "text": simple_name,
            "long_caption": f"a photo of a {simple_name}",
            "h_div_w": 1.0  # or , same as cocoimage.height / image.width
        }
        jsonl_data.append(json.dumps(entry))

    with open(args.output_jsonl, "w") as f:
        f.write("\n".join(jsonl_data))

    print(f"Successfully processed {len(jsonl_data)} items.")
    print(f"JSONL saved to: {args.output_jsonl}")
    print(f"Images extracted to: {args.image_dir}")


if __name__ == "__main__":
    main()
