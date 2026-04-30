import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.data import load_dataframe_for_subset

DEFAULT_MODEL_NAME = "AIRI-Institute/gena-lm-bert-base-yeast"


def pooled_hidden_state(model_outputs, attention_mask: torch.Tensor) -> torch.Tensor:
    if getattr(model_outputs, "last_hidden_state", None) is not None:
        hidden = model_outputs.last_hidden_state
    elif getattr(model_outputs, "hidden_states", None) is not None:
        hidden = model_outputs.hidden_states[-1]
    else:
        raise RuntimeError("Could not recover hidden states from model outputs.")

    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract GENA-LM yeast embeddings for one benchmark subset.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subset", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--library", choices=["all", "GPD", "ZEV"], default="all")
    parser.add_argument("--valid-partition", type=int, default=0)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataframe = load_dataframe_for_subset(
        data_dir=args.data_dir,
        subset=args.subset,
        valid_partition=args.valid_partition,
        library=args.library,
    )

    filename_stem = f"gena_yeast_vp{args.valid_partition}_{args.library}_{args.subset}"
    output_path = args.output_dir / f"{filename_stem}.npy"
    metadata_path = args.output_dir / f"{filename_stem}.json"
    if output_path.exists() and metadata_path.exists() and not args.force:
        print(f"Found existing embeddings at {output_path}")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True)
    model = model.to(args.device)
    model.eval()

    hidden_size = int(model.config.hidden_size)
    dtype = np.float16 if args.dtype == "float16" else np.float32
    embeddings = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=dtype,
        shape=(len(dataframe), hidden_size),
    )

    sequences = dataframe["seq"].tolist()
    for start in tqdm(range(0, len(sequences), args.batch_size), desc=f"embed-{args.subset}"):
        end = min(start + args.batch_size, len(sequences))
        batch_sequences = sequences[start:end]
        tokenized = tokenizer(
            batch_sequences,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        tokenized = {key: value.to(args.device) for key, value in tokenized.items()}

        with torch.no_grad():
            outputs = model(**tokenized, output_hidden_states=True, return_dict=True)
            pooled = pooled_hidden_state(outputs, tokenized["attention_mask"])

        embeddings[start:end] = pooled.detach().cpu().numpy().astype(dtype, copy=False)

    metadata = {
        "subset": args.subset,
        "library": args.library,
        "valid_partition": args.valid_partition,
        "model_name": args.model_name,
        "rows": int(len(dataframe)),
        "hidden_size": hidden_size,
        "dtype": args.dtype,
        "max_length": args.max_length,
    }
    with metadata_path.open("w") as output_file:
        json.dump(metadata, output_file, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
