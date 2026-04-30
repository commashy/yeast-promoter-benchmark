from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

BASE_TO_ID = np.full(256, 255, dtype=np.uint8)
BASE_TO_ID[ord("A")] = 0
BASE_TO_ID[ord("C")] = 1
BASE_TO_ID[ord("G")] = 2
BASE_TO_ID[ord("T")] = 3

LIBRARY_TO_ID = {"GPD": 0, "ZEV": 1}


def _encode_sequence(seq: str) -> np.ndarray:
    seq_bytes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    encoded = BASE_TO_ID[seq_bytes]
    if (encoded == 255).any():
        bad_chars = sorted({chr(ch) for ch in seq_bytes[encoded == 255]})
        raise ValueError(f"Unexpected DNA bases in sequence: {bad_chars}")
    return encoded


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_benchmark_splits(
    data_dir: Path | str,
    valid_partition: int = 0,
    library: str = "all",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    split_dir = data_dir / "splits"

    valid_path = split_dir / f"paper_valid_partition_{valid_partition}.csv"
    test_path = split_dir / "paper_test.csv"
    train_paths = [
        split_dir / f"paper_valid_partition_{idx}.csv"
        for idx in range(10)
        if idx != valid_partition and (split_dir / f"paper_valid_partition_{idx}.csv").exists()
    ]

    train_df = pd.concat([_read_csv(path) for path in train_paths], ignore_index=True)
    valid_df = _read_csv(valid_path)
    test_df = _read_csv(test_path)

    if library != "all":
        for name, df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
            if library not in {"GPD", "ZEV"}:
                raise ValueError(f"Unsupported library filter: {library}")
        train_df = train_df[train_df["library"] == library].reset_index(drop=True)
        valid_df = valid_df[valid_df["library"] == library].reset_index(drop=True)
        test_df = test_df[test_df["library"] == library].reset_index(drop=True)

    return train_df, valid_df, test_df


def load_dataframe_for_subset(
    data_dir: Path | str,
    subset: str,
    valid_partition: int = 0,
    library: str = "all",
) -> pd.DataFrame:
    train_df, valid_df, test_df = load_benchmark_splits(
        data_dir=data_dir,
        valid_partition=valid_partition,
        library=library,
    )
    if subset == "train":
        return train_df
    if subset == "valid":
        return valid_df
    if subset == "test":
        return test_df
    raise ValueError(f"Unsupported subset: {subset}")


class TokenSequenceDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        crop_length: int | None = None,
        random_shift: bool = False,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.sequences = self.df["seq"].tolist()
        self.targets = self.df[["target_a", "target_b"]].to_numpy(dtype=np.float32)
        self.libraries = self.df["library"].tolist()
        self.library_ids = np.asarray([LIBRARY_TO_ID[library] for library in self.libraries], dtype=np.int64)

        if not self.sequences:
            raise ValueError("Dataset is empty.")

        self.seq_len = len(self.sequences[0])
        self.crop_length = crop_length or self.seq_len
        if self.crop_length > self.seq_len:
            raise ValueError("crop_length cannot exceed sequence length.")
        self.random_shift = random_shift
        self.max_offset = self.seq_len - self.crop_length

        self.encoded = np.empty((len(self.sequences), self.seq_len), dtype=np.uint8)
        for idx, seq in enumerate(self.sequences):
            if len(seq) != self.seq_len:
                raise ValueError("All sequences must have the same length.")
            self.encoded[idx] = _encode_sequence(seq)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offset = 0
        if self.random_shift and self.max_offset > 0:
            offset = np.random.randint(0, self.max_offset + 1)
        input_ids = self.encoded[index, offset : offset + self.crop_length]
        target = self.targets[index]
        library_id = self.library_ids[index]
        return (
            torch.as_tensor(input_ids, dtype=torch.long),
            torch.as_tensor(target, dtype=torch.float32),
            torch.as_tensor(library_id, dtype=torch.long),
        )


class MemmapEmbeddingDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, targets: np.ndarray) -> None:
        if len(embeddings) != len(targets):
            raise ValueError("Embeddings and targets must have the same number of rows.")
        self.embeddings = embeddings
        self.targets = targets.astype(np.float32, copy=False)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(np.asarray(self.embeddings[index]), dtype=torch.float32),
            torch.as_tensor(self.targets[index], dtype=torch.float32),
        )
