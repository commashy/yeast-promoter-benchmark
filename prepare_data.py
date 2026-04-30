import argparse
import json
import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import compute_benchmark_metrics

ZENODO_ZIP_URL = "https://zenodo.org/api/records/3735426/files/Promoter%20Design%20Data_2020-03.zip/content"
JOINED_MEMBER = "Promoter Design Data/FACS-Seq/means_trainable_joined.csv"
PREDS_MEMBER = "Promoter Design Data/Preds/preds_joined_all.csv"
SPLIT_SEED = 2017
TEST_FRACTION = 0.1

GPD_PREFIX = "TACGTAAATAATTAATAGTAGTGAC"
GPD_SUFFIX = "TGTCTAAAGGTGAAGAATTATTCAC"
ZEV_PREFIX = "TTTATCATTATCAATACTCGCCATTTCAAAGAATACGTAAATAATTAATAGTAGTGAC"
ZEV_SUFFIX = "TGTCTAAAGGTGAAGAATTATTCACTGGTGTTGTCCCAATTTTGGTTGAATTAGATGG"


class RemoteZipReader:
    def __init__(self, url: str, chunk_bytes: int = 1 << 20) -> None:
        self.url = url
        self.chunk_bytes = chunk_bytes
        self.file_size = self._get_file_size()
        self.entries = self._read_central_directory()

    def _get_file_size(self) -> int:
        request = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(request, timeout=120) as response:
            return int(response.headers["Content-Length"])

    def _read_range(self, start: int, end: int) -> bytes:
        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    def _read_central_directory(self) -> dict:
        tail_start = max(0, self.file_size - 200_000)
        tail = self._read_range(tail_start, self.file_size - 1)
        eocd_signature = b"PK\x05\x06"
        eocd_position = tail.rfind(eocd_signature)
        if eocd_position < 0:
            raise RuntimeError("Could not locate zip central directory.")

        fields = struct.unpack("<4s4H2LH", tail[eocd_position : eocd_position + 22])
        central_directory_size = fields[5]
        central_directory_offset = fields[6]
        central_directory = self._read_range(
            central_directory_offset,
            central_directory_offset + central_directory_size - 1,
        )

        entries = {}
        pointer = 0
        while pointer < len(central_directory):
            if central_directory[pointer : pointer + 4] != b"PK\x01\x02":
                break

            header = struct.unpack("<4s6H3L5H2L", central_directory[pointer : pointer + 46])
            filename_length = header[10]
            extra_length = header[11]
            comment_length = header[12]
            compression_method = header[4]
            compressed_size = header[8]
            uncompressed_size = header[9]
            local_header_offset = header[16]
            filename = central_directory[
                pointer + 46 : pointer + 46 + filename_length
            ].decode("utf-8")

            entries[filename] = {
                "compression_method": compression_method,
                "compressed_size": compressed_size,
                "uncompressed_size": uncompressed_size,
                "local_header_offset": local_header_offset,
            }
            pointer += 46 + filename_length + extra_length + comment_length

        return entries

    def extract_member(self, member_name: str, destination: Path, force: bool = False) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and not force:
            return destination

        if member_name not in self.entries:
            raise KeyError(f"Zip member not found: {member_name}")

        entry = self.entries[member_name]
        if entry["compression_method"] != 8:
            raise RuntimeError("Only deflate-compressed members are supported.")

        local_header = self._read_range(
            entry["local_header_offset"],
            entry["local_header_offset"] + 2048,
        )
        header = struct.unpack("<4s5H3L2H", local_header[:30])
        filename_length = header[9]
        extra_length = header[10]
        data_start = entry["local_header_offset"] + 30 + filename_length + extra_length

        decompressor = zlib.decompressobj(-15)
        with destination.open("wb") as output_file:
            position = data_start
            data_end = data_start + entry["compressed_size"]
            while position < data_end:
                data = self._read_range(position, min(position + self.chunk_bytes - 1, data_end - 1))
                output_file.write(decompressor.decompress(data))
                position += self.chunk_bytes
            output_file.write(decompressor.flush())

        return destination


def infer_library(series: pd.Series) -> pd.Series:
    gpd_mask = series.str.startswith(GPD_PREFIX) & series.str.endswith(GPD_SUFFIX)
    zev_mask = series.str.startswith(ZEV_PREFIX) & series.str.endswith(ZEV_SUFFIX)
    if not ((gpd_mask | zev_mask).all() and not (gpd_mask & zev_mask).any()):
        raise RuntimeError("Could not infer library membership for all joined sequences.")
    library = np.where(gpd_mask, "GPD", "ZEV")
    return pd.Series(library, index=series.index)


def normalize_joined_dataframe(path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    dataframe = dataframe.rename(
        columns={
            "Seq": "seq",
            "Strength_A": "target_a",
            "Strength_B": "target_b",
        }
    )
    dataframe["library"] = infer_library(dataframe["seq"])
    return dataframe[["seq", "library", "target_a", "target_b"]]


def normalize_preds_dataframe(path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    unnamed_columns = [column for column in dataframe.columns if column.startswith("Unnamed") or column == ""]
    dataframe = dataframe.drop(columns=unnamed_columns, errors="ignore")
    dataframe = dataframe.rename(
        columns={
            "Seqs": "seq",
            "Library": "library",
            "Strength_A": "target_a",
            "Strength_B": "target_b",
            "Pred_Strength_A": "pred_a",
            "Pred_Strength_B": "pred_b",
        }
    )
    return dataframe[["seq", "library", "target_a", "target_b", "pred_a", "pred_b"]]


def compute_paper_partitions(num_rows: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    test_size = int(np.floor(num_rows * TEST_FRACTION))
    first_rng = np.random.RandomState(SPLIT_SEED)
    permutation = first_rng.permutation(num_rows)
    test_indices = permutation[:test_size]
    train_pool_indices = permutation[test_size:]

    partitions = []
    current_indices = train_pool_indices.copy()
    while True:
        if len(current_indices) <= test_size:
            partitions.append(current_indices.copy())
            break
        fold_rng = np.random.RandomState(SPLIT_SEED)
        local_permutation = fold_rng.permutation(len(current_indices))
        partitions.append(current_indices[local_permutation[:test_size]].copy())
        current_indices = current_indices[local_permutation[test_size:]].copy()
    return test_indices, train_pool_indices, partitions


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the yeast promoter benchmark splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    split_dir = args.data_dir / "splits"
    metadata_dir = args.data_dir / "metadata"

    for directory in [raw_dir, split_dir, metadata_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    zip_reader = RemoteZipReader(ZENODO_ZIP_URL)
    joined_path = zip_reader.extract_member(
        JOINED_MEMBER,
        raw_dir / "means_trainable_joined.csv",
        force=args.force_download,
    )
    preds_path = zip_reader.extract_member(
        PREDS_MEMBER,
        raw_dir / "preds_joined_all.csv",
        force=args.force_download,
    )

    joined_df = normalize_joined_dataframe(joined_path)
    preds_df = normalize_preds_dataframe(preds_path)

    paper_metrics = compute_benchmark_metrics(
        targets=preds_df[["target_a", "target_b"]].to_numpy(),
        predictions=preds_df[["pred_a", "pred_b"]].to_numpy(),
        libraries=preds_df["library"].to_numpy(),
    )

    test_indices, _, partitions = compute_paper_partitions(len(joined_df))
    reconstructed_test_df = joined_df.iloc[test_indices].reset_index(drop=True)

    test_set_verified = set(reconstructed_test_df["seq"]) == set(preds_df["seq"])
    test_order_verified = reconstructed_test_df["seq"].tolist() == preds_df["seq"].tolist()
    if not test_set_verified:
        raise RuntimeError("Reconstructed test set did not match the released predictions artifact.")

    preds_df[["seq", "library", "target_a", "target_b"]].to_csv(
        split_dir / "paper_test.csv",
        index=False,
    )
    preds_df.to_csv(split_dir / "paper_test_with_release_preds.csv", index=False)

    for partition_idx, partition_indices in enumerate(partitions):
        partition_df = joined_df.iloc[partition_indices].reset_index(drop=True)
        partition_df.to_csv(
            split_dir / f"paper_valid_partition_{partition_idx}.csv",
            index=False,
        )

    split_metadata = {
        "seed": SPLIT_SEED,
        "test_fraction": TEST_FRACTION,
        "joined_rows": int(len(joined_df)),
        "paper_test_rows": int(len(preds_df)),
        "paper_valid_partition_sizes": [int(len(indices)) for indices in partitions],
        "paper_test_membership_verified": bool(test_set_verified),
        "paper_test_order_verified": bool(test_order_verified),
        "released_paper_metrics": paper_metrics,
    }

    with (metadata_dir / "paper_release_metrics.json").open("w") as output_file:
        json.dump(paper_metrics, output_file, indent=2)
    with (metadata_dir / "split_metadata.json").open("w") as output_file:
        json.dump(split_metadata, output_file, indent=2)

    print(json.dumps(split_metadata, indent=2))


if __name__ == "__main__":
    main()
