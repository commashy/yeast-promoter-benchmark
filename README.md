# Yeast Promoter Benchmark

This directory scaffolds a strict benchmark around the data and released artifacts from:

- Kotopka & Smolke, *Model-driven generation of artificial yeast promoters* (2020)

It supports sequence models and embedding baselines for predicting yeast promoter activity from DNA sequence. The best model in this repo is a multiscale CNN with a residual transformer branch, correlation-loss regularization, and a 9-partition ensemble.

Final results are summarized in [`RESULTS.md`](RESULTS.md).

It supports these settings:

1. paper-style CNN
2. multi-scale CNN
3. multi-scale CNN plus transformer
4. multi-scale CNN plus residual attention
5. small transformer from scratch
6. residual-attention multi-scale CNN with correlation loss
7. `GENA-LM yeast` embeddings with either ridge or a small MLP head

## What is exact vs reconstructed

The paper does **not** release explicit `train.npy / valid.npy / test.npy` split files.

What *is* released:

- the cleaned joined dataset: `means_trainable_joined.csv`
- the released held-out test predictions: `preds_joined_all.csv`
- the released model weights

This scaffold uses:

- `preds_joined_all.csv` as the **authoritative exact test set**
- the paper’s published split code and seed (`2017`) to reconstruct the remaining validation partitions

So:

- test set: exact, from released predictions
- validation partitions: reconstructed from the released split recipe

## Released paper benchmark

Computed from the released `preds_joined_all.csv` artifact:

- `GPD` activity `R² = 0.798461`
- `ZEV` uninduced `R² = 0.841734`
- `ZEV` induced `R² = 0.786237`
- `ZEV` activation `R² = 0.814698`

The released test artifact contains:

- `67,919` `GPD` rows
- `32,305` `ZEV` rows
- `100,224` total rows

The full joined benchmark contains `1,002,246` rows.

These metrics are written to `data/metadata/paper_release_metrics.json` after running `prepare_data.py`.

## Files

- `prepare_data.py`
  Downloads the released joined CSV and released test predictions from Zenodo, reconstructs the split recipe, and writes benchmark split CSVs.
- `train_sequence_model.py`
  Trains the paper-style CNN, the multi-scale CNN, the multi-scale transformer, the residual-attention CNN, or the small transformer on sequence input.
- `ensemble_sequence_predictions.py`
  Averages prediction files from multiple sequence-model runs and scores the resulting ensemble on the exact held-out test set.
- `extract_gena_embeddings.py`
  Extracts mean-pooled `GENA-LM yeast` embeddings for `train`, `valid`, or `test`.
- `train_embedding_model.py`
  Trains ridge or a small MLP on extracted embeddings.

## Install

```bash
cd yeast_promoter_benchmark
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If your local `torch` install is missing CUDA/NCCL libraries, install a matching
CPU-only or CUDA-specific PyTorch wheel first from [pytorch.org](https://pytorch.org/).

## 1. Prepare the exact benchmark data

```bash
python prepare_data.py --data-dir data
```

This writes:

- `data/raw/means_trainable_joined.csv`
- `data/raw/preds_joined_all.csv`
- `data/splits/paper_test.csv`
- `data/splits/paper_test_with_release_preds.csv`
- `data/splits/paper_valid_partition_0.csv ... paper_valid_partition_9.csv`
- `data/metadata/paper_release_metrics.json`
- `data/metadata/split_metadata.json`

Partition note:

- partitions `0..8` are the main CV-sized partitions
- partition `9` is the tiny leftover partition from the paper’s recursive split code (`6` rows)

If you later want to approximate the paper’s 9-model ensemble, use validation partitions `0..8`.

## 2. Train the paper-style CNN

Recommended run:

```bash
python train_sequence_model.py \
  --data-dir data \
  --output-dir runs/paper_cnn_v0 \
  --model paper_cnn \
  --valid-partition 0 \
  --batch-size 128 \
  --lr 1e-5 \
  --max-epochs 100 \
  --patience 5
```

## 3. Train the multi-scale CNN

Recommended first run:

```bash
python train_sequence_model.py \
  --data-dir data \
  --output-dir runs/multiscale_cnn_v0 \
  --model multiscale_cnn \
  --valid-partition 0 \
  --batch-size 256 \
  --lr 3e-4 \
  --max-epochs 40 \
  --patience 6 \
  --channels 192 \
  --hidden-dim 256 \
  --cnn-num-blocks 5 \
  --kernel-sizes 5,9,15,21
```

## 4. Train the multi-scale transformer

Recommended first run:

```bash
python train_sequence_model.py \
  --data-dir data \
  --output-dir runs/multiscale_transformer_v0 \
  --model multiscale_transformer \
  --valid-partition 0 \
  --batch-size 128 \
  --lr 3e-4 \
  --max-epochs 40 \
  --patience 10 \
  --channels 192 \
  --hidden-dim 256 \
  --cnn-num-blocks 3 \
  --kernel-sizes 5,9,15,21 \
  --d-model 256 \
  --nhead 8 \
  --num-layers 6 \
  --dim-feedforward 1024 \
  --transformer-pool-length 64
```

This model keeps the multi-scale CNN motif extractor, downsamples its feature map to `64` tokens, then applies a `6`-layer transformer.

## 5. Train the residual-attention multi-scale CNN

Recommended first run:

```bash
python train_sequence_model.py \
  --data-dir data \
  --output-dir runs/multiscale_residual_attention_v0 \
  --model multiscale_residual_attention \
  --valid-partition 0 \
  --batch-size 256 \
  --lr 3e-4 \
  --max-epochs 40 \
  --patience 15 \
  --channels 192 \
  --hidden-dim 256 \
  --cnn-num-blocks 5 \
  --kernel-sizes 5,9,15,21 \
  --d-model 192 \
  --nhead 8 \
  --num-layers 2 \
  --dim-feedforward 512 \
  --transformer-pool-length 128 \
  --residual-delta-scale 0.1
```

This model keeps the pure multi-scale CNN prediction head and adds a small attention branch as a residual correction.

## 6. Train residual attention with correlation loss

Recommended first correlation-loss run:

```bash
python train_sequence_model.py \
  --data-dir data \
  --output-dir runs/multiscale_residual_attention_corr_v0 \
  --model multiscale_residual_attention \
  --valid-partition 0 \
  --batch-size 256 \
  --lr 3e-4 \
  --max-epochs 40 \
  --patience 15 \
  --channels 192 \
  --hidden-dim 256 \
  --cnn-num-blocks 5 \
  --kernel-sizes 5,9,15,21 \
  --objective standard \
  --correlation-loss-weight 0.01
```

This keeps the original Huber regression objective and adds a small batch-wise correlation regularizer over the reported benchmark tasks.

To train the final 9-partition ensemble:

```bash
for vp in $(seq 0 8); do
  python train_sequence_model.py \
    --data-dir data \
    --output-dir "runs/multiscale_residual_attention_corr_vp${vp}" \
    --model multiscale_residual_attention \
    --library all \
    --valid-partition "$vp" \
    --batch-size 256 \
    --max-epochs 40 \
    --patience 15 \
    --lr 3e-4 \
    --weight-decay 1e-4 \
    --loss huber \
    --objective standard \
    --correlation-loss-weight 0.01 \
    --log-every 20 \
    --device cuda
done

python ensemble_sequence_predictions.py \
  --run-glob "runs/multiscale_residual_attention_corr_vp*" \
  --output-dir runs/multiscale_residual_attention_corr_full_ensemble \
  --paper-metrics-path data/metadata/paper_release_metrics.json
```

## 7. Train the small transformer

Recommended run:

```bash
python train_sequence_model.py \
  --data-dir data \
  --output-dir runs/small_transformer_v0 \
  --model small_transformer \
  --valid-partition 0 \
  --batch-size 128 \
  --lr 3e-4 \
  --max-epochs 40 \
  --patience 5 \
  --d-model 128 \
  --nhead 8 \
  --num-layers 4 \
  --dim-feedforward 256
```

## 8. Ensemble the multi-scale CNN across partitions `0..8`

To better match the paper's ensemble setting, train one run per validation partition:

```bash
for vp in $(seq 0 8); do
  python train_sequence_model.py \
    --data-dir data \
    --output-dir "runs/multiscale_cnn_vp${vp}" \
    --model multiscale_cnn \
    --valid-partition "$vp" \
    --batch-size 256 \
    --lr 3e-4 \
    --max-epochs 40 \
    --patience 15 \
    --channels 192 \
    --hidden-dim 256 \
    --cnn-num-blocks 5 \
    --kernel-sizes 5,9,15,21
done
```

Then average the exact held-out test predictions:

```bash
python ensemble_sequence_predictions.py \
  --run-glob "runs/multiscale_cnn_vp*" \
  --output-dir runs/multiscale_cnn_ensemble
```

This writes:

- `runs/multiscale_cnn_ensemble/ensemble_summary.json`
- `runs/multiscale_cnn_ensemble/ensemble_test_predictions.csv`
- `runs/multiscale_cnn_ensemble/ensemble.log`
- `runs/multiscale_cnn_ensemble/metrics.jsonl`

Use only partitions `0..8` for this ensemble. Partition `9` is the tiny leftover split and should be excluded.

## 9. Extract `GENA-LM yeast` embeddings

Train:

```bash
python extract_gena_embeddings.py \
  --data-dir data \
  --output-dir embeddings \
  --subset train \
  --valid-partition 0 \
  --batch-size 64
```

Valid:

```bash
python extract_gena_embeddings.py \
  --data-dir data \
  --output-dir embeddings \
  --subset valid \
  --valid-partition 0 \
  --batch-size 64
```

Test:

```bash
python extract_gena_embeddings.py \
  --data-dir data \
  --output-dir embeddings \
  --subset test \
  --valid-partition 0 \
  --batch-size 64
```

## 10. Train ridge on the embeddings

```bash
python train_embedding_model.py \
  --data-dir data \
  --embedding-dir embeddings \
  --output-dir runs/gena_ridge_v0 \
  --model ridge \
  --valid-partition 0 \
  --alpha-grid 0.01,0.1,1.0,10.0
```

## 11. Train a small MLP on the embeddings

```bash
python train_embedding_model.py \
  --data-dir data \
  --embedding-dir embeddings \
  --output-dir runs/gena_mlp_v0 \
  --model mlp \
  --valid-partition 0 \
  --batch-size 2048 \
  --lr 1e-3 \
  --max-epochs 50 \
  --patience 5
```

## Outputs

Each training run writes:

- `run_summary.json`
- `valid_predictions.csv`
- `test_predictions.csv`

Sequence-model runs also write:

- `best_model.pt`
- `train.log`
- `metrics.jsonl`
- `train_history.json`

Embedding-MLP runs also write:

- `best_model.pt`
- `train.log`
- `metrics.jsonl`
- `train_history.json`

Ridge runs also write:

- `train.log`
- `metrics.jsonl`

## Metric convention

All scripts report the paper’s task metrics:

- `gpd_strength_r2`
- `zev_uninduced_r2`
- `zev_induced_r2`
- `zev_activation_r2`

The early-stopping / model-selection score is the mean of the available task `R²` values on the validation split.

## Practical note

For now, the simplest strict benchmark is:

- use the exact released test set
- use validation partition `0`
- compare your `run_summary.json` test metrics against `data/metadata/paper_release_metrics.json`

If you later want to mimic the paper’s ensemble more closely, repeat each model over validation partitions `0..8` and average the test predictions.

## Progress logging

The training scripts now log to both stdout and files under the run directory.

- Human-readable log: `train.log`
- Structured event log: `metrics.jsonl`

Example:

```bash
tail -f runs/small_transformer_v0/train.log
```

The main progress flags are:

- `--log-every 50` for periodic batch logging
- `--disable-tqdm` if you prefer plain log lines without progress bars
