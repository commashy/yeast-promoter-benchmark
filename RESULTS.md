# Final Results

All numbers below are computed on the exact held-out paper test set reconstructed from the released `preds_joined_all.csv` artifact.

The selection score is the mean of:

- `GPD` strength R2
- `ZEV` uninduced R2
- `ZEV` induced R2
- `ZEV` activation R2

## Main Ablation

| Model | Run | Members | Selection | Gap vs paper | GPD R2 | ZEV unind R2 | ZEV ind R2 | ZEV activation R2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original CNN reimplementation | `paper_cnn_v0` | 1 | 0.6275 | -0.1828 | 0.6199 | 0.6648 | 0.6106 | 0.6148 |
| Multiscale CNN | `multiscale_cnn_v0` | 1 | 0.7862 | -0.0240 | 0.7748 | 0.8225 | 0.7738 | 0.7739 |
| Multiscale CNN + residual transformer | `multiscale_residual_attention_v0` | 1 | 0.7993 | -0.0110 | 0.7744 | 0.8384 | 0.7795 | 0.8049 |
| Multiscale CNN + residual transformer + correlation loss | `multiscale_residual_attention_corr_v0` | 1 | 0.8097 | -0.0006 | 0.7950 | 0.8455 | 0.7797 | 0.8186 |
| Full partition ensemble of correlation-loss residual transformer | `multiscale_residual_attention_corr_full_ensemble` | 9 | **0.8345** | **+0.0242** | **0.8255** | **0.8674** | **0.8033** | **0.8419** |

Paper released benchmark selection score: **0.8103**.

## Other Architectures

| Model / Method | Run | Type | Members | Selection | Gap vs paper |
|---|---|---|---:|---:|---:|
| GENA-LM embeddings + Ridge | `gena_ridge_v0` | frozen genomic LM embeddings | 1 | -0.6797 | -1.4900 |
| GENA-LM embeddings + MLP | `gena_mlp_v0` | frozen genomic LM embeddings | 1 | 0.0995 | -0.7108 |
| Small transformer from scratch | `small_transformer_v0` | sequence transformer | 1 | 0.4740 | -0.3362 |
| Original CNN reimplementation | `paper_cnn_v0` | CNN | 1 | 0.6275 | -0.1828 |
| Multiscale CNN + full transformer | `multiscale_transformer_v0` | CNN + 6-layer transformer | 1 | 0.7531 | -0.0572 |
| Paper released ensemble | paper benchmark | CNN ensemble | - | 0.8103 | 0.0000 |
| Our final model | `multiscale_residual_attention_corr_full_ensemble` | multiscale CNN + residual transformer + correlation-loss ensemble | 9 | **0.8345** | **+0.0242** |

## Takeaway

The strongest result came from preserving CNN motif bias, adding a small residual transformer branch as a correction path, and averaging the correlation-loss model across validation partitions. Frozen genomic foundation model embeddings and a small transformer trained from scratch were not competitive on this benchmark.
