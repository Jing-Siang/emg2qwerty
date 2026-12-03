# Results: baseline vs TDS + BiLSTM

Subject 89335547, 40 epochs, greedy CTC decoding. Values are mean ± sample std over seeds when n > 1. Deletions/insertions use corrected columns (repo's DER/IER are swapped).

## Main comparison and ablations

| Model | Variant | Params | Seeds (n) | val CER | test CER |
|---|---|---|---|---|---|
| Baseline TDS | default | 5.29M | 2, 3, 1501 (3) | 22.93 ± 0.57 | 24.81 ± 0.20 |
| TDS + BiLSTM | default | 8.95M | 2, 3, 1501 (3) | 17.60 ± 0.09 | 18.61 ± 0.04 |
| TDS + BiLSTM | hidden 128 | 6.56M | 1501 (1) | 22.02 | 22.63 |
| TDS + BiLSTM | unidirectional | 6.82M | 1501 (1) | 100.00 | 100.00 |

## Test error breakdown (% of target characters)

| Model | Variant | Substitutions | Deletions | Insertions | Total CER |
|---|---|---|---|---|---|
| Baseline TDS | default | 16.15 ± 0.30 | 6.25 ± 0.37 | 2.41 ± 0.16 | 24.81 ± 0.20 |
| TDS + BiLSTM | default | 13.95 ± 0.29 | 2.43 ± 0.25 | 2.23 ± 0.04 | 18.61 ± 0.04 |
| TDS + BiLSTM | hidden 128 | 16.40 | 3.80 | 2.42 | 22.63 |
| TDS + BiLSTM | unidirectional | 0.00 | 100.00 | 0.00 | 100.00 |

## Per-run results

| Model | Variant | Seed | val CER | test CER | train CER (last epoch) | Log dir |
|---|---|---|---|---|---|---|
| Baseline TDS | default | 2 | 22.42 | 24.59 | 21.92 | `logs/2026-12-02/21-27-59` |
| Baseline TDS | default | 3 | 23.55 | 24.98 | 20.88 | `logs/2026-12-02/22-32-41` |
| Baseline TDS | default | 1501 | 22.82 | 24.85 | 22.09 | `logs/2026-11-23/02-20-58` |
| TDS + BiLSTM | default | 2 | 17.52 | 18.65 | 15.56 | `logs/2026-12-02/21-59-12` |
| TDS + BiLSTM | default | 3 | 17.59 | 18.61 | 15.39 | `logs/2026-12-02/23-03-11` |
| TDS + BiLSTM | default | 1501 | 17.70 | 18.56 | 14.94 | `logs/2026-11-23/06-07-03` |
| TDS + BiLSTM | hidden 128 | 1501 | 22.02 | 22.63 | 22.00 | `logs/2026-12-02/23-37-04` |
| TDS + BiLSTM | unidirectional | 1501 | 100.00 | 100.00 | 100.00 | `logs/2026-12-03/00-10-06` |
