# Results: baseline vs TDS + BiLSTM

Subject 89335547, greedy CTC decoding. Values are mean ± sample std over seeds when n > 1. Error types are edits that turn the prediction into the target (emg2qwerty definition): deletion = spurious character removed, insertion = missed character added. "Starts learning" = first epoch with val CER < 99% (before that the model outputs only blanks).

## Main comparison (40 epochs)

| Model | Params | Seeds (n) | val CER | test CER | Starts learning (epoch) |
|---|---|---|---|---|---|
| TDS (baseline) | 5.29M | 2, 3, 1501 (3) | 22.93 ± 0.57 | 24.81 ± 0.20 | 11, 10, 10 |
| TDS + BiLSTM (256/dir.) | 8.95M | 2, 3, 1501 (3) | 17.60 ± 0.09 | 18.61 ± 0.04 | 18, 19, 18 |

## Test error breakdown (40 epochs, % of target characters)

| Model | Substitutions | Deletions | Insertions | Total CER |
|---|---|---|---|---|
| TDS (baseline) | 16.15 ± 0.30 | 2.41 ± 0.16 | 6.25 ± 0.37 | 24.81 ± 0.20 |
| TDS + BiLSTM (256/dir.) | 13.95 ± 0.29 | 2.23 ± 0.04 | 2.43 ± 0.25 | 18.61 ± 0.04 |

## Ablations at 40 epochs (optimization-limited, see notes)

| Model | Params | n | val CER | test CER | Subs | Dels | Ins | Starts learning (epoch) |
|---|---|---|---|---|---|---|---|---|
| TDS + BiLSTM, 128/dir. | 6.56M | 1 | 22.02 | 22.63 | 16.40 | 2.42 | 3.80 | 24 |
| TDS + LSTM, forward-only | 6.82M | 1 | 100.00 | 100.00 | 0.00 | 0.00 | 100.00 | never |

## Ablations at 80 epochs

| Model | Params | n | val CER | test CER | Subs | Dels | Ins | Starts learning (epoch) |
|---|---|---|---|---|---|---|---|---|
| TDS (baseline) | 5.29M | 1 | 18.74 | 21.31 | 14.59 | 2.33 | 4.39 | 11 |
| TDS + BiLSTM (256/dir.) | 8.95M | 1 | 15.71 | 15.78 | 12.04 | 1.88 | 1.86 | 17 |
| TDS + BiLSTM, 128/dir. | 6.56M | 1 | 16.11 | 17.31 | 13.36 | 2.03 | 1.92 | 23 |
| TDS + LSTM, forward-only | 6.82M | 1 | 26.94 | 27.47 | 21.07 | 2.72 | 3.67 | 51 |

## Per-run results

| Model | Epochs | Seed | val CER | test CER | train CER (last epoch) | Starts learning | Log dir |
|---|---|---|---|---|---|---|---|
| TDS (baseline) | 40 | 2 | 22.42 | 24.59 | 21.92 | 10 | `logs/2026-12-02/21-27-59` |
| TDS (baseline) | 40 | 3 | 23.55 | 24.98 | 20.88 | 10 | `logs/2026-12-02/22-32-41` |
| TDS (baseline) | 40 | 1501 | 22.82 | 24.85 | 22.09 | 11 | `logs/2026-11-23/02-20-58` |
| TDS + BiLSTM (256/dir.) | 40 | 2 | 17.52 | 18.65 | 15.56 | 19 | `logs/2026-12-02/21-59-12` |
| TDS + BiLSTM (256/dir.) | 40 | 3 | 17.59 | 18.61 | 15.39 | 18 | `logs/2026-12-02/23-03-11` |
| TDS + BiLSTM (256/dir.) | 40 | 1501 | 17.70 | 18.56 | 14.94 | 18 | `logs/2026-11-23/06-07-03` |
| TDS + BiLSTM, 128/dir. | 40 | 1501 | 22.02 | 22.63 | 22.00 | 24 | `logs/2026-12-02/23-37-04` |
| TDS + LSTM, forward-only | 40 | 1501 | 100.00 | 100.00 | 100.00 | never | `logs/2026-12-03/00-10-06` |
| TDS (baseline) | 80 | 1501 | 18.74 | 21.31 | 5.11 | 11 | `logs/2026-12-03/04-45-35` |
| TDS + BiLSTM (256/dir.) | 80 | 1501 | 15.71 | 15.78 | 4.87 | 17 | `logs/2026-12-03/01-30-50` |
| TDS + BiLSTM, 128/dir. | 80 | 1501 | 16.11 | 17.31 | 5.86 | 23 | `logs/2026-12-03/02-37-11` |
| TDS + LSTM, forward-only | 80 | 1501 | 26.94 | 27.47 | 28.20 | 51 | `logs/2026-12-03/03-42-51` |
