# TDS conv + BiLSTM hybrid — project notes

Running log of what was done for the CNN+RNN hybrid part of the C147/C247 final
project, why it was done, and the results. Organized so each part maps onto a
report section (see section 8).

- Auto-generated tables: `results/summary.md` (Markdown), `results/runs.csv`,
  `results/hybrid_results.tex` (LaTeX macros + tables).
- Figure: `results/val_cer_curves.{png,pdf}`.
- Regenerate all of them with `python scripts/summarize_hybrid_runs.py`.

---

## 1. Goal and research question

- **Role in the group:** of the 4 group members, I own the **CNN+RNN hybrid**: the
  baseline TDS convolutional encoder followed by a bidirectional LSTM. It also
  covers the handout's requirement of at least one recurrent architecture.
- **Research question:** the baseline TDS encoder only sees the past 1 s of
  signal. Does adding a recurrent layer that sees the whole window reduce CER,
  and if so, which kinds of errors does it fix?
- **Hypothesis (stated before the runs):** sEMG typing has two time scales.
  - *Local* (~50–300 ms): the muscle burst of a single keystroke. Convolutions are
    good at this.
  - *Long-range* (0.5–4 s): typing rhythm, which hand is active, overlapping
    keystrokes during fast typing. An LSTM's memory, run in both directions, can
    carry context across the whole window.

  Letting the conv blocks extract local features and the BiLSTM model context
  should beat either part alone. This is the same design that conv+RNN CTC speech
  recognizers use, e.g. DeepSpeech 2.

## 2. Experimental setup (shared protocol)

| Item | Value | Why |
|---|---|---|
| Data | Subject 89335547, splits from `config/user/single_user.yaml` | Required by the handout |
| Model selection | Lowest val CER (checkpoint saved after each epoch's validation); test evaluated once on that checkpoint | Handout: val for selection, test for final evaluation |
| Epochs | `trainer.max_epochs=40` (config default is 150) | Matches the handout's reference setting; shared with the group |
| Seeds | 1501 (default), 2, 3; report mean ± sample std | Shows that gaps are larger than seed-to-seed noise; shared with the group |
| Optimizer | Adam, lr 1e-3, batch 32; **linear warm-up** from 1e-8 to 1e-3 over the first 10 epochs, then cosine decay to 1e-6 at `max_epochs` (repo default) | Unchanged, so only the architecture differs |
| Input features | Log-spectrogram (n_fft 64, hop 16 → 125 frames/s, 33 bins × 32 channels), augmentations: band rotation, temporal jitter, SpecAugment | Unchanged from the baseline |
| Windows | Train/val: 4 s windows plus 0.9 s past and 0.1 s future padding (5 s ≈ 625 frames). Test: each whole session at once, batch size 1 | Repo default |
| Decoding | Greedy CTC | Repo default |
| Hardware | GCP VM, 1× NVIDIA L4 (24 GB) | One 40-epoch run takes about 31–34 min |

**Error-type definition (we follow the project's):** `emg2qwerty/metrics.py` calls
`Levenshtein.editops(prediction, target)`, so error types count the edits needed
to turn the **prediction into the target**:
- **Deletion (DER)** = remove a spurious character the model predicted (extra keystroke).
- **Insertion (IER)** = add a character the model missed (missed keystroke).
- **Substitution (SER)** = replace a wrong character.

Checked with constructed examples: predicting `helo` for `hello` (a missed key)
gives IER = 20; `helllo` (an extra key) gives DER = 20. This is the opposite of
the usual speech-recognition convention (which counts edits from the reference),
so the report states the definition explicitly. **Missed keystrokes = insertions.**
(Earlier versions of these notes used the speech-recognition convention; changed
on 2026-12-05.)

## 3. Model

```
log-spectrogram → SpectrogramNorm → rotation-invariant MLP (per band) → 4× TDS conv blocks → 2-layer BiLSTM → Linear → log-softmax → CTC
                                    (front end, shared with baseline)   (CNN; past 1 s)        (RNN; whole input, both directions)
```

- **Front end and TDS blocks:** identical to the baseline (`block_channels
  [24,24,24,24]`, `kernel_width 32`, 768 features).
- **BiLSTM:** 2 layers, 256 hidden units per direction (512 outputs), dropout 0.2.
- **Size:** baseline 5.29M parameters; hybrid 8.95M.
- **How much time each model can see:**

  | Model | Context for each output frame | Sees the future? |
  |---|---|---|
  | Baseline TDS | Past 125 frames = **1 s** (4 × 31 + 1). Conv outputs are aligned to the *last* frame of their receptive field (`x + inputs[-T_out:]` in `modules.py`), so the model is causal | No |
  | Hybrid (BiLSTM) | The whole input: ~4 s windows in train/val, the full session at test | Yes |
  | Hybrid, forward-only | Everything from the start of the input up to now | No |

  CTC lets a causal model emit a character a few frames after the keystroke, so
  it can partly "wait" for evidence; the baseline still can't look back more than
  1 s.
- **Implementation:**
  - `BiLSTMEncoder` in `emg2qwerty/modules.py`: uses packed sequences so the
    padding in validation batches doesn't reach the backward direction. Checked:
    a padded batch gives the same outputs as running each window alone.
  - `TDSConvBiLSTMCTCModule` in `emg2qwerty/lightning.py`: subclasses the
    baseline and reuses its CTC loss, decoding and metrics.
  - `config/model/tds_bilstm_ctc.yaml`. Code is on branch `tds-bilstm`.
- **Run command:**
  ```bash
  python -m emg2qwerty.train user=single_user model=tds_bilstm_ctc \
    trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 seed=N [module.X=...]
  ```
  The full batch of runs is in `scripts/run_hybrid_batch.sh`.

## 4. Results

### 4.1 Main comparison: 40 epochs, 3 seeds (final)

| Model | Params | val CER | test CER | train CER (last epoch) |
|---|---|---|---|---|
| Baseline TDS | 5.29M | 22.93 ± 0.57 | 24.81 ± 0.20 | 21.63 |
| **TDS + BiLSTM** | 8.95M | **17.60 ± 0.09** | **18.61 ± 0.04** | 15.30 |

That is −6.2 test CER, or **25% fewer errors** relative to the baseline. The
seed-to-seed std is ≤ 0.6, so the gap is many times larger than the noise.

Per-run values and log directories are in `results/summary.md`.

### 4.2 Test error breakdown, 3 seeds (project definition)

| | Baseline | Hybrid | Relative change |
|---|---|---|---|
| Substitutions | 16.15 ± 0.30 | 13.95 ± 0.29 | −14% |
| **Insertions** (missed keys) | 6.25 ± 0.37 | 2.43 ± 0.25 | **−61%** |
| Deletions (extra keys) | 2.41 ± 0.16 | 2.23 ± 0.04 | −7% |

### 4.3 Training curves: when each model stops predicting only blanks

Val CER is exactly 100% while the model outputs only blanks, a normal early
phase of CTC training. Epochs are counted from 1.

| Run | First epoch with val CER < 99% | val CER at epoch 10 / 20 / 30 / 40 |
|---|---|---|
| Baseline, seeds 1501 / 2 / 3 | 11 / 10 / 10 | ~97 / ~37 / ~26 / ~23 |
| Hybrid 256, seeds 1501 / 2 / 3 | 18 / 19 / 18 | 100 / 61–87 / 20–23 / ~17.6 |
| Hybrid, hidden 128 (seed 1501) | 24 | 100 / 99.9 / 29.9 / 22.0 |
| Hybrid, forward-only (seed 1501) | never | 100 / 100 / 100 / 100 (val loss still falling: 3.41 → 2.53) |

The figure `results/val_cer_curves.pdf` shows baseline vs hybrid (mean ± std over
3 seeds).

### 4.4 Ablations at 40 epochs, 1 seed: **not usable as capacity / context tests**

| Variant | Params | val CER | test CER | Note |
|---|---|---|---|---|
| Hybrid, hidden 128 | 6.56M | 22.02 | 22.63 | Learned only during epochs 24–40; best checkpoint = last epoch (still improving) |
| Hybrid, forward-only | 6.82M | 100 | 100 | Never left the blank-only phase |

Both runs spent most of their 40-epoch budget in the blank-only phase. Their
final CERs therefore reflect *how late they started learning*, not their
capacity or the value of future context. See section 6 for the explanation.
The fix was to rerun every variant with an 80-epoch budget (section 4.5).

### 4.5 Ablations at 80 epochs, seed 1501 (final)

All four models were retrained with `trainer.max_epochs=80`, because the
learning-rate schedule stretches to `max_epochs`. That makes these numbers
comparable with each other but **not** with the 40-epoch table. Script:
`scripts/run_ablation80_batch.sh`. Figure: `results/ablation80_curves.pdf`.

| Model | Params | val CER | test CER | Subs | Dels (extra) | Ins (missed) | Starts learning | train CER (last epoch) |
|---|---|---|---|---|---|---|---|---|
| Baseline TDS | 5.29M | 18.74 | 21.31 | 14.59 | 2.33 | 4.39 | 11 | 5.1 |
| **Hybrid 256** | 8.95M | **15.71** | **15.78** | 12.04 | 1.88 | 1.86 | 17 | 4.9 |
| Hybrid 128 | 6.56M | 16.11 | 17.31 | 13.36 | 2.03 | 1.92 | 23 | 5.9 |
| Forward-only (256) | 6.82M | 26.94 | 27.47 | 21.07 | 2.72 | 3.67 | **51** | 28.2 |

What the 80-epoch runs show:
- **The gain suggests recurrence matters, not only size.** Hidden 128 has only
  1.27M (24%) more parameters than the baseline, yet it cuts test CER from 21.3
  to 17.3. That is 72% of the full hybrid's improvement (21.3 → 15.8). Its
  insertions (missed keys, 1.92) are almost as low as the full hybrid's (1.86).
  Single seed, and no size-matched baseline.
- **The hybrid's advantage survives a longer budget.** Test CER 15.8 vs 21.3,
  i.e. 26% fewer errors, the same relative gain as at 40 epochs (25%). Both
  models improve with more epochs.
- **Forward-only is still optimization-limited.** It started learning only at
  epoch 51, when the learning rate had already decayed a lot. It ended at 27.5,
  worse than the baseline, and had flattened out (val 27.3 at epochs 75 and 80)
  because the learning rate was near zero. So we **cannot** measure the value of
  future context from this run. What it shows is that removing the backward
  direction makes training much harder: it starts learning 34 epochs later than
  the bidirectional model.
- **With 80 epochs all models overfit strongly:** train CER ≈ 5 vs val ≈ 16–19
  (except forward-only). The hybrid still generalizes best.
- **Caveat:** single seed. At 40 epochs, seed std was ≤ 0.6 CER, so the 1.5-CER
  gap between hidden 128 and hidden 256 is suggestive but not conclusive.

## 5. Observations and interpretation (for Results and Discussion)

1. **The hybrid clearly beats the baseline**: −5.3 val CER and −6.2 test CER over
   3 seeds, with std ≤ 0.6.
2. **Most of the gain comes from fewer missed keystrokes.** Insertions −61%,
   substitutions only −14%.
   - *Interpretation:* with a 1 s past-only view, the conv encoder merges or drops
     keystrokes that come close together. The BiLSTM uses the whole window in both
     directions (rhythm, activity after the key press) to decide *how many*
     keystrokes happened.
   - The remaining errors are mostly substitutions (wrong, usually nearby key).
     Telling keys apart depends on fine spatial and spectral detail in the signal,
     which more temporal context doesn't provide. So the next bottleneck is the
     input representation (channels, preprocessing) or decoding with a language
     model, not the temporal model. This links to the teammates' directions.
3. **Full-session test: no sign of a problem, but only indirect evidence.** The
   LSTM trains on ~5 s windows but is tested on whole sessions lasting minutes.
   The test−val gap is 1.0 for the hybrid and 1.9 for the baseline. Val and test
   are different sessions, so the gap also reflects session difficulty. Direct
   check (not done yet): decode the test sessions in windows and compare.
4. **At 40 epochs neither model has converged.** Baseline train vs val CER:
   21.6 vs 22.9; hybrid: 15.3 vs 17.6. At 80 epochs the baseline reaches train
   5.1 vs val 18.7, so its limitation is generalization, not capacity (val still
   improved 22.9 → 18.7, so not classic overtraining). Further gains are more
   likely from regularization or more data than from a bigger model.
5. **The hybrid starts learning later** (epoch ~18 vs ~10) but improves faster
   afterwards. It passes the baseline around epoch 23, and it was still improving
   at epoch 40 while the baseline had leveled off. So the 40-epoch budget, if
   anything, works against the hybrid.
6. **The gain suggests recurrence matters, not only parameter count** (80-epoch
   ablation, 4.5; single seed, and no size-matched TDS baseline yet). The
   hidden-128 hybrid gets 72% of the improvement with only 24% more parameters
   than the baseline, and nearly all of the reduction in missed keystrokes.
7. **The advantage holds with a longer budget:** −26% test CER at 80 epochs vs
   −25% at 40.
8. **The backward direction matters for trainability.** Forward-only starts
   learning at epoch 51 (vs 17 for bidirectional) and ends worse than the
   baseline. Because it was still optimization-limited, this doesn't measure the
   value of future *information*. That remains an open question: answering it
   would need a fix for the slow start, e.g. a skip connection around the LSTM.
   This is also the real-time trade-off: a causal (deployable) decoder would need
   that fix.

## 6. Why smaller / forward-only LSTMs start learning later (hypothesis, supported at 80 epochs)

- **CTC's blank-only phase:** predicting blank for every frame is the cheapest
  way to lower the loss early. To leave that phase, the classifier needs input
  features that already carry some keystroke information.
- **The LSTM sits between the conv features and the classifier, with no skip
  connection.** A freshly initialized LSTM scrambles its input, and gradients have
  to pass back through its gates. It first has to learn to pass information
  through, which costs epochs: hybrid ~18 vs baseline ~10. The baseline leaves the
  blank phase right when the warm-up ends (epoch 10).
- **The delay grows as the LSTM gets narrower or loses its backward direction:**

  | LSTM | Output size | Starts learning at (40 ep / 80 ep budget) |
  |---|---|---|
  | none (baseline) | — | 10–11 / 11 |
  | Bidirectional, 256 per direction | 512 | 18–19 / 17 |
  | Bidirectional, 128 per direction | 256 | 24 / 23 |
  | Forward-only, 256 | 256 | never / 51 |

  The order is the same under both budgets, so it is a property of the model, not
  of a particular run.

  Wider layers are generally easier to optimize, and a forward-only LSTM must
  carry information over many steps in its memory instead of getting it from a
  short backward path.
- **It is an optimization problem, not missing information:** the forward-only
  hybrid sees strictly more past context than the baseline, which starts learning
  at epoch 10.
- **Why "too little time":** after the warm-up, the learning rate follows a cosine
  curve down to ~0 (1e-6) at epoch 40. A model that starts learning at epoch 24 has only
  16 epochs left, at an already shrinking learning rate.
- **Evidence from 80 epochs:** with enough time, hidden 128 reaches 17.3 test CER
  (vs 22.6 at 40 epochs), so its 40-epoch result was indeed limited by its late
  start. Forward-only starts at 51 and is still held back.
- **Not yet tested:** a short warm-up, or a skip connection around the LSTM (the
  classifier sees LSTM output + TDS features), which should start learning about
  as early as the baseline. Good "future work" items for the report.

## 7. Plan / status

| Step | Status |
|---|---|
| Baseline + hybrid, 3 seeds, 40 epochs | ✅ done (section 4.1) |
| Ablations (hidden 128, forward-only), 40 epochs | ✅ ran, optimization-limited (section 4.4) |
| Ablations at 80 epochs (baseline, hybrid 256, hidden 128, forward-only) | ✅ done (section 4.5) |
| Report sections (`report/`) | ✅ written; upload to Overleaf and edit |
| Push code, notes, results, report to `tds-bilstm` | ✅ |
| Merge all branches to `main`, assemble the report | Dec 6–7 |

## 8. Report outline (NeurIPS 2024 template, ≤ 7 pages; `\usepackage[final]{neurips_2024}`)

- **Abstract:** CNN+RNN hybrid; −25% test CER relative to the baseline (3 seeds);
  the gain comes mainly from fewer missed keystrokes.
- **Introduction:** motivate the two-time-scale question (section 1). Don't
  re-explain sEMG decoding. End with bullet-point findings.
- **Methods:** architecture diagram; the context table in section 3; the shared
  protocol; the packed-sequence detail; the metric-column note.
- **Results:** main table (4.1), error breakdown (4.2), val CER figure, ablation
  table with 40 and 80 epochs (4.4–4.5), ablation curves figure.
- **Discussion:** observations 2–8; training dynamics (section 6); bidirectional
  vs real-time; substitutions as the next bottleneck.
- Ready-made LaTeX for all of this is in `report/` (see `report/README.md`).
- **Contribution statement:** I designed, implemented and ran the hybrid and its
  ablations, and the shared baseline seeds (adjust for the group).
- **AI usage statement (required):** Claude Code (Anthropic) was used to help
  implement the BiLSTM encoder and hybrid module, run and monitor experiments,
  analyze logs, draft notes and report text. All design decisions, runs and
  results were checked by me. Adjust to match what actually happened.
- **References:** Graves et al. 2006 (CTC); Sivakumar et al. 2024
  (emg2qwerty); Hannun et al. 2019 (TDS); Hochreiter & Schmidhuber 1997 (LSTM);
  Schuster & Paliwal 1997 (bidirectional RNNs); Amodei et al. 2016 (DeepSpeech 2);
  Park et al. 2019 (SpecAugment).

## 9. Changelog

- **2026-11-23:** baseline run (seed 1501). Implemented the hybrid; smoke test
  passed (shapes, padding invariance, end-to-end run); full hybrid run (seed
  1501).
- **2026-12-02:** pushed the code to branch `tds-bilstm`. Agreed the shared
  protocol with the team (seeds 1501/2/3, 40 epochs). Started the batch
  (`scripts/run_hybrid_batch.sh`): baseline and hybrid seeds 2 and 3, plus the
  hidden-128 and forward-only ablations.
- **2026-12-03:** batch finished (all 6 runs exited cleanly). Main results final
  (section 4.1). Both ablations spent most of the budget in CTC's blank-only phase,
  so they were diagnosed as optimization-limited (sections 4.4 and 6).
  Reran all four variants at 80 epochs (`scripts/run_ablation80_batch.sh`, all
  exited cleanly). Result: the gain comes from recurrence, not size; forward-only
  is still optimization-limited (section 4.5). Wrote the report sections in
  `report/`.
- **2026-12-05:** softened overstated claims (recurrence vs size, full-session
  test, generalization). Switched error types to the project's own definition
  (edits from prediction to target: missed keystrokes = insertions, extra
  keystrokes = deletions); tables, report and notes updated.
