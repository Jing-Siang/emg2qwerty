#!/usr/bin/env bash
# 80-epoch ablations for the TDS+BiLSTM study (see notes/tds_bilstm_notes.md, sections 6-7).
# At 40 epochs the hidden-128 and forward-only LSTMs spent most of the budget in
# CTC's blank-only phase, so all variants are rerun with a longer, shared budget.
# Seed 1501 (default); one run is ~65 min on an L4.
#
# Usage: bash scripts/run_ablation80_batch.sh [--shutdown-after MINUTES]

set -u
cd "$(dirname "$0")/.."

SHUTDOWN_AFTER=""
if [[ "${1:-}" == "--shutdown-after" ]]; then SHUTDOWN_AFTER="$2"; fi

mkdir -p run_logs
COMMON="user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=80"
LOG=run_logs/batch80.log

run() {
  local name="$1"; shift
  echo "=== [$(date '+%F %T')] START $name: $*" | tee -a $LOG
  python -m emg2qwerty.train $COMMON "$@" > "run_logs/$name.log" 2>&1
  echo "=== [$(date '+%F %T')] END   $name (exit $?)" | tee -a $LOG
}

run e80_hybrid        model=tds_bilstm_ctc
run e80_hybrid_h128   model=tds_bilstm_ctc module.lstm_hidden_size=128
run e80_hybrid_unidir model=tds_bilstm_ctc module.bidirectional=false
run e80_baseline      # optional reference: does the gap survive a longer budget?

echo "=== [$(date '+%F %T')] BATCH DONE" | tee -a $LOG

if [[ -n "$SHUTDOWN_AFTER" ]]; then
  sudo shutdown -h "+$SHUTDOWN_AFTER"
fi
