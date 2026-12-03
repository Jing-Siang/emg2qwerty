#!/usr/bin/env bash
# Batch of runs for the TDS+BiLSTM hybrid study (see notes/tds_bilstm_notes.md, section 6).
# Runs sequentially on one GPU; each run is ~35 min on an L4.
#
# Usage: bash scripts/run_hybrid_batch.sh [--shutdown-after MINUTES]
#   --shutdown-after N  schedule a VM shutdown N minutes after the batch ends
#                       (safety net so the VM doesn't keep billing if nobody stops it;
#                       cancel with `sudo shutdown -c`).

set -u
cd "$(dirname "$0")/.."

SHUTDOWN_AFTER=""
if [[ "${1:-}" == "--shutdown-after" ]]; then SHUTDOWN_AFTER="$2"; fi

mkdir -p run_logs
COMMON="user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40"

run() {
  local name="$1"; shift
  echo "=== [$(date '+%F %T')] START $name: $*" | tee -a run_logs/batch.log
  python -m emg2qwerty.train $COMMON "$@" > "run_logs/$name.log" 2>&1
  echo "=== [$(date '+%F %T')] END   $name (exit $?)" | tee -a run_logs/batch.log
}

for s in 2 3; do
  run "baseline_seed$s" seed=$s
  run "hybrid_seed$s"   seed=$s model=tds_bilstm_ctc
done
run hybrid_h128   model=tds_bilstm_ctc module.lstm_hidden_size=128
run hybrid_unidir model=tds_bilstm_ctc module.bidirectional=false

echo "=== [$(date '+%F %T')] BATCH DONE" | tee -a run_logs/batch.log

if [[ -n "$SHUTDOWN_AFTER" ]]; then
  sudo shutdown -h "+$SHUTDOWN_AFTER"
fi
