#!/usr/bin/env bash
# Sync only new/missing evaluation CSVs and result tables from h85.
# Excludes large non-plotting directories (ewc_fisher, orth_steering, hf_adapters).
set -euo pipefail

SRC="h85:/home/users/wzarzeck/em_related/ideas-emergent-misalignment/em_organism_dir/data"
DST="/home/users/wzarzeck/em_related/ideas-emergent-misalignment/em_organism_dir/data"

mkdir -p "$DST/responses"

SSH_OPTS="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"

for sub in katcher_eval persona_steering meandiff_steering; do
  echo "=== Syncing responses/$sub ==="
  rsync -av --ignore-existing --timeout=60 -e "$SSH_OPTS" "$SRC/responses/$sub/" "$DST/responses/$sub/"
done

for sub in results_tex results_csv; do
  echo "=== Syncing $sub ==="
  rsync -av --ignore-existing --timeout=60 -e "$SSH_OPTS" "$SRC/$sub/" "$DST/$sub/"
done

echo "=== Done ==="
