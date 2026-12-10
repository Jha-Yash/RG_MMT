#!/usr/bin/env bash
# E7: AFFEC experiments (second dataset). Run from src/ after:
#   python affec_features.py --root <AFFEC root> --out <F>
# Usage: F=/path/to/features/affec R=/path/to/results bash ../scripts/run_affec_experiments.sh
# SKIP_DONE=1 skips any run whose results/<name>.json already exists (resume after a disconnect).
# Rough Colab T4 times in brackets. 4 targets x the runs below; cut TASKS to save time.
# no 'set -e': one failed run must not stop the others; failures are listed at the end
FAILED=""
F=${F:-../features/affec}
R=${R:-../results}
TASKS=${TASKS:-"felt_valence felt_arousal perceived_valence perceived_arousal"}
X="--eeg_npz $F/eeg_de.npz --face_dir $F/face --out_dir $R"
mkdir -p "$R"

run() {  # run <name> <train.py args...>
  local n=$1; shift
  if [ "${SKIP_DONE:-0}" = 1 ] && [ -f "$R/$n.json" ]; then echo "skip $n (done)"; return; fi
  python train.py "$@" --name "$n" $X || { echo "FAILED: $n"; FAILED="$FAILED $n"; }
}

for T in $TASKS; do
  # E7a: AFFEC paper-style baseline (tree model on summary features), on THEIR split (pooled
  #      stratified 5-fold, same people in train and test) and subject-independent        [~2 min each]
  run affec_gbdt_pooled_$T --model gbdt --protocol pooled --folds 5 --task $T
  run affec_gbdt_loso_$T   --model gbdt --protocol loso             --task $T

  # E7b: RG-MMT on the same two splits                                                   [~10 / ~45 min]
  run affec_rgmmt_pooled_$T --model rgmmt --protocol pooled --folds 5   --task $T
  run affec_rgmmt_loso_$T   --model rgmmt --protocol loso   --group_k 12 --task $T

  # E7c: unimodal references (pooled split)                                                [~10 min each]
  run affec_abl_eegonly_$T  --model rgmmt --protocol pooled --folds 5 --task $T --eeg_only
  run affec_abl_faceonly_$T --model rgmmt --protocol pooled --folds 5 --task $T --face_only
  # same references for the baseline, so "does EEG help?" is answered for both models   [~2 min each]
  run affec_gbdt_eegonly_$T  --model gbdt --protocol pooled --folds 5 --task $T --eeg_only
  run affec_gbdt_faceonly_$T --model gbdt --protocol pooled --folds 5 --task $T --face_only
done

# E7d: gate / fusion ablations on the headline target only
run affec_abl_nogate_felt_valence  --model rgmmt --protocol pooled --folds 5 --task felt_valence --no_gate
run affec_abl_nocross_felt_valence --model rgmmt --protocol pooled --folds 5 --task felt_valence --no_cross

python analyze.py --results_dir $R --out_dir $R/../report_assets
[ -n "$FAILED" ] && echo "runs that failed:$FAILED (send me run_log.txt)"
exit 0
