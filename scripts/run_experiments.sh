#!/usr/bin/env bash
# Full experiment matrix. Run from the src/ folder after feature extraction.
# Rough Colab T4 times are in brackets; run the blocks you need, they are independent.
set -e
TASKS=${TASKS:-"valence arousal"}
R=${R:-../results}
EXTRA=${EXTRA:-}   # data paths, e.g. "--eeg_npz X --face_dir Y --preproc_dir Z"

for T in $TASKS; do
  # ---- E1: base paper replica, as published (LEAKY random 1-s split) vs leak-free [~45 min each]
  python train.py --model safavi --protocol segment_random --task $T --name safavi_segrandom_$T --out_dir $R $EXTRA
  python train.py --model safavi --protocol trialwise      --task $T --name safavi_trialwise_$T --out_dir $R $EXTRA

  # ---- E2: proposed, same subjects and trials as the replica (head-to-head)    [~10 min]
  python train.py --model rgmmt --protocol trialwise --task $T --subjects $(seq 1 22) --require_video \
         --name rgmmt_trialwise_face22_$T --out_dir $R $EXTRA

  # ---- E3: proposed, all 32 subjects (10 have no face video at all)            [~15 min]
  python train.py --model rgmmt --protocol trialwise --task $T --seeds 0 1 2 --name rgmmt_trialwise_all32_$T --out_dir $R $EXTRA

  # ---- E4: subject-independent (LOSO), with and without subject-adversarial     [~40 min each]
  python train.py --model rgmmt --protocol loso --task $T --name rgmmt_loso_$T --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol loso --task $T --adv_subject --name rgmmt_loso_adv_$T --out_dir $R $EXTRA

  # ---- E5: ablations (trial-wise, all 32 subjects)                             [~10 min each]
  python train.py --model rgmmt --protocol trialwise --task $T --no_cross    --name abl_nocross_$T    --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --no_gate     --name abl_nogate_$T     --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --no_mil      --name abl_nomil_$T      --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --no_temporal --name abl_notemporal_$T --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --aux_weight 0 --name abl_noaux_$T     --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --p_drop_face 0 --p_drop_face_seg 0 --p_drop_eeg 0 --p_drop_chan 0 \
         --name abl_nomoddrop_$T --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --eeg_only    --name abl_eegonly_$T    --out_dir $R $EXTRA
  python train.py --model rgmmt --protocol trialwise --task $T --face_only --subjects $(seq 1 22) --require_video \
         --name abl_faceonly_$T --out_dir $R $EXTRA
done

# ---- E6: 4-class quadrant task (headline numbers only)
python train.py --model rgmmt --protocol trialwise --task quadrant --name rgmmt_trialwise_all32_quadrant --out_dir $R $EXTRA
python train.py --model rgmmt --protocol loso      --task quadrant --name rgmmt_loso_quadrant          --out_dir $R $EXTRA

python analyze.py --results_dir $R --out_dir $R/../report_assets
