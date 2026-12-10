# RG-MMT — Reliability-Gated Multimodal MIL Transformer for EEG + Face Emotion Recognition (DEAP + AFFEC)

B.Tech project code. Base paper: F. Safavi et al., "Deep Fusion of Neurophysiological and Facial Features for Enhanced Emotion Detection," *IEEE Access*, vol. 13, pp. 67434–67445, 2025, doi:10.1109/ACCESS.2025.3555934.

## What is in here

Two datasets: **DEAP** (main results and the base-paper comparison; licence request needed) and
**AFFEC** (Sekiavandi et al., arXiv:2504.18969, 2025; free on Zenodo, 10.5281/zenodo.14794876; 72 participants,
63-ch EEG, OpenFace action units, 3-class perceived/felt valence and arousal).

```
src/
  labels.py           task definitions for both datasets (AFFEC: the authors' 3-class thresholds)
  affec_features.py   AFFEC BIDS -> the same feature files as DEAP (EEG DE, OpenFace AUs + reliability)
  check_affec.py      sanity checks on an AFFEC download (run this first)
  deap_io.py          DEAP loading, trial<->video alignment, labels
  check_dataset.py    sanity checks on your download (run this first)
  eeg_features.py     baseline-corrected differential entropy, 4 bands x 32 ch x 15 segments
  face_features.py    YuNet face detection + FER-ViT embeddings + reliability scores (+64x64 crops)
  data.py             builds model-ready arrays
  protocols.py        segment-random (leaky, replica only), trial-wise, LOSO splits + leak check
  models/rgmmt.py     proposed model
  models/safavi_baseline.py   base-paper re-implementation
  train.py            training + evaluation + robustness conditions -> results/*.json
  metrics.py          acc, balanced acc, macro-F1, AUC, majority baseline
  analyze.py          tables, Wilcoxon tests, figures for the report
scripts/
  run_experiments.sh  experiment matrix E1-E6
  run_affec_experiments.sh AFFEC experiment block E7
  make_synthetic_deap.py   fake DEAP-format data for testing the pipeline without the real dataset
  make_synthetic_affec.py  fake AFFEC-format data (BIDS, EDF, OpenFace stream) for the same purpose
notebooks/colab_run.ipynb   one-click Colab runner (T4 GPU)
paper/paper.tex       IEEE conference-format report (Overleaf), results marked in red to fill
```

## How to run (Google Colab, free T4)

1. Get DEAP access (https://www.eecs.qmul.ac.uk/mmv/datasets/deap/). The licence is academic-only and must be
   requested by someone with a permanent academic position, usually your guide. Download
   `data_preprocessed_python.zip`, `face_video.zip`, `metadata_csv.zip`.
2. Put them and this folder zipped as `eeg-face-emotion.zip` into `MyDrive/deap/`.
3. Open `notebooks/colab_run.ipynb` in Colab, set the runtime to T4 GPU, run the cells in order.

Time on a T4: EEG features ~3 min; face features ~1–1.5 h (once, cached to Drive, resumable);
each RG-MMT trial-wise run ~10–15 min; each replica run ~45 min; LOSO ~40 min.

## AFFEC (runs while the DEAP request is pending)

Part B of the Colab notebook downloads `core.zip`, `eeg.zip`, `videostream.zip` (~19 GB) from Zenodo, runs
`check_affec.py`, extracts features (~20-40 min) and runs `run_affec_experiments.sh`.
Licence: the Zenodo page says CC0 in the description and CC BY 4.0 under Rights; either allows this use. Cite the paper.

What differs from DEAP: trials are ~3-s clips (3 x 1-s segments, not 15 x 4 s); labels are 3 classes; the face input
is OpenFace action units (no raw video), and its per-frame `confidence` x `success` is the gate's reliability.
The base-paper replica is DEAP-only; on AFFEC the comparison is a gradient-boosting model on summary features,
like the authors' tree baselines, under their pooled 5-fold split and under subject-grouped splits.

## Test without the real data

```
python scripts/make_synthetic_deap.py --out syn
cd src
python eeg_features.py --preproc_dir ../syn/data_preprocessed_python --out ../syn/feat/eeg_de.npz --subjects 1 2 3 4 5 6
python face_features.py --face_dir ../syn/face_video --ratings_csv ../syn/metadata/participant_ratings.csv \
       --out_dir ../syn/feat/face --detector center --backbone pixels --save_crops --subjects 1 2 3
python train.py --model rgmmt --protocol trialwise --eeg_npz ../syn/feat/eeg_de.npz --face_dir ../syn/feat/face \
       --folds 5 --epochs 40 --out_dir ../syn/results
```
AFFEC: `python scripts/make_synthetic_affec.py --out syn_affec`, then `affec_features.py --root syn_affec --out syn_affec/feat`
and `train.py ... --task felt_valence --eeg_npz syn_affec/feat/eeg_de.npz --face_dir syn_affec/feat/face`.
`--detector center --backbone pixels` exist only for this offline test; use `yunet` + `vit_fer` on real data.
Synthetic numbers mean nothing about real performance; never report them.

## Rules the code enforces (and you should state in the report)

- Trial-wise, pooled and LOSO splits assert that no trial is in both train and test; LOSO also asserts no shared subject.
- Standardisation statistics come from the training fold only.
- Early stopping uses a validation split carved from training, grouped like the outer split.
- The leaky segment-random split exists only to reproduce the base paper; its results log how many trials leak.
- Balanced accuracy is the primary metric because DEAP's labels are imbalanced.

## Known deviations from the base paper

- Its face CNN was pre-trained on AFEW-VA; those weights are not public, so the replica trains it from scratch.
- `d_model` (48) and unpadded convolutions are inferred: the paper gives 6 heads and the (768, 2, 2) output shape.
