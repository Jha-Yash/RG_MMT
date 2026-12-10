"""
Face feature extraction from DEAP frontal videos (participants 1-22).

Per trial (aligned to the EEG trial via Experiment_id):
  * sample frames at `fps` (default 5 fps -> 300 frames over 60 s)
  * detect the face (YuNet, gives a confidence score; Haar / centre-crop fallbacks)
  * crop a square around the face
  * embed it with a frozen, expression-pretrained backbone
      - vit_fer : ViT-B/16 fine-tuned on FER2013 (HF: trpakov/vit-face-expression)
                  -> 768-d CLS embedding + 7 expression probabilities
      - resnet18: ImageNet ResNet-18 (fallback, no expression pre-training)
  * keep the per-frame detection score -> used as the face *reliability* signal
  * optionally keep 64x64 crops for the base-paper replica (CNN-LSTM face branch)

Output: one file per subject  <out_dir>/sXX.npz
  emb    (40, N, D)    float16   frame embeddings (zeros where no face)
  probs  (40, N, 7)    float16   expression probabilities (vit_fer only, else zeros)
  score  (40, N)       float32   detection confidence in [0,1] (0 = no face / no video)
  has_video (40,)      bool
  crops64 (40, N, 64, 64, 3) uint8   [only with --save_crops]
Indices along axis 0 follow Experiment_id order, i.e. the same order as the EEG.

Runs on Colab GPU; resumable (skips subjects whose output already exists).
"""
from __future__ import annotations

import argparse
import os
import urllib.request

import cv2
import numpy as np

from deap_io import FACE_SUBJECTS, N_TRIALS, experiment_index_to_video, load_trial_to_experiment_map

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


# ----------------------------------------------------------------------------- detectors
class FaceDetector:
    """Returns (x, y, w, h, score) of the most confident face, or None."""

    def __init__(self, kind: str = "yunet", model_dir: str = "models"):
        self.kind = kind
        if kind == "yunet":
            os.makedirs(model_dir, exist_ok=True)
            path = os.path.join(model_dir, "face_detection_yunet_2023mar.onnx")
            if not os.path.exists(path):
                print(f"downloading YuNet -> {path}")
                urllib.request.urlretrieve(YUNET_URL, path)
            self.det = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 50)
        elif kind == "haar":
            self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        elif kind != "center":
            raise ValueError(kind)

    def __call__(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        if self.kind == "yunet":
            self.det.setInputSize((w, h))
            _, faces = self.det.detect(frame)
            if faces is None or len(faces) == 0:
                return None
            f = faces[np.argmax(faces[:, -1])]
            return float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
        if self.kind == "haar":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.det.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            if len(faces) == 0:
                return None
            x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            return float(x), float(y), float(fw), float(fh), 1.0
        # centre crop: no detection, constant score (use only for debugging)
        s = min(h, w) * 0.6
        return (w - s) / 2, (h - s) / 2, s, s, 1.0


def square_crop(frame: np.ndarray, box, margin: float = 1.3) -> np.ndarray:
    x, y, w, h = box[:4]
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * margin
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = x0 + int(round(s)), y0 + int(round(s))
    H, W = frame.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return frame[y0:y1, x0:x1]


# ----------------------------------------------------------------------------- backbones
class Backbone:
    def __init__(self, kind: str = "vit_fer", device: str | None = None):
        import torch

        self.torch = torch
        self.kind = kind
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if kind == "vit_fer":
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            name = "trpakov/vit-face-expression"
            self.proc = AutoImageProcessor.from_pretrained(name)
            self.model = AutoModelForImageClassification.from_pretrained(name).to(self.device).eval()
            self.dim, self.n_probs = self.model.config.hidden_size, self.model.config.num_labels
        elif kind == "resnet18":
            import torchvision

            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            m.fc = torch.nn.Identity()
            self.model = m.to(self.device).eval()
            self.dim, self.n_probs = 512, 7
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        elif kind == "pixels":   # TEST ONLY: 16x16 grey pixels, no download needed
            self.dim, self.n_probs = 256, 7
        else:
            raise ValueError(kind)

    def __call__(self, crops_rgb: list[np.ndarray]):
        """crops_rgb: list of HxWx3 uint8 RGB -> (emb [n,D], probs [n,7]) float32"""
        torch = self.torch
        if self.kind == "pixels":
            g = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), (16, 16)).ravel() / 255.0 for c in crops_rgb]
            return np.stack(g).astype(np.float32), np.zeros((len(g), 7), np.float32)
        with torch.no_grad():
            if self.kind == "vit_fer":
                inp = self.proc(images=crops_rgb, return_tensors="pt").to(self.device)
                with torch.autocast(self.device, enabled=self.device == "cuda"):
                    out = self.model(**inp, output_hidden_states=True)
                emb = out.hidden_states[-1][:, 0].float()
                probs = out.logits.float().softmax(-1)
                return emb.cpu().numpy(), probs.cpu().numpy()
            x = np.stack([cv2.resize(c, (224, 224)) for c in crops_rgb]).astype(np.float32) / 255.0
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
            emb = self.model((x - self.mean) / self.std).float()
            return emb.cpu().numpy(), np.zeros((len(crops_rgb), self.n_probs), np.float32)


# ----------------------------------------------------------------------------- video
def sample_frames(video_path: str, fps: float, n_frames: int):
    """Yield (k, frame_bgr) for k in [0, n_frames) at target times (k+0.5)/fps.
    Frames past the end of the video are simply not yielded."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    targets = [int((k + 0.5) / fps * src_fps) for k in range(n_frames)]
    k, idx = 0, 0
    while k < n_frames:
        if not cap.grab():
            break
        if idx == targets[k]:
            ok, frame = cap.retrieve()
            if ok:
                yield k, frame
            k += 1
            while k < n_frames and targets[k] == idx:  # duplicate targets (fps > src_fps)
                k += 1
        idx += 1
    cap.release()


def process_subject(subject: int, face_dir: str, ratings_map: dict, detector: FaceDetector,
                    backbone: Backbone, fps: float = 5.0, save_crops: bool = False, batch: int = 64):
    n = int(60 * fps)
    emb = np.zeros((N_TRIALS, n, backbone.dim), np.float16)
    probs = np.zeros((N_TRIALS, n, backbone.n_probs), np.float16)
    score = np.zeros((N_TRIALS, n), np.float32)
    has_video = np.zeros(N_TRIALS, bool)
    crops64 = np.zeros((N_TRIALS, n, 64, 64, 3), np.uint8) if save_crops else None
    videos = experiment_index_to_video(face_dir, ratings_map, subject)

    for e_idx in range(N_TRIALS):
        path = videos[e_idx]
        if path is None:
            continue
        has_video[e_idx] = True
        buf_k, buf_c = [], []
        last_box = None
        for k, frame in sample_frames(path, fps, n):
            det = detector(frame)
            if det is not None:
                last_box, score[e_idx, k] = det, det[4]
            elif last_box is None:
                continue                         # nothing to crop yet, frame stays invalid
            crop = cv2.cvtColor(square_crop(frame, last_box), cv2.COLOR_BGR2RGB)
            if crop.size == 0:
                score[e_idx, k] = 0.0
                continue
            if save_crops:
                crops64[e_idx, k] = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
            if det is not None:                  # embed only frames with a detected face
                buf_k.append(k)
                buf_c.append(crop)
            if len(buf_c) == batch:
                e, p = backbone(buf_c)
                emb[e_idx, buf_k], probs[e_idx, buf_k] = e, p
                buf_k, buf_c = [], []
        if buf_c:
            e, p = backbone(buf_c)
            emb[e_idx, buf_k], probs[e_idx, buf_k] = e, p
    out = dict(emb=emb, probs=probs, score=score, has_video=has_video, fps=fps)
    if save_crops:
        out["crops64"] = crops64
    return out


def main():
    ap = argparse.ArgumentParser(description="Extract face embeddings + reliability scores from DEAP videos")
    ap.add_argument("--face_dir", required=True, help="folder containing s01/ ... s22/")
    ap.add_argument("--ratings_csv", required=True, help="metadata/participant_ratings.csv")
    ap.add_argument("--out_dir", default="features/face")
    ap.add_argument("--detector", default="yunet", choices=["yunet", "haar", "center"])
    ap.add_argument("--backbone", default="vit_fer", choices=["vit_fer", "resnet18", "pixels"])
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--save_crops", action="store_true", help="also store 64x64 crops for the base-paper replica")
    ap.add_argument("--subjects", type=int, nargs="*", default=FACE_SUBJECTS)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    rmap = load_trial_to_experiment_map(a.ratings_csv)
    det = FaceDetector(a.detector, model_dir=os.path.join(a.out_dir, "_models"))
    bb = Backbone(a.backbone)
    for s in a.subjects:
        out_path = os.path.join(a.out_dir, f"s{s:02d}.npz")
        if os.path.exists(out_path):
            print(f"s{s:02d}: exists, skipping")
            continue
        res = process_subject(s, a.face_dir, rmap, det, bb, a.fps, a.save_crops)
        np.savez(out_path, **res)  # uncompressed: much faster to load during training
        valid = (res["score"] > 0).mean()
        print(f"s{s:02d}: videos={res['has_video'].sum()}/40  frames with face={valid:.1%}")


if __name__ == "__main__":
    main()
