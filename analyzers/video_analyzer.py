"""Video Analyzer (MediaPipe): eye contact, frowning, fidgeting.

Uses MediaPipe's Face Landmarker (52 blendshape scores per frame) and
Pose Landmarker (body keypoints). Model files download into models/ on first run.

Facts produced:
  face_visible_pct  % of sampled frames with a face (quality rule Q1)
  eye_contact_pct   % of face frames looking at the camera (rule R3)
  frown_pct         % of face frames with brows pulled down (rule R8)
  fidget_pct        % of frames where the hands move more than baseline (rule R9)
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from core.analyzer import Analyzer
from core.fact import WorkingMemory

MODELS = Path(__file__).resolve().parent.parent / "models"
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")

# Tunable thresholds (review these with the domain experts)
SAMPLE_FPS = 5            # analyze 5 frames per second for speed
LOOK_AWAY = 0.45          # eyeLook* blendshape above this = looking away
FROWN = 0.35              # average browDown score above this = frowning
FIDGET_MOVE = 0.03        # wrist movement (fraction of frame) between samples
LEFT_WRIST, RIGHT_WRIST = 15, 16


def _model(url: str) -> str:
    MODELS.mkdir(exist_ok=True)
    path = MODELS / url.rsplit("/", 1)[-1]
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return str(path)


class VideoAnalyzer(Analyzer):
    source = "video"

    def analyze(self, video_path, memory: WorkingMemory) -> None:
        face_opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model(FACE_URL)),
            running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True, num_faces=1)
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model(POSE_URL)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(int(round(fps / SAMPLE_FPS)), 1)

        frames = faces = looking = frowning = 0
        moves, prev_wrists = [], None
        with vision.FaceLandmarker.create_from_options(face_opts) as face, \
             vision.PoseLandmarker.create_from_options(pose_opts) as pose:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    ts = int(idx / fps * 1000)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frames += 1
                    f_res = face.detect_for_video(image, ts)
                    if f_res.face_blendshapes:
                        faces += 1
                        scores = {c.category_name: c.score for c in f_res.face_blendshapes[0]}
                        looking += self.is_eye_contact(scores)
                        frowning += self.is_frowning(scores)
                    p_res = pose.detect_for_video(image, ts)
                    wrists = self.wrist_positions(p_res)
                    if wrists is not None and prev_wrists is not None:
                        moves.append(float(np.max(np.linalg.norm(wrists - prev_wrists, axis=1))))
                    prev_wrists = wrists
                idx += 1
        cap.release()

        duration = idx / fps
        memory.add("video_available", frames > 0, self.source, 0, duration)
        memory.add("face_visible_pct", round(100 * faces / max(frames, 1), 1), self.source, 0, duration)
        memory.add("eye_contact_pct", round(100 * looking / max(faces, 1), 1), self.source, 0, duration)
        memory.add("frown_pct", round(100 * frowning / max(faces, 1), 1), self.source, 0, duration)
        memory.add("fidget_pct", self.fidget_score(moves), self.source, 0, duration)

    @staticmethod
    def is_eye_contact(s: dict) -> bool:
        look = [s.get(f"eyeLook{d}{side}", 0) for d in ("In", "Out", "Up", "Down")
                for side in ("Left", "Right")]
        return max(look) < LOOK_AWAY

    @staticmethod
    def is_frowning(s: dict) -> bool:
        return (s.get("browDownLeft", 0) + s.get("browDownRight", 0)) / 2 > FROWN

    @staticmethod
    def wrist_positions(p_res):
        if not p_res.pose_landmarks:
            return None
        lm = p_res.pose_landmarks[0]
        pts = [lm[i] for i in (LEFT_WRIST, RIGHT_WRIST)]
        if min(p.visibility for p in pts) < 0.5:   # hands out of frame
            return None
        return np.array([[p.x, p.y] for p in pts])

    @staticmethod
    def fidget_score(moves: list) -> float:
        if not moves:
            return 0.0
        return round(100 * float(np.mean(np.array(moves) > FIDGET_MOVE)), 1)
