"""Draw the NTU validation examples from the same windows used for scoring."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from motion_prediction.joints import COCO_COMMON_TO_PENN
from motion_prediction.predict_video import draw_skeleton


@dataclass
class ReplayExample:
    sequence_id: str
    action: int
    start: int
    history: np.ndarray
    target: np.ndarray
    target_valid: np.ndarray
    prediction: np.ndarray

    def visibility_and_motion(self):
        """Prefer legible wrists and moving hands for the illustrative replay only."""
        wrist = self.history[:, 4:6]
        seen = wrist[..., 2].astype(bool)
        paired = seen[:-1] & seen[1:]
        travel = np.linalg.norm(np.diff(wrist[..., :2], axis=0), axis=-1)
        return (int(self.target_valid[-1, 4:6].sum()),
                int(self.target_valid[:, 2:6].all(axis=1).sum()), float(travel[paired].sum()))


ACTION_NAMES = {1: "Drink water", 9: "Stand up", 23: "Wave hand"}
WIDTH, HEIGHT = 720, 460
INK = (48, 45, 39)
OBSERVED = (112, 112, 105)
REFERENCE = (158, 113, 8)
PREDICTION = (44, 85, 224)


def text_at(frame, label, at, size=0.54, color=INK, thickness=1):
    cv2.putText(frame, label, at, cv2.FONT_HERSHEY_SIMPLEX, size, color,
                thickness, cv2.LINE_AA)


def render_example(example):
    # Undo the Penn-specific pair swap for the source left/right wrist annotations.
    order = np.argsort(COCO_COMMON_TO_PENN)
    history = example.history[:, order, :2]
    observed = example.history[:, order, 2].astype(bool)
    target = example.target[:, order]
    valid = example.target_valid[:, order]
    prediction = example.prediction[:, order]
    predicted_joints = np.ones(12, dtype=bool)
    visible = np.concatenate((history[observed], target[valid], prediction.reshape(-1, 2)))
    low, high = visible.min(axis=0), visible.max(axis=0)
    # One viewport for the entire example. This transform is for display only.
    scale = min(330 / max(float(high[0] - low[0]), 0.01),
                285 / max(float(high[1] - low[1]), 0.01))
    center = (low + high) / 2

    def project(points):
        return (points - center) * scale + (221, 258)

    h = len(history)
    for step in range(h + len(target)):
        past = step < h
        frame = np.full((HEIGHT, WIDTH, 3), (247, 249, 250), np.uint8)
        name = ACTION_NAMES.get(example.action, "")
        text_at(frame, f"A{example.action:03d}  {name}".rstrip(), (25, 39), 0.82, thickness=2)
        text_at(frame, example.sequence_id, (25, 67))
        cv2.line(frame, (25, 83), (WIDTH - 25, 83), (204, 208, 208), 1)
        actual = project(history[step] if past else target[step - h])
        actual_valid = observed[step] if past else valid[step - h]
        draw_skeleton(frame, actual, actual_valid, OBSERVED if past else REFERENCE, 4)
        if not past:
            draw_skeleton(frame, project(prediction[step - h]), predicted_joints, PREDICTION, 2)
        for wrist, label in ((4, "L"), (5, "R")):
            if actual_valid[wrist]:
                x, y = np.rint(actual[wrist]).astype(int)
                offset = (-18, -4) if label == "L" else (5, 13)
                text_at(frame, label, (x + offset[0], y + offset[1]), 0.45)
        text_at(frame, "Observed history" if past else "Future pose", (436, 140), 0.71, thickness=2)
        text_at(frame, f"Frame {example.start + step + 1}  (1-based)", (436, 176))
        text_at(frame, f"History {step + 1}/{h}" if past else f"Forecast +{step - h + 1}/{len(target)}",
                (436, 204))
        entries = [(OBSERVED, "NTU history")] if past else [(REFERENCE, "NTU reference"), (PREDICTION, "Penn GRU")]
        for row, (color, label) in enumerate(entries):
            y = 260 + row * 31
            cv2.line(frame, (436, y - 5), (463, y - 5), color, 3, cv2.LINE_AA)
            text_at(frame, label, (477, y))
        text_at(frame, "L / R = NTU wrist labels", (436, 361), 0.50)
        text_at(frame, "2D pose in window-normalized coordinates", (25, 433), 0.49)
        yield frame


def write_replay(examples, output_dir: Path, playback_fps=6):
    movie = output_dir / "replay.mp4"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"),
                             playback_fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"Could not create {movie}")
    stills = []
    count = 0
    try:
        for example in examples:
            for frame in render_example(example):
                writer.write(frame)
                count += 1
            stills.append(frame)
    finally:
        writer.release()
    ok, encoded = cv2.imencode(".png", np.vstack(stills))
    if not ok:
        raise OSError("Could not encode the final-horizon preview")
    (output_dir / "replay.png").write_bytes(encoded.tobytes())
    return {"video": movie.name, "last_forecast_frames": "replay.png", "frames": count,
            "playback_fps": playback_fps, "frame_numbers_in_video": "one-based"}
