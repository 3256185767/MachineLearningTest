"""Read single-person NTU COCO-17 sequences for the 12-joint Penn forecaster."""

from dataclasses import dataclass
from io import BytesIO
import re
from zipfile import ZipFile

import numpy as np

from motion_prediction.forecast_data import WindowSpec
from motion_prediction.joints import COCO_COMMON_TO_PENN, COCO_JOINTS, COCO_TO_COMMON


@dataclass(frozen=True)
class NTUSequence:
    """Body joints in the archive's COCO order and original stored coordinate units."""

    sequence_id: str
    points: np.ndarray  # [T, 12, 2]
    scores: np.ndarray  # [T, 12], raw third channel
    valid: np.ndarray  # [T, 12], derived using min_score
    body_index: int
    origin: np.ndarray  # Sequence metadata, not used to construct model inputs.
    source_scale: float


@dataclass(frozen=True)
class NTUWindow:
    """History and future relative to the last historical hips and body extent."""

    history: np.ndarray  # [history, 12, 3] containing x, y and the input mask
    target: np.ndarray  # [future, 12, 2] in the same units and order as history
    target_valid: np.ndarray  # [future, 12]
    anchor: np.ndarray  # [2] in archive coordinates
    scale: float  # To recover archive coordinates: normalized * scale + anchor.


def read_sequence(zf: ZipFile, sequence_id: str, *, min_score: float = 1.0) -> NTUSequence:
    """Read one NPZ. The cutoff is a policy for the undocumented third channel.

    The default accepts the highest score seen in the sampled body joints.
    A valid joint also requires finite coordinates and a finite, positive score.
    """
    if not re.fullmatch(r"S[0-9]{3}C[0-9]{3}P[0-9]{3}R[0-9]{3}A[0-9]{3}", sequence_id):
        raise ValueError(f"Invalid NTU sequence ID: {sequence_id!r}")
    if not np.isfinite(min_score) or min_score < 0:
        raise ValueError("min_score must be finite and non-negative")

    member = f"ntu_coco17_2d/sequences/{sequence_id}.npz"
    with np.load(BytesIO(zf.read(member)), allow_pickle=False) as data:
        if tuple(data["keypoint_names"].tolist()) != COCO_JOINTS:
            raise ValueError(f"{sequence_id}: expected the archive's COCO-17 joint order")
        keypoints = data["keypoints"]
        frames = data["num_frames"]
        if (frames.shape != () or frames.dtype.kind not in "iu" or frames.item() < 1
                or keypoints.shape != (frames.item(), 17, 3) or keypoints.dtype.kind not in "fiu"):
            raise ValueError(f"{sequence_id}: expected numeric keypoints [num_frames,17,3]")

        body_index = data["body_index"]
        origin = data["origin"]
        source_scale = data["scale"]
        if body_index.shape != () or body_index.dtype.kind not in "iu" or body_index.item() < 0:
            raise ValueError(f"{sequence_id}: invalid body_index")
        if (origin.shape != (2,) or origin.dtype.kind not in "fiu" or not np.isfinite(origin).all()
                or source_scale.shape != () or source_scale.dtype.kind not in "fiu"
                or not np.isfinite(source_scale) or source_scale.item() <= 0):
            raise ValueError(f"{sequence_id}: invalid stored origin or scale")

    body = keypoints[:, COCO_TO_COMMON].astype(np.float32, copy=False)
    points, scores = body[..., :2], body[..., 2]
    valid = np.isfinite(body).all(axis=2) & (scores > 0) & (scores >= min_score)
    return NTUSequence(sequence_id, points, scores, valid, int(body_index), origin, float(source_scale))


def make_window(
    sequence: NTUSequence,
    start: int,
    spec: WindowSpec = WindowSpec(),
    *,
    joint_order: str = "penn",
) -> NTUWindow | None:
    """Make an evaluation window or return None when its history is ineligible.

    'penn' uses the checkpoint's established six-pair permutation. 'coco'
    preserves the order in the source. Neither transformation reflects x.
    Missing targets stay masked; they never change eligibility, anchor or scale.
    """
    spec.validate()
    if joint_order not in ("penn", "coco"):
        raise ValueError("joint_order must be 'penn' or 'coco'")
    stop = start + spec.history + spec.future
    if start < 0 or stop > len(sequence.points):
        return None
    points = sequence.points[start:stop]
    valid = sequence.valid[start:stop]
    if joint_order == "penn":
        points = points[:, COCO_COMMON_TO_PENN]
        valid = valid[:, COCO_COMMON_TO_PENN]

    last = spec.history - 1
    history_valid = valid[:spec.history]
    if not (history_valid.sum(axis=1) >= spec.min_visible).all() or not valid[last, 6:8].all():
        return None
    anchor = points[last, 6:8].mean(axis=0)
    scale = float(np.ptp(points[last, valid[last]], axis=0).max())
    # Stored units are not established pixels. Re-centering and re-scaling on
    # this historical frame cancel any common translation and positive scale.
    if not np.isfinite(scale) or scale <= 0:
        return None

    normalized = np.zeros(points.shape, dtype=np.float32)
    normalized[valid] = (points[valid] - anchor) / scale
    history = np.concatenate((normalized[:spec.history], history_valid[..., None]), axis=2)
    return NTUWindow(history, normalized[spec.history:], valid[spec.history:].copy(), anchor, scale)

