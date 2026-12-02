"""Common body-joint order shared by Penn Action and COCO-17."""

COMMON_JOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
PENN_JOINTS = ("head",) + COMMON_JOINTS
COCO_JOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
) + COMMON_JOINTS
PENN_TO_COMMON = tuple(range(1, 13))
COCO_TO_COMMON = tuple(range(5, 17))
# Penn's observed left/right labels are opposite to COCO's on the validation
# videos. Keep the raw COCO export unchanged and align only for the Penn model.
COCO_COMMON_TO_PENN = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
