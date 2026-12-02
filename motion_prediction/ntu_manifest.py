"""Build a reproducible NTU RGB+D 120 cross-subject split for forecasting."""

import argparse
import hashlib
import json
import random
import re
import statistics
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from motion_prediction.joints import COCO_JOINTS


INDEX_MEMBER = "ntu_coco17_2d/index.json"
ARCHIVE_ROOT = "ntu_coco17_2d/"
DEFAULT_ARCHIVE = Path("dataset/ntu_coco17_2d.zip")
DEFAULT_OUTPUT = Path("results/motion_prediction/ntu120")
MISSING_FILE = Path(__file__).with_name("ntu_protocol") / "missing_skeleton_ids.txt"
MISSING_SOURCE = (
    "https://raw.githubusercontent.com/shahroudy/NTURGB-D/master/Matlab/"
    "NTU_RGBD120_samples_with_missing_skeletons.txt"
)
MISSING_IDS_SHA256 = "f8abc124c4fc4b4e8f144caa34948f8307e5d7dcba17acf96132c9f311ff93cf"
SUBJECT_SOURCE = "https://arxiv.org/pdf/1905.04757#page=5"
# NTU RGB+D 120 paper, section 3.2.1, cross-subject evaluation.
OFFICIAL_TRAIN_SUBJECTS = (
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35,
    38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78,
    80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
)
SAMPLE_ID = re.compile(r"S([0-9]{3})C([0-9]{3})P([0-9]{3})R([0-9]{3})A([0-9]{3})")


def official_missing_ids():
    """Hash the factual ID list in a format independent of local line endings."""
    ids = MISSING_FILE.read_text(encoding="ascii").splitlines()
    normalized = ("\n".join(sorted(ids)) + "\n").encode("ascii")
    if hashlib.sha256(normalized).hexdigest() != MISSING_IDS_SHA256:
        raise ValueError(f"Official NTU missing-skeleton list checksum mismatch: {MISSING_FILE}")
    return set(ids)


def read_archive_index(archive: zipfile.ZipFile) -> tuple[dict, str]:
    """Read the same index bytes that are fingerprinted in split.json."""
    if sum(entry.filename == INDEX_MEMBER for entry in archive.infolist()) != 1:
        raise ValueError(f"Expected exactly one {INDEX_MEMBER}")
    raw = archive.read(INDEX_MEMBER)
    index = json.loads(raw)
    if tuple(index["keypoint_names"]) != COCO_JOINTS:
        raise ValueError("NTU index has an unexpected COCO-17 joint order")
    if not isinstance(index["samples"], list) or not index["samples"]:
        raise ValueError("NTU index must contain a nonempty list of samples")
    for key in ("num_files", "kept", "skipped"):
        if type(index[key]) is not int or index[key] < 0:
            raise ValueError(f"Invalid index count {key}")
    if index["kept"] != len(index["samples"]) or index["kept"] + index["skipped"] != index["num_files"]:
        raise ValueError("Index counters disagree with the number of sequences")
    return index, hashlib.sha256(raw).hexdigest()


def validate_index_row(row):
    name = row["name"]
    match = SAMPLE_ID.fullmatch(name)
    if match is None or row["path"] != f"sequences/{name}.npz":
        raise ValueError(f"Invalid NTU sequence ID or path: {name!r}")
    setup, camera, subject, repetition, action = map(int, match.groups())
    for key, value, maximum in (("setup", setup, 32), ("camera", camera, 3),
                                ("performer", subject, 106), ("action", action, 120)):
        if not 1 <= value <= maximum or type(row[key]) is not int or row[key] != value:
            raise ValueError(f"Index field {key} disagrees with NTU ID or protocol: {name}")
    if repetition not in (1, 2) or row.get("replication", repetition) != repetition:
        raise ValueError(f"Invalid replication for {name}")
    if type(row["num_frames"]) is not int or row["num_frames"] < 0:
        raise ValueError(f"Invalid frame count for {name}")


def subject_groups(seed, val_fraction):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    count = min(len(OFFICIAL_TRAIN_SUBJECTS) - 1, max(1, round(len(OFFICIAL_TRAIN_SUBJECTS) * val_fraction)))
    validation = set(random.Random(seed).sample(OFFICIAL_TRAIN_SUBJECTS, count))
    official_train = set(OFFICIAL_TRAIN_SUBJECTS)
    return {"train": sorted(official_train - validation), "val": sorted(validation),
            "test": sorted(set(range(1, 107)) - official_train)}


def default_archive_path():
    legacy = Path("..") / DEFAULT_ARCHIVE.name
    return legacy if not DEFAULT_ARCHIVE.is_file() and legacy.is_file() else DEFAULT_ARCHIVE


def stream_sha256(stream) -> str:
    """Digest bytes from the current position through EOF, leaving the stream open."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def prepare_manifest(archive_path: Path, seed=42, val_fraction=0.1, history=10, future=10):
    if history < 2 or future < 1:
        raise ValueError("Forecast windows require history >= 2 and future >= 1")
    minimum_frames = history + future
    groups = subject_groups(seed, val_fraction)
    group_of = {subject: group for group, subjects in groups.items() for subject in subjects}
    missing = official_missing_ids()
    with archive_path.open("rb") as stream:
        archive_sha256 = stream_sha256(stream)
        archive_size = stream.tell()
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            index, index_hash = read_archive_index(archive)
            paths = [entry.filename for entry in archive.infolist() if entry.filename.lower().endswith(".npz")]
    remaining = set(paths)
    if len(remaining) != len(paths):
        raise ValueError("Duplicate NPZ member in ZIP directory")

    partitions = {group: [] for group in groups}
    actions_by_group = {group: Counter() for group in groups}
    short_ids = set()
    flagged = set()
    frames = []
    actions = Counter()
    for row in index["samples"]:
        validate_index_row(row)
        name = row["name"]
        member = ARCHIVE_ROOT + row["path"]
        if member not in remaining:
            raise ValueError(f"Missing archive member or duplicate index row: {name}")
        remaining.remove(member)
        num_frames = row["num_frames"]
        frames.append(num_frames)
        actions[row["action"]] += 1
        if num_frames < minimum_frames:
            short_ids.add(name)
        if name in missing:
            flagged.add(name)
        if num_frames >= minimum_frames and name not in missing:
            group = group_of[row["performer"]]
            partitions[group].append(name)
            actions_by_group[group][row["action"]] += 1
    if remaining:
        raise ValueError(f"Found {len(remaining)} unindexed NPZ members, including {min(remaining)}")

    split = {
        "dataset": "ntu_coco17_2d", "protocol": "NTU RGB+D 120 cross-subject",
        "index_sha256": index_hash, "archive_sha256": archive_sha256,
        "official_missing_ids_sha256": MISSING_IDS_SHA256, "seed": seed,
        "val_fraction_of_official_train_subjects": val_fraction, "history": history, "future": future,
    }
    for group in groups:
        split[f"{group}_subjects"] = groups[group]
        split[f"{group}_ids"] = sorted(partitions[group])
    audit = {
        "archive": {"path": str(archive_path.resolve()), "size_bytes": archive_size, "sha256": archive_sha256,
                    "index_member": INDEX_MEMBER, "index_sha256": index_hash, "indexed_npz_members": len(paths)},
        "index": {"num_files": index["num_files"], "kept": index["kept"], "skipped": index["skipped"],
                  "keypoint_names": index["keypoint_names"], "num_actions": len(actions),
                  "total_frames": sum(frames), "min_frames": min(frames), "median_frames": statistics.median(frames),
                  "max_frames": max(frames)},
        "missing_skeletons": {"source": MISSING_SOURCE, "sha256_sorted_ids_lf": MISSING_IDS_SHA256,
                              "official_count": len(missing), "in_archive": len(flagged),
                              "absent_from_archive": len(missing - flagged), "in_archive_ids": sorted(flagged)},
        "length_filter": {"minimum_frames": minimum_frames, "too_short_count": len(short_ids),
                          "too_short_ids": sorted(short_ids), "also_officially_flagged": len(flagged & short_ids)},
        "excluded_unique": len(flagged | short_ids),
        "candidate_sequences": sum(map(len, partitions.values())),
        "candidate_sequences_by_split": {group: len(ids) for group, ids in partitions.items()},
        "candidate_action_counts_by_split": {group: dict(sorted(counts.items()))
                                             for group, counts in actions_by_group.items()},
        "split_protocol": {"source": SUBJECT_SOURCE, "group_key": "performer (Pxxx) in recording ID",
                           "validation": "Seeded sample without replacement from the 53 official training subjects.",
                           "seed": seed, "subject_counts": {group: len(ids) for group, ids in groups.items()}},
        "scope": ("Checked index counters, IDs and acquisition fields against ZIP member names, "
                  "official exclusions and minimum sequence length. Frame counts come from the index. "
                  "Candidate status does not certify per-frame joint validity, track continuity or usable windows."),
    }
    return split, audit


def write_json(path: Path, record):
    data = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            temp.write(data)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=default_archive_path())
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--history", type=int, default=10)
    parser.add_argument("--future", type=int, default=10)
    args = parser.parse_args()
    split, audit = prepare_manifest(args.archive, args.seed, args.val_fraction, args.history, args.future)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit["split_sha256"] = write_json(args.output_dir / "split.json", split)
    write_json(args.output_dir / "audit.json", audit)
    print(json.dumps({"candidate_sequences": audit["candidate_sequences_by_split"],
                      "split_sha256": audit["split_sha256"], "output": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
