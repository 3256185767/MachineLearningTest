import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from motion_prediction.joints import COCO_JOINTS
from motion_prediction.ntu_manifest import (
    ARCHIVE_ROOT, INDEX_MEMBER, OFFICIAL_TRAIN_SUBJECTS, SAMPLE_ID,
    official_missing_ids, prepare_manifest, read_archive_index, stream_sha256, subject_groups, write_json,
)


def make_row(name, frames=20):
    setup, camera, performer, _, action = map(int, SAMPLE_ID.fullmatch(name).groups())
    return {"name": name, "path": f"sequences/{name}.npz", "num_frames": frames,
            "setup": setup, "camera": camera, "performer": performer, "action": action}


class NTUManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.archive = Path(self.temp.name) / "ntu.zip"

    def make_archive(self, rows, members=None):
        index = {"num_files": len(rows) + 1, "kept": len(rows), "skipped": 1,
                 "keypoint_names": list(COCO_JOINTS), "samples": rows}
        raw = json.dumps(index).encode()
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(INDEX_MEMBER, raw)
            if members is None:
                members = {ARCHIVE_ROOT + row["path"] for row in rows}
            for member in sorted(members):
                archive.writestr(member, b"index-only fixture")
        return hashlib.sha256(raw).hexdigest()

    def test_official_protocol_and_validation_grouping(self):
        groups = subject_groups(42, 0.1)
        held_out = groups["val"]
        self.assertEqual(held_out, [2, 14, 34, 84, 94])
        self.assertEqual([len(ids) for ids in groups.values()], [48, 5, 53])
        self.assertEqual(set(groups["train"] + held_out), set(OFFICIAL_TRAIN_SUBJECTS))
        self.assertTrue(set(groups["train"]).isdisjoint(held_out))
        self.assertEqual(set(groups["test"]), set(range(1, 107)) - set(OFFICIAL_TRAIN_SUBJECTS))
        self.assertEqual(groups["test"], subject_groups(123, 0.1)["test"])
        self.assertEqual(len(official_missing_ids()), 535)

    def test_stream_hash_preserves_caller_handle(self):
        with io.BytesIO(b"012345") as stream:
            stream.seek(2)
            self.assertEqual(stream_sha256(stream), hashlib.sha256(b"2345").hexdigest())
            self.assertEqual(stream.tell(), 6)
            stream.seek(0)
            self.assertEqual(stream.read(), b"012345")

    def test_length_missing_overlap_and_multicamera_split(self):
        rows = [make_row("S001C001P001R001A001"), make_row("S001C002P001R001A001"),
                make_row("S001C001P002R001A001"), make_row("S001C002P002R001A001"),
                make_row("S001C001P003R001A001"), make_row("S001C001P003R001A005", 19),
                make_row("S001C002P005R002A008", 19), make_row("S001C002P006R001A008", 21)]
        digest = self.make_archive(rows)
        split, audit = prepare_manifest(self.archive)
        self.assertEqual(split["train_ids"], [row["name"] for row in rows[:2]])
        self.assertEqual(split["val_ids"], [row["name"] for row in rows[2:4]])
        self.assertEqual(split["test_ids"], [rows[4]["name"]])
        self.assertEqual(audit["length_filter"]["too_short_count"], 2)
        self.assertEqual(audit["missing_skeletons"]["in_archive"], 2)
        self.assertEqual(audit["length_filter"]["also_officially_flagged"], 1)
        self.assertEqual(audit["excluded_unique"], 3)
        self.assertEqual(audit["candidate_sequences"], 5)
        self.assertEqual(split["index_sha256"], digest)
        self.assertEqual(split["archive_sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertEqual(prepare_manifest(self.archive), (split, audit))
        out = Path(self.temp.name) / "split.json"
        self.assertEqual(write_json(out, split), hashlib.sha256(out.read_bytes()).hexdigest())
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(read_archive_index(archive)[1], digest)

    def test_index_members_and_recording_fields_must_agree(self):
        row = make_row("S001C001P001R001A001")
        for rows, members, message in (
            ([row], set(), "Missing archive member"),
            ([row], {ARCHIVE_ROOT + row["path"], ARCHIVE_ROOT + "extra.npz"}, "unindexed NPZ"),
            ([row, row], None, "duplicate index row"),
            ([{**row, "performer": 2}], None, "performer"),
            ([{**row, "path": "../other.npz"}], None, "ID or path"),
        ):
            with self.subTest(message=message):
                self.make_archive(rows, members)
                with self.assertRaisesRegex(ValueError, message):
                    prepare_manifest(self.archive)


if __name__ == "__main__":
    unittest.main()
