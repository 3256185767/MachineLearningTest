"""Indexed training windows from the same NTU sequences used for validation."""

from bisect import bisect_right
from collections.abc import Mapping
from operator import index as integer_index
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from motion_prediction.forecast_data import WindowSpec
from motion_prediction.ntu_adapter import make_window, read_sequence


class NTUWindowDataset(Dataset):
    """Cache one skeleton and an array of starts per scored sequence.

    The archive is needed only during indexing. Windows are normalized lazily
    with the same code as external validation. Windows with no valid targets
    are counted as history-eligible but contribute no training or scoring.
    """

    def __init__(
        self,
        archive: ZipFile,
        ids: list[str],
        spec: WindowSpec,
        *,
        min_score: float = 1.0,
        frame_counts: Mapping[str, int] | None = None,
        progress: str | None = None,
    ):
        spec.validate()
        if not np.isfinite(min_score) or min_score < 0:
            raise ValueError("min_score must be finite and non-negative")
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sequence IDs in the NTU partition")

        self.spec = spec
        self._records = []
        self._offsets = [0]
        candidates = eligible = valid_targets = 0
        read_errors, unscored = {}, []
        for sid in tqdm(ids, desc=progress, disable=progress is None, mininterval=3):
            try:
                sequence = read_sequence(archive, sid, min_score=min_score)
            except ValueError as exc:
                read_errors[sid] = str(exc)
                unscored.append(sid)
                if frame_counts is not None:
                    candidates += len(self._candidate_starts(frame_counts[sid]))
                continue
            frames = len(sequence.points)
            if frame_counts is not None and frame_counts[sid] != frames:
                raise ValueError(f"Index frame count mismatch: {sid}")
            candidate_starts = self._candidate_starts(frames)
            candidates += len(candidate_starts)
            starts = []
            for start in candidate_starts:
                window = make_window(sequence, start, spec, joint_order="penn")
                if window is None:
                    continue
                eligible += 1
                count = int(window.target_valid.sum())
                if count:
                    starts.append(start)
                    valid_targets += count
            if starts:
                self._records.append((sequence, np.asarray(starts, dtype=np.int32)))
                self._offsets.append(self._offsets[-1] + len(starts))
            else:
                unscored.append(sid)

        self.stats = {
            "listed_sequences": len(ids),
            "read_sequences": len(ids) - len(read_errors),
            "indexed_sequences": len(self._records),
            "candidate_windows": candidates,
            "candidate_windows_unknown_sequence_count": len(read_errors) if frame_counts is None else 0,
            "history_eligible_windows": eligible,
            "indexed_windows": len(self),
            "valid_joint_targets": valid_targets,
            "read_errors": read_errors,
            "unscored_ids": unscored,
            "stride": spec.stride,
        }

    def _candidate_starts(self, frame_count):
        return range(0, frame_count - self.spec.history - self.spec.future + 1, self.spec.stride)

    def __len__(self):
        return self._offsets[-1]

    def __getitem__(self, index):
        index = integer_index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record_index = bisect_right(self._offsets, index) - 1
        sequence, starts = self._records[record_index]
        start = int(starts[index - self._offsets[record_index]])
        window = make_window(sequence, start, self.spec, joint_order="penn")
        return (torch.from_numpy(window.history), torch.from_numpy(window.target),
                torch.from_numpy(window.target_valid))
