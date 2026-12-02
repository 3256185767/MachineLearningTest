"""Explicitly separate multi-label AP/F1 and single-label-subset accuracy."""
import numpy as np
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, multilabel_confusion_matrix)


def voc11_ap(target, scores):
    """11 recall points; stable descending ranking, matching official MATLAB code.

    Equal scores preserve manifest order. This is deliberately separate from
    sklearn's non-interpolated, tie-grouped average_precision_score.
    """
    target, scores = np.asarray(target), np.asarray(scores)
    if not target.sum():
        return None
    ordered = target[np.argsort(-scores, kind="stable")]
    tp = np.cumsum(ordered)
    recall = tp / target.sum()
    precision = tp / np.arange(1, len(target) + 1)
    return float(np.mean([precision[recall >= t].max(initial=0.) for t in np.linspace(0, 1, 11)]))


def compute_metrics(targets, scores, classes, threshold=.5):
    y = np.asarray(targets)
    scores = np.asarray(scores, dtype=np.float64)
    if y.ndim != 2 or scores.shape != y.shape or y.shape[1] != len(classes) or not len(y):
        raise ValueError("Expected nonempty N x C targets and scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Targets must be binary and scores finite")
    if not 0 < threshold < 1 or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Expected probabilities in [0,1] and threshold in (0,1)")
    y = y.astype(np.int64)
    pred = (scores >= threshold).astype(np.int64)
    aps, aps11 = [], []
    per_class = {}
    for i, name in enumerate(classes):
        ap = float(average_precision_score(y[:, i], scores[:, i])) if y[:, i].sum() else None
        ap11 = voc11_ap(y[:, i], scores[:, i])
        aps.append(ap)
        aps11.append(ap11)
        per_class[name] = dict(support=int(y[:, i].sum()), ap=ap, ap_voc11=ap11)
    valid_ap = [x for x in aps if x is not None]
    valid_ap11 = [x for x in aps11 if x is not None]
    single = y.sum(axis=1) == 1
    single_result = dict(samples=int(single.sum()), excluded_multilabel_or_empty=int((~single).sum()))
    if single.any():
        truth, guess = y[single].argmax(axis=1), scores[single].argmax(axis=1)
        indices = list(range(len(classes)))
        single_result.update(accuracy=float((truth == guess).mean()),
            macro_f1=float(f1_score(truth, guess, labels=indices, average="macro", zero_division=0)),
            confusion_matrix=confusion_matrix(truth, guess, labels=indices).tolist(),
            classification_report=classification_report(truth, guess, labels=indices,
                target_names=classes, output_dict=True, zero_division=0))
    return dict(samples=len(y), threshold=threshold, map=float(np.mean(valid_ap)) if valid_ap else None,
        map_voc11=float(np.mean(valid_ap11)) if valid_ap11 else None,
        ap_valid_classes=len(valid_ap), per_class=per_class,
        micro_f1=float(f1_score(y, pred, average="micro", zero_division=0)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        exact_match_accuracy=float(np.all(y == pred, axis=1).mean()),
        top1_hits_any_true_label=float(y[np.arange(len(y)), scores.argmax(axis=1)].mean()),
        multilabel_confusion_matrices=multilabel_confusion_matrix(y, pred).tolist(),
        classification_report=classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0),
        single_label_subset=single_result,
        definitions=dict(map="sklearn non-interpolated AP, macro across classes with positives",
            map_voc11="11-point interpolated AP; ties preserve manifest order",
            exact_match_accuracy="All thresholded labels must match; not single-label accuracy",
            single_label_subset="Argmax accuracy and macro F1 only for rows with exactly one positive"))
