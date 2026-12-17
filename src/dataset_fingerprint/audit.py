"""Post-training leak audit from per-sample losses.

Commit-time checks prove leaks from bytes, names and time. Training adds a second witness:
a val/test sample that leaked from train tends to be *too easy* - its loss sits down with the
training losses. This module joins a model's per-sample losses (from any trainer or per-sample
loss logger) with the version's leak flags and answers:

* do the known leaks look easy to this model?  (loss by group, AUROC of "lower loss = leaked")
* how much do they inflate the score?            (metric on all vs. leak-free evaluation files)
* which easy samples have no known explanation?  (suspects, with their closest train image)
* which flagged copies carry a different label?  (label conflicts - usually label noise)

Losses can cover train files too; those become the reference for "too easy".
"""

from __future__ import annotations

import csv
import io
import json
import os
from dataclasses import asdict, dataclass, field
from statistics import mean, median
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .ledger import CONFIRMED, HINTS, SUSPECTED, FingerprintError, no_leak_flags

if TYPE_CHECKING:  # pragma: no cover
    from .ledger import DatasetVersion

Scores = Union[str, Mapping[str, float], Iterable[Tuple[str, float]]]
KEY_COLUMNS = ("path", "uri", "file", "filename", "file_path", "source_path", "image", "image_path", "sample_id", "id")
MIN_TRAIN_REFERENCE = 20
MAX_COMPARE = 20_000_000  # suspect x train hash comparisons for the nearest-image search


def read_scores(
    path: str, key_col: Optional[str] = None, loss_col: str = "loss", correct_col: Optional[str] = None
) -> Tuple[Dict[str, float], Optional[Dict[str, float]]]:
    """Per-sample scores from .csv / .tsv / .jsonl / .json -> ({key: loss}, {key: correct} or None).

    .json may be {key: loss} or a list of objects. The key column defaults to the first of
    path, uri, file, filename, file_path, source_path, image, image_path, sample_id, id."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items()}, None
        rows = list(data)
    elif ext in (".jsonl", ".ndjson"):
        rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    else:
        rows = list(csv.DictReader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else ","))
    if not rows:
        return {}, None
    cols = set(rows[0])
    key = key_col or next((c for c in KEY_COLUMNS if c in cols), None)
    if not key or key not in cols:
        raise FingerprintError(f"{path}: no key column (looked for {key_col or ', '.join(KEY_COLUMNS)}; found {sorted(cols)})")
    if loss_col not in cols:
        raise FingerprintError(f"{path}: no '{loss_col}' column (found {sorted(cols)})")
    if correct_col and correct_col not in cols:
        raise FingerprintError(f"{path}: no '{correct_col}' column (found {sorted(cols)})")
    losses: Dict[str, float] = {}
    correct: Optional[Dict[str, float]] = {} if correct_col else None
    for r in rows:
        if r.get(loss_col) in (None, ""):
            continue
        k = str(r[key])
        losses[k] = float(r[loss_col])
        if correct is not None and r.get(correct_col) not in (None, ""):
            v = r[correct_col]
            if isinstance(v, str):
                v = {"true": 1.0, "false": 0.0}.get(v.strip().lower(), v)
            correct[k] = float(v)
    return losses, correct


def _as_dict(x: Union[Mapping[str, float], Iterable[Tuple[str, float]], None]) -> Dict[str, float]:
    if x is None:
        return {}
    if isinstance(x, Mapping):
        return {str(k): float(v) for k, v in x.items()}
    return {str(k): float(v) for k, v in x}


class _Resolver:
    """Map whatever key a trainer logged (absolute path, URI, relative path, file name) to an index row."""

    def __init__(self, ds: "DatasetVersion"):
        loc = ds.data_location
        self.exact: Dict[str, Dict[str, Any]] = {}
        self.by_source: Dict[str, Dict[str, Any]] = {}
        names: Dict[str, List[Dict[str, Any]]] = {}
        for r in ds.records():
            for k in (loc.uri(r["path"]), r["path"], r["source_path"], r.get("rest")):
                if k:
                    self.exact.setdefault(_norm(k), r)
            self.by_source.setdefault(_norm(r["source_path"]), r)
            if r.get("rest"):
                self.by_source.setdefault(_norm(r["rest"]), r)
            names.setdefault(os.path.basename(r["source_path"]), []).append(r)
        self.by_name = {n: rs[0] for n, rs in names.items() if len(rs) == 1}

    def __call__(self, key: str) -> Optional[Dict[str, Any]]:
        k = _norm(key)
        if k in self.exact:
            return self.exact[k]
        parts = k.split("/")
        for i in range(1, len(parts)):  # /data/coco/val2017/x.jpg -> val2017/x.jpg
            hit = self.by_source.get("/".join(parts[i:]))
            if hit:
                return hit
        return self.by_name.get(parts[-1])


def _norm(k: str) -> str:
    k = k.replace("\\", "/")
    while k.startswith("./"):
        k = k[2:]
    return k


def _p_lower(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """P(a sample from a has a lower loss than one from b), ties count half (Mann-Whitney AUROC)."""
    if not a or not b:
        return None
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for t in range(i, j + 1):
            ranks[t] = (i + j) / 2 + 1
        i = j + 1
    r_a = sum(rk for rk, (_, g) in zip(ranks, allv) if g == 0)
    u_greater = r_a - len(a) * (len(a) + 1) / 2  # pairs where a > b (+ ties / 2)
    return round(1 - u_greater / (len(a) * len(b)), 4)


def _quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _stats(xs: Sequence[float], threshold: float) -> Dict[str, Any]:
    if not xs:
        return {"files": 0}
    easy = sum(1 for x in xs if x <= threshold)
    return {
        "files": len(xs),
        "mean_loss": round(mean(xs), 6),
        "median_loss": round(median(xs), 6),
        "easy": easy,
        "easy_rate": round(easy / len(xs), 4),
    }


def _popcount(x: int) -> int:
    return bin(x).count("1")


@dataclass
class AuditReport:
    version: str
    threshold: float
    threshold_basis: str
    matched: Dict[str, int] = field(default_factory=dict)
    unmatched: int = 0
    unmatched_examples: List[str] = field(default_factory=list)
    groups: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # confirmed / suspected / clean
    auroc: Dict[str, Optional[float]] = field(default_factory=dict)
    score: Dict[str, Any] = field(default_factory=dict)
    suspects: List[Dict[str, Any]] = field(default_factory=list)
    label_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def render(self, limit: int = 10) -> str:
        m = ", ".join(f"{k}={v:,}" for k, v in sorted(self.matched.items())) or "none"
        lines = [f"leak audit of {self.version}", f"  matched     : {m}" + (f"   unmatched={self.unmatched:,}" if self.unmatched else "")]
        lines.append(f"  too easy    : loss <= {self.threshold:.4g}  ({self.threshold_basis})")
        for g in ("confirmed", "suspected", "clean"):
            s = self.groups.get(g) or {}
            if s.get("files"):
                lines.append(
                    f"  {g:<11} : {s['files']:>6,} files  mean loss {s['mean_loss']:.4g}  median {s['median_loss']:.4g}  "
                    f"too easy {s['easy_rate']:.0%}"
                )
        for g, v in self.auroc.items():
            if v is not None:
                lines.append(f"  separation  : {g} files have lower loss than clean ones {v:.0%} of the time (AUROC; 50% = no signal)")
        if self.score:
            s = self.score
            lines.append(
                f"  score       : all {s['all']:.4f}  without confirmed leaks {s['without_confirmed']:.4f}  "
                f"without suspected {s['without_suspected']:.4f}  (inflation {s['inflation']:+.4f})"
            )
        if self.suspects:
            lines.append(f"  suspects    : {len(self.suspects):,} too-easy files with no known leak - review these first")
            for x in self.suspects[:limit]:
                near = f"  ~ {x['nearest_train']} (dHash {x['nearest_distance']})" if x.get("nearest_train") else ""
                lines.append(f"      {x['loss']:.4g}  {x['source_path']}{near}")
        if self.label_conflicts:
            lines.append(f"  conflicts   : {len(self.label_conflicts):,} leaked copies have a different label than their train match")
            for x in self.label_conflicts[:limit]:
                lines.append(f"      {x['source_path']} ({x['label']}) ~ {x['train_match']} ({x['train_label']})")
        for n in self.notes:
            lines.append(f"  ! {n}")
        return "\n".join(lines)


def audit_losses(
    ds: "DatasetVersion",
    losses: Scores,
    correct: Union[Mapping[str, float], Iterable[Tuple[str, float]], None] = None,
    train_losses: Union[Mapping[str, float], Iterable[Tuple[str, float]], None] = None,
    threshold: Optional[float] = None,
    quantile: float = 0.05,
    limit: int = 50,
    nearest: bool = True,
    key_col: Optional[str] = None,
    loss_col: str = "loss",
    correct_col: Optional[str] = None,
) -> AuditReport:
    """Join per-sample losses with the version's leak flags.

    losses: {key: loss}, (key, loss) pairs, or a .csv/.tsv/.jsonl/.json file (see read_scores).
        Keys may be absolute paths, URIs, dataset-relative paths or unique file names. Losses for
        train files are used as the "too easy" reference.
    correct: optional per-sample metric (1/0 accuracy, IoU, ...) to measure score inflation.
    train_losses: extra train-file losses if they are logged separately.
    threshold: loss at or below which a val/test sample counts as too easy. Default: the median
        train loss (>= 20 train samples), else the `quantile` of val/test losses.
    nearest: for unexplained easy samples, search the closest train image by perceptual hash
        (needs a version committed with near_duplicates)."""
    if not ds.has_leak_flags:
        raise FingerprintError(no_leak_flags(ds.version, "audit"))
    if isinstance(losses, str):
        losses, from_file = read_scores(losses, key_col, loss_col, correct_col)
        if correct is None:
            correct = from_file
    scores, right, extra_train = _as_dict(losses), _as_dict(correct), _as_dict(train_losses)
    resolve = _Resolver(ds)
    matched: Dict[str, int] = {}
    unmatched: List[str] = []
    train: List[float] = []
    evals: List[Tuple[Dict[str, Any], float, Optional[float]]] = []
    for k, v in list(scores.items()) + list(extra_train.items()):
        r = resolve(k)
        if r is None:
            unmatched.append(k)
            continue
        matched[r["split"]] = matched.get(r["split"], 0) + 1
        if r["split"] == "train":
            train.append(v)
        elif r["split"] != "shared":
            evals.append((r, v, right.get(k)))
    if not evals:
        raise FingerprintError(f"no val/test losses matched {ds.version} ({len(unmatched):,} keys unmatched, e.g. {unmatched[:3]})")

    notes: List[str] = []
    if threshold is not None:
        basis = "given"
    elif len(train) >= MIN_TRAIN_REFERENCE:
        threshold, basis = median(train), f"median loss of {len(train):,} train files"
    else:
        threshold, basis = _quantile([v for _, v, _ in evals], quantile), f"lowest {quantile:.0%} of val/test losses"
        notes.append("no train losses given - 'too easy' is relative to val/test only; pass train-file losses for a real reference")

    def group(r: Dict[str, Any]) -> str:
        t = set(r.get("leak") or ())
        return "confirmed" if t & set(CONFIRMED) else ("suspected" if t & set(SUSPECTED + HINTS) else "clean")

    by_g: Dict[str, List[float]] = {"confirmed": [], "suspected": [], "clean": []}
    for r, v, _ in evals:
        by_g[group(r)].append(v)
    rep = AuditReport(
        version=ds.version,
        threshold=round(float(threshold), 6),
        threshold_basis=basis,
        matched=matched,
        unmatched=len(unmatched),
        unmatched_examples=unmatched[:5],
        groups={g: _stats(xs, threshold) for g, xs in by_g.items()},
        auroc={g: _p_lower(by_g[g], by_g["clean"]) for g in ("confirmed", "suspected") if by_g[g]},
        notes=notes,
    )
    if not by_g["confirmed"] and not by_g["suspected"]:
        notes.append("no flagged val/test files among the matched losses - nothing to separate")

    scored = [(group(r), c) for r, _, c in evals if c is not None]
    if scored:

        def avg(keep: Iterable[str]) -> float:
            xs = [c for g, c in scored if g in keep]
            return round(mean(xs), 6) if xs else float("nan")

        rep.score = {
            "files": len(scored),
            "all": avg(("confirmed", "suspected", "clean")),
            "without_confirmed": avg(("suspected", "clean")),
            "without_suspected": avg(("clean",)),
        }
        rep.score["inflation"] = round(rep.score["all"] - rep.score["without_suspected"], 6)

    # unexplained easy samples, closest train image first
    easy = sorted(((r, v) for r, v, _ in evals if group(r) == "clean" and v <= threshold), key=lambda x: x[1])[:limit]
    train_h = [(int(r["meta"]["dhash"], 16), r["source_path"]) for r in ds.records("train") if (r.get("meta") or {}).get("dhash")]
    search = nearest and train_h and len(easy) * len(train_h) <= MAX_COMPARE
    if nearest and easy and not train_h:
        notes.append("no perceptual hashes stored - commit with near_duplicates=True to see each suspect's closest train image")
    elif nearest and easy and not search:
        notes.append(f"closest-image search skipped ({len(easy):,} x {len(train_h):,} comparisons); lower limit=")
    for r, v in easy:
        x: Dict[str, Any] = {"source_path": r["source_path"], "split": r["split"], "label": r.get("label"), "loss": round(v, 6)}
        h = (r.get("meta") or {}).get("dhash")
        if search and h:
            hv = int(h, 16)
            d, p = min((_popcount(hv ^ th), tp) for th, tp in train_h)
            x["nearest_train"], x["nearest_distance"] = p, d
        rep.suspects.append(x)

    train_label = {r["source_path"]: r.get("label") for r in ds.records("train")}
    for r, v, _ in evals:
        if r.get("label") is None:
            continue
        for m in r.get("leak_match") or ():
            if m in train_label and train_label[m] is not None and train_label[m] != r["label"]:
                rep.label_conflicts.append(
                    {"source_path": r["source_path"], "label": r["label"], "train_match": m, "train_label": train_label[m], "loss": round(v, 6)}
                )
                break
    return rep
