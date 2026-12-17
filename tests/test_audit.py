import json
import random
from pathlib import Path

import pytest

from dataset_fingerprint import FingerprintError, Ledger
from dataset_fingerprint.audit import _p_lower, read_scores
from dataset_fingerprint.cli import main


def _w(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture
def leaky(tmp_path):
    """train/cat 0..29, test/cat 100..119 + an exact copy, an augmentation, a relabelled copy, a shared recording."""
    src = tmp_path / "d"
    for i in range(30):
        _w(src / "train" / "cat" / f"img_{i}.png", b"train%d" % i)
    for i in range(100, 120):
        _w(src / "test" / "cat" / f"img_{i}.png", b"test%d" % i)
    _w(src / "test" / "cat" / "copy.png", b"train3")  # exact copy, same label
    _w(src / "test" / "dog" / "relabelled.png", b"train4")  # exact copy, different label
    _w(src / "train" / "cat" / "img_105_hflip.png", b"flipped105")  # augmentation of a test file
    v = Ledger(str(tmp_path / "l")).commit(str(src), quiet=True, cache=False)
    return src, v


def test_commit_stores_per_file_flags_and_matches(leaky):
    _, v = leaky
    assert v.has_leak_flags
    flagged = {r["source_path"]: r for r in v.records("test") if r.get("leak")}
    assert set(flagged) == {"test/cat/copy.png", "test/dog/relabelled.png", "test/cat/img_105.png"}
    assert flagged["test/cat/copy.png"]["leak"] == ["exact_copy"]
    assert flagged["test/cat/copy.png"]["leak_match"] == ["train/cat/img_3.png"]
    assert flagged["test/cat/img_105.png"]["leak"] == ["augmented_copy"]
    assert flagged["test/cat/img_105.png"]["leak_match"] == ["train/cat/img_105_hflip.png"]
    assert not any(r.get("leak") for r in v.records("train"))
    # flags don't change identity: fingerprint/split checksums hash (path, sha256) only
    assert v.index_tampered() == []


def test_exclude_leaks_gives_a_trustworthy_eval_set(leaky):
    _, v = leaky
    assert len(v.files("test")) == 22
    assert len(v.files("test", exclude_leaks=True)) == 19
    assert len(v.records("test", exclude_leaks="suspected")) == 19
    tagged = [s for s in v.samples("test") if "leak" in s]
    assert len(tagged) == 3 and all(s["leak_match"] for s in tagged)
    rows = v.leaks(level="confirmed")
    assert {r["source_path"] for r in rows} == {"test/cat/copy.png", "test/dog/relabelled.png", "test/cat/img_105.png"}
    assert v.leaks("train") == []
    with pytest.raises(FingerprintError, match="leak level"):
        v.files("test", exclude_leaks="maybe")


def test_shared_recording_is_a_hint_only_excluded_at_suspected(tmp_path):
    src = tmp_path / "d"
    for sp, seqs in (("train", ("seq01", "seq02")), ("test", ("seq01", "seq09"))):
        for s in seqs:
            for f in range(1, 11):
                _w(src / sp / s / f"{f:06d}.png", f"{sp}{s}{f}".encode())
    v = Ledger(str(tmp_path / "l")).commit(str(src), quiet=True, cache=False, label_from="none")
    hits = v.leaks("test")
    assert len(hits) == 10 and all(h["leak"] == ["same_recording"] and h["leak_match"] == ["seq01"] for h in hits)
    assert v.leaks("test", level="confirmed") == []
    assert len(v.files("test", exclude_leaks=True)) == 20
    assert len(v.files("test", exclude_leaks="suspected")) == 10


def test_versions_without_flags_refuse_clearly(leaky):
    _, v = leaky
    del v.manifest["quality"]["leakage"]["flags_in_index"]
    assert v.files("test")  # plain access still works
    for call in (lambda: v.files("test", exclude_leaks=True), lambda: v.leaks(), lambda: v.audit({"a": 1.0})):
        with pytest.raises(FingerprintError, match="re-commit"):
            call()


def _losses(v, src, easy_clean=("test/cat/img_110.png",)):
    rnd = random.Random(0)
    out, correct = {}, {}
    for r in v.records():
        key = str(src / r["source_path"])  # absolute local paths, like a training script would log
        if r["split"] == "train":
            out[key] = rnd.uniform(0.05, 0.3)
        elif r.get("leak") or r["source_path"] in easy_clean:
            out[key] = rnd.uniform(0.0, 0.02)
            correct[key] = 1.0
        else:
            out[key] = rnd.uniform(0.6, 2.0)
            correct[key] = float(rnd.random() < 0.5)
    return out, correct


def test_audit_separates_leaks_and_measures_inflation(leaky):
    src, v = leaky
    losses, correct = _losses(v, src)
    losses["/elsewhere/not-in-dataset.png"] = 0.5
    rep = v.audit(losses, correct=correct)
    assert rep.matched == {"train": 31, "test": 22} and rep.unmatched == 1
    assert "median loss of 31 train" in rep.threshold_basis
    assert rep.groups["confirmed"]["files"] == 3 and rep.groups["confirmed"]["easy_rate"] == 1.0
    assert rep.auroc["confirmed"] > 0.9  # not 1.0: the one easy clean file is as low as the leaks
    s = rep.score
    assert s["all"] > s["without_confirmed"] and s["inflation"] > 0
    assert [x["source_path"] for x in rep.suspects] == ["test/cat/img_110.png"]
    assert rep.label_conflicts == [
        {
            "source_path": "test/dog/relabelled.png",
            "label": "dog",
            "train_match": "train/cat/img_4.png",
            "train_label": "cat",
            "loss": rep.label_conflicts[0]["loss"],
        }
    ]
    text = rep.render()
    assert "separation" in text and "inflation" in text and "img_110.png" in text and "different label" in text
    json.dumps(rep.to_dict())


def test_audit_without_train_losses_is_relative_and_says_so(leaky):
    src, v = leaky
    losses, _ = _losses(v, src)
    evals = {k: x for k, x in losses.items() if "test" in Path(k).parts}
    rep = v.audit(evals, quantile=0.2)
    assert "val/test" in rep.threshold_basis and any("relative" in n for n in rep.notes)
    with pytest.raises(FingerprintError, match="no val/test losses matched"):
        v.audit({"nope.png": 1.0})


def test_keys_resolve_by_uri_relative_path_and_unique_name(leaky):
    _, v = leaky
    uri = v.files("test")[0]
    rep = v.audit({uri: 1.0, "test/cat/img_101.png": 1.0, "img_102.png": 1.0, "C:\\data\\test\\cat\\img_103.png": 1.0}, threshold=0.1)
    assert rep.matched == {"test": 4} and rep.unmatched == 0


def test_read_scores_formats(tmp_path):
    (tmp_path / "a.csv").write_text("file,loss,correct\nx.png,0.5,true\ny.png,1.5,0\nz.png,,1\n")
    assert read_scores(str(tmp_path / "a.csv"), correct_col="correct") == ({"x.png": 0.5, "y.png": 1.5}, {"x.png": 1.0, "y.png": 0.0})
    (tmp_path / "a.tsv").write_text("sample_id\tce\nx\t0.1\n")
    assert read_scores(str(tmp_path / "a.tsv"), loss_col="ce")[0] == {"x": 0.1}
    (tmp_path / "a.jsonl").write_text('{"path": "x", "loss": 2}\n\n{"path": "y", "loss": 3}\n')
    assert read_scores(str(tmp_path / "a.jsonl"))[0] == {"x": 2.0, "y": 3.0}
    (tmp_path / "a.json").write_text('{"x": 1}')
    assert read_scores(str(tmp_path / "a.json")) == ({"x": 1.0}, None)
    (tmp_path / "b.json").write_text("[]")
    assert read_scores(str(tmp_path / "b.json")) == ({}, None)
    bad = (("q,loss\n1,2\n", {}, "no key column"), ("path,l\n1,2\n", {}, "no 'loss'"), ("path,loss\n1,2\n", {"correct_col": "c"}, "no 'c'"))
    for body, kw, msg in bad:
        (tmp_path / "bad.csv").write_text(body)
        with pytest.raises(FingerprintError, match=msg):
            read_scores(str(tmp_path / "bad.csv"), **kw)


def test_p_lower_handles_ties():
    assert _p_lower([0.1, 0.2], [1.0, 2.0]) == 1.0
    assert _p_lower([1.0], [1.0]) == 0.5
    assert _p_lower([3.0], [1.0, 2.0]) == 0.0
    assert _p_lower([], [1.0]) is None


def test_cli_leaks_files_and_audit_gate(leaky, tmp_path, capsys):
    src, v = leaky
    L = ["-L", str(tmp_path / "l")]
    assert main(["leaks", *L]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("uri,source_path") and len(out) == 4
    assert main(["leaks", *L, "--format", "jsonl", "--level", "confirmed"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3
    assert main(["files", *L, "--split", "test", "--exclude-leaks"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 19

    losses, correct = _losses(v, src)
    f = tmp_path / "losses.csv"
    f.write_text("path,loss,correct\n" + "".join(f"{k},{x},{correct.get(k, '')}\n" for k, x in losses.items()))
    assert main(["audit", *L, "--losses", str(f), "--correct-col", "correct"]) == 0
    assert "leak audit of" in capsys.readouterr().out
    assert main(["audit", *L, "--losses", str(f), "--correct-col", "correct", "--max-inflation", "0.1%"]) == 1
    capsys.readouterr()
    t = tmp_path / "train.jsonl"
    t.write_text("".join(json.dumps({"path": k, "loss": x}) + "\n" for k, x in losses.items() if "train" in Path(k).parts))
    assert main(["audit", *L, "--losses", str(f), "--train-losses", str(t), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["matched"]["train"] == 62  # same train files counted from both inputs


def test_suspects_get_their_closest_train_image(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    def img(seed):
        rnd = random.Random(seed)
        im = Image.new("RGB", (8, 8))
        im.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(64)])
        return im.resize((64, 64), Image.BICUBIC)

    src = tmp_path / "d"
    for sp, rng in (("train", range(10)), ("test", range(100, 110))):
        (src / sp).mkdir(parents=True)
        for i in rng:
            img(i).save(src / sp / f"{i}.png")
    v = Ledger(str(tmp_path / "l")).commit(str(src), near_duplicates=True, quiet=True, cache=False)
    rep = v.audit({"test/100.png": 0.001, **{f"test/{i}.png": 2.0 for i in range(101, 110)}}, threshold=0.01)
    (s,) = rep.suspects
    assert s["source_path"] == "test/100.png" and s["nearest_train"].startswith("train/") and isinstance(s["nearest_distance"], int)

    v2 = Ledger(str(tmp_path / "l2")).commit(str(src), quiet=True, cache=False)
    rep2 = v2.audit({"test/100.png": 0.001, "test/101.png": 2.0}, threshold=0.01)
    assert "nearest_train" not in rep2.suspects[0] and any("near_duplicates=True" in n for n in rep2.notes)
