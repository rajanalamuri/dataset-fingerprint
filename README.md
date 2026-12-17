<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
    <img src="docs/assets/hero-light.svg" alt="dataset-fingerprint: a lockfile for your training data" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/rajanalamuri/dataset-fingerprint/actions/workflows/ci.yml"><img src="https://github.com/rajanalamuri/dataset-fingerprint/actions/workflows/ci.yml/badge.svg?branch=main&event=push" alt="ci"></a>
  <a href="https://github.com/rajanalamuri/dataset-fingerprint/actions/workflows/security.yml"><img src="https://github.com/rajanalamuri/dataset-fingerprint/actions/workflows/security.yml/badge.svg?branch=main&event=push" alt="security"></a>
  <a href="https://pypi.org/project/dataset-fingerprint/"><img src="https://img.shields.io/pypi/v/dataset-fingerprint?color=101418" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.24447086"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24447086.svg" alt="DOI"></a>
  <img src="https://img.shields.io/badge/python-3.9%E2%80%933.13-101418" alt="python 3.9-3.13">
  <img src="https://img.shields.io/badge/dependencies-zero-ffd84a" alt="zero dependencies">
  <img src="https://img.shields.io/badge/license-Apache%202.0-101418" alt="Apache 2.0">
</p>

# dataset-fingerprint

**A lockfile for your training data.** Every dataset version gets a fingerprint: a manifest describing exactly which bytes were in it, how it was split, where it came from, and which models were trained on it. It works for any modality (video, frames, audio, images, radar, lidar, IMU, text, tabular, time series) on any storage (local, S3, Azure, GCS, Databricks, HDFS, HF…).

```bash
pip install dataset-fingerprint             # zero dependencies: local disks, Databricks /Volumes + /dbfs
pip install "dataset-fingerprint[s3]"       # + S3 / MinIO / R2        [azure] [gcs] [databricks] [hf] [cloud] [all]
```

```python
import dataset_fingerprint as fp

v  = fp.commit("s3://raw/drives", "s3://ml/ledgers/drives", message="added 3 batches")  # version
ds = fp.load("s3://ml/ledgers/drives", "prod")                                         # retrieve (tag or 1.2.0)
ds.files("train"); ds.samples("val"); ds.to_torch("train", loader)                     # use
fp.record_training("model-v1", [ds], {"acc": 0.94}, recipe={"hflip": 0.5}, seed=42)    # trace
```

No server, no database, no account. A version is a folder of small files next to your data.

---

## The idea

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/concept-dark.svg">
  <img src="docs/assets/concept-light.svg" alt="How it works: every file is hashed into an index, whole recordings are assigned to one split, a small manifest with a single fingerprint is sealed, the model stores that fingerprint, and verify names the exact file that changed later." width="100%">
</picture>

**Version the description, not the data.** Blobs stay where they are. Each version is an immutable folder:

```
<ledger root>/                      local · s3:// · az:// · abfss:// · gs:// · dbfs:/ · /Volumes/… · hdfs:// · hf://
├── ledger.json   tags.json
├── objects/ab/cdef….png            ← only in mode="cas" (deduplicated across versions)
├── drives-v1.0.0/
│   ├── manifest.json               ← the contract: fingerprint, split checksums, lineage, parents, stats, quality
│   ├── index.jsonl.gz              ← one row per file: path, split, label, size, sha256, modality, sensor meta
│   ├── splits/train.txt            ← ready-made file lists (absolute URIs)
│   └── usage.jsonl                 ← every model trained on it (metrics, recipe, seed)
└── drives-v1.1.0/ …
```

- **Fingerprint** = a hash over every file's path, split and SHA-256. If any byte, file, rename or split assignment changes, the fingerprint changes.
- **Retrieval** = read one manifest, read one index, then stream files straight from storage into your loader.
- **Traceability** = models store `ds.lock()` (version + fingerprint + split checksums + manifest URI). `fp.load_lock(lock)` reopens the exact data later, and refuses if the ledger was altered.

| Mode | Data | When |
|---|---|---|
| `reference` (default) | stays in place, zero copy; `verify()` detects drift | write-once raw prefixes (best with S3 Object Lock / bucket versioning) |
| `cas` | content-addressed snapshot; identical files stored once across all versions | sources that change in place |
| `copy` / `hardlink` | per-version snapshot | small datasets, local disks |

## Works for every ML task

| Task | Layout it understands | What it guarantees |
|---|---|---|
| **Classification** | `train/cat/1.jpg`, `0/…9/` | labels + class balance per split |
| **Detection / segmentation** | `images/x.jpg` + `labels/x.txt` / `masks/x.png`; COCO `instances_train2017.json`, `train2017/` | image and annotation always in the same split; `label_format="yolo"` reports objects per class per split |
| **Video / frames** | `seq_014/frame_000123.png` (video divided at a fixed fps) | a sequence never straddles splits; frame counts per sequence |
| **Multi-sensor** (AV, robotics, wearables) | `drive_03/{camera,radar,imu,lidar,gnss,can,mic}/…` | a recording stays in one split; sensors stay time-synced |
| **Audio / speech** | `speaker_07/utt_3.wav`, `train/…` | duration, sample rate; `group_by="parent"` keeps a speaker in one split |
| **NLP** | `train.jsonl`, `dev.csv`, HF `test-0001-of-0004.parquet` | record-level label balance; **flags the same sentence in train and test** |
| **Time-series forecasting** | `2026-05-08/imu.csv`, epoch filenames, timestamp columns | `split="temporal"`: past → train, future → test; overlap check; row-level cutoffs for one long series |
| **Tabular** | csv / parquet | rows, columns, record overlap |

Sensor folders set the modality even for generic files (`radar_front/0001.bin` → radar, `imu0/data.npy` → imu). Add your own with `fp.register_sensor("sonar", "sonar", "sss")`, `fp.register_rule("radar", "*.rdc")` or `--modality radar='*/mmwave/**'`.

## Leakage checks (built in, on every commit)

| Check | Catches |
|---|---|
| auto grouping (`group_by="auto"`) | frames, recordings, sensor streams, image+label pairs, augmented copies, takes/parts of one source clip split apart |
| augmentation detection (`img_001_hflip.png`, `utt3_speed1.1.wav`, `aug/`, `synthetic/`) | an augmented copy in a different split than its original; augmented data in val/test |
| exact duplicates | the same file content in two splits |
| near-duplicates (`near_duplicates=True`, needs Pillow) | the same picture re-encoded, resized or colour-shifted in two splits (64-bit dHash, exact Hamming search) |
| record overlap (text/csv/jsonl) | the same normalised sentence/row in train and val/test |
| parent check (derived datasets) | training files copied or augmented from a parent's val/test split |
| temporal check | training window overlapping the test period |
| split drift (diff) | files that moved split between versions (e.g. test → train) |

Warnings are logged and stored in `manifest.quality` and `manifest.lineage.warnings`. Set `augmentation="error"` to fail CI on augmentation leaks.

### Leak rate and effective test size

Every commit reports one number you can check by hand:

```
leak rate   : 1.00%  test 100/10,000 (effective 9,900)
suspected   : 1.00% incl. near-duplicates
```

**Leak rate** = val/test files that are byte copies of a train file, augmentations of the same file, or overlap train
in time ÷ all val/test files. Counts by split and by reason are in the manifest (`quality.leakage`); every flagged
file carries its reasons and the train files it matches in the index (`ds.leaks()`, `fingerprint leaks`).
**Effective size** is the test set left once they are removed. **Suspected rate** adds perceptual near-duplicates,
which are likely but not proven. Text and tables also get a record-level rate (rows/sentences also in train).

Fail CI above a threshold:

```bash
fingerprint commit ./data --near-dups --max-leak-rate 0.5%
```

### Per-sample flags for training-side tools

Each flagged val/test file carries `leak` (why) and `leak_match` (which train files), so a trainer, a per-sample
loss logger or a data-curation UI can tag, drop or re-weight exactly those samples:

```python
ds.leaks("test")                               # [{'uri', 'leak': ['exact_copy'], 'leak_match': ['train/cat/3.png'], ...}]
ds.samples("val")                              # flagged samples carry 'leak' / 'leak_match' next to label and meta
ds.to_torch("test", exclude_leaks=True)        # evaluate on what's left: confirmed leaks removed
ds.files("test", exclude_leaks="suspected")    # also drop near-duplicates and recordings shared with train
```

```bash
fingerprint leaks prod --split val > val_leaks.csv          # uri, source_path, split, label, leak, leak_match
fingerprint files prod --split test --exclude-leaks         # leak-free test list
```

### After training: do the leaks show up in the loss?

A val/test sample that leaked from train tends to be *too easy*: its loss sits down with the training losses.
`audit` joins a model's per-sample losses with the leak flags. It accepts losses from any trainer as a
dict or a `.csv` / `.jsonl` file keyed by path, URI or file name; train rows become the reference for "too easy".

```python
rep = ds.audit("per_sample_loss.csv", correct_col="correct")   # or ds.audit({path: loss}, correct={path: 1/0})
print(rep.render())
```

Example output (illustrative numbers):

```
leak audit of drives-v1.2.0
  matched     : test=10,000   train=50,000
  too easy    : loss <= 0.031  (median loss of 50,000 train files)
  confirmed   :    100 files  mean loss 0.012  median 0.004  too easy 91%
  clean       :  9,900 files  mean loss 0.84   median 0.41   too easy 6%
  separation  : confirmed files have lower loss than clean ones 96% of the time (AUROC; 50% = no signal)
  score       : all 0.9120  without confirmed leaks 0.9111  without suspected 0.9109  (inflation +0.0011)
  suspects    : 50 too-easy files with no known leak - review these first
      0.0002  test/seq_0193/000412.png  ~ train/seq_0192/000977.png (dHash 6)
  conflicts   : 3 leaked copies have a different label than their train match
```

- **separation**: whether this model actually exploits the known leaks.
- **score / inflation**: the metric on all val/test files vs. the leak-free ones, which is the number to report.
- **suspects**: too-easy files nothing explains yet, each with its closest train image (needs `--near-dups` at commit).
  This is where leaks that hashes can't prove (the next frame, the same scene) show up.
- **conflicts**: a copy of a train file with a different label is usually label noise, not a leak.

```bash
fingerprint audit prod --losses per_sample_loss.csv --correct-col correct --max-inflation 0.5%   # exit 1 → CI gate
```

## Data added, derived and augmented

```python
raw = lg.commit("s3://raw/drives", message="batch 05-10")                # 1.1.0 → 1.2.0 automatically

# offline augmentation / filtering / relabelling = a derived dataset with parents
aug = fp.commit("s3://aug/drives", "s3://ml/ledgers/drives-aug",
                parents=[raw, {"type": "delta", "table": "main.ml.labels", "version": 42}],
                transformations=[{"name": "hflip"}, {"name": "rain", "p": 0.3}])
aug.trace()           # full ancestry tree
aug.check_lineage()   # ["stale: derived from drives-v1.2.0, parent now at drives-v1.3.0"]

# on-the-fly augmentation isn't in the data, so it goes in the training record
fp.record_training("model-v4", [raw, aug, text_ds], {"mAP": 0.61},
                   recipe={"random_crop": 0.5, "specaugment": True}, seed=1234)
```

**Automatic semantic versions** (`bump="auto"`):

| Change | Version bump |
|---|---|
| new modality/sensor | major |
| files added | minor |
| removals/fixes | patch |
| nothing changed | no new version (CI-safe) |

**Tags**: `lg.tag("1.2.0", "prod")` → `fp.load(root, "prod")`, with tag history kept.

## Time-series forecasting

```python
fp.commit("s3://iot/load", L, split="temporal", probe=True)                    # 80/10/10 by time
fp.commit("s3://iot/load", L, time_cutoffs={"val": "2026-05-01", "test": "2026-05-15"})
fp.commit("./one_series", L, split="none",                                       # one long CSV
          row_split={"column": "timestamp", "val_from": "2026-05-01", "test_from": "2026-05-15"})
ds.split_for_time(row["timestamp"])   # -> 'train' | 'val' | 'test' inside your loader
```

Time comes from timestamp columns (`--probe`; ns/µs/ms/s epochs or ISO), dates or epochs in paths, or local mtimes.

## CLI

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-dark.svg">
  <img src="docs/assets/cli-light.svg" alt="Terminal demo: install, commit an S3 dataset, tag it prod, verify catches a modified file" width="100%">
</picture>

```bash
export FINGERPRINT_ROOT=s3://ml/ledgers/drives
fingerprint commit s3://raw/drives -n drives -m "batch 05-10" -t "dropped frames with gaps > 5s" --probe
fingerprint commit s3://aug/drives -L s3://ml/ledgers/drives-aug --parent s3://ml/ledgers/drives@1.2.0
fingerprint log | show prod | diff 1.1.0 1.2.0 | lineage | tags
fingerprint tag prod 1.2.0 -m "shipped with model-v4"
fingerprint verify prod --sample 0.05        # exit 1 on failure → CI gate   (--quick: size only)
fingerprint checkout prod ./data --split val --mode hardlink
fingerprint files prod --split train > train.txt
fingerprint leaks prod --format jsonl         # per-file leak flags + train matches
fingerprint audit prod --losses losses.csv    # post-training: do leaked files look too easy?
fingerprint lock prod                         # JSON to store with the model
```

## Integrations

- **PyTorch**: `ds.to_torch("train", loader=lambda f, rec: decode(f.read()))`
- **MLflow**: `ds.log_mlflow()` logs tags plus `dataset_lock.json`
- **Feature stores / W&B / anything**: `ds.tags_dict()` gives `{dataset, dataset_version, dataset_fingerprint}`. Write it into feature-table properties so features trace back to raw data.
- **CI**: `commit` is idempotent; `verify` exits non-zero; commits are protected against two jobs writing the same version.

## Storage

| URI | Extra | Notes |
|---|---|---|
| `/path`, `/Volumes/…`, `/dbfs/…` | – | local + Databricks clusters |
| `dbfs:/…` | `databricks` | FUSE on-cluster, REST off-cluster (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`) |
| `s3://` | `s3` | `AWS_ENDPOINT_URL` for MinIO / R2 / Ceph |
| `az://`, `abfs://`, `abfss://` | `azure` | `storage_options={"account_name": …}` or a connection string |
| `gs://` | `gcs` | |
| `hf://`, `hdfs://`, `sftp://`, … | `hf` / any fsspec driver | |

Source and ledger can be on different clouds. Big buckets are listed in parallel per prefix, and re-commits only re-hash files whose ETag/mtime changed.

## Where it fits

Upstream of a feature store, alongside your experiment tracker. If you outgrow it (hundreds of interdependent versions, collaborative labelling), the manifests remain plain JSON you can migrate.

## Benchmarks

Run on **MNIST**, **Fashion-MNIST** (70,000 images each), **CIFAR-10**, **UCI HAR**, **ESC-50**, four text benchmarks and the full **COCO 2017** annotation set (122,224 files,
886,282 objects) plus real COCO images. Every number is cross-checked against ground truth computed independently
of dataset-fingerprint. Full report and how to reproduce it: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| 70,000 files, 2 vCPUs | MNIST | Fashion-MNIST |
|---|---:|---:|
| First commit | 23.3 s | 22.9 s |
| Re-commit, nothing changed | 8.1 s | 7.2 s |
| `verify` full re-hash / 5 % sample | 5.7 s / 0.24 s | 5.5 s / 0.38 s |
| One-pixel edit caught · augmentation leak flagged | ✅ · ✅ | ✅ · ✅ |
| Exact train/test duplicates found (= ground truth) | 0 | 0 |

| COCO 2017 annotations, 122,224 files | |
|---|---:|
| First commit (hash + count 886k objects by class) / re-commit, no change | 35.1 s / 23.4 s |
| `verify` full / 5 % sample | 9.9 s / 0.88 s |
| Val objects vs official `instances_val2017.json` (non-crowd) | 36,335 = 36,335 ✅ |
| Edited box caught · copied val label in train flagged · image+label pairs kept together | ✅ · ✅ · ✅ |

| CIFAR-10 near-duplicates (`near_duplicates=4`), vs the ciFAIR list | |
|---|---:|
| Test images flagged / in ciFAIR's list / confirmed by eye but missing from it | 91 / 63 / 24 |
| Flags that are real train/test leaks | 87 / 91 (96 %) |
| Recall of ciFAIR's 286 (CNN + manual review) | 22 % at ≤ 4 · 54 % at ≤ 8 |
| Commit of 60,000 PNGs without / with the check / warm re-commit | 7.5 s / 35.8 s / 10.6 s |

| Leak rate | MNIST | Fashion | CIFAR-10 |
|---|---:|---:|---:|
| As published (confirmed) | 0.00 % | 0.00 % | 0.00 % (0.91 % suspected, 0.87 % confirmed by eye) |
| With 100 planted leaks (50 copies, 50 flips) | 1.00 % ✅ | 1.00 % ✅ | |

### Does it matter? What the leaks it targets cost

| Data | Leaky split | Clean split | |
|---|---:|---:|---|
| UCI HAR sensors, random forest | 97.7 % (random windows) | 93.2 % (by subject) | 3× fewer errors reported |
| ESC-50 audio, logistic regression | 63.8 % (random files) | 54.7 % (by source clip) | +9 points; 4 sources also straddle the official folds |
| CIFAR-10, 310 duplicated test images, 1-NN | 96.5 % (duplicates in train) | 64.8 % (removed) | memorising model: +32 points |
| same images, small CNN | 97.3 % | 96.6 % | regularised model: < 1 point |
| TREC-6 text | 11 of 500 test questions also in train (2.2 %) | | AG News, SST: ≤ 0.14 % |

dataset-fingerprint's default split keeps subjects and source clips together, and flags them when a given split doesn't.
Details: [benchmarks/RESULTS.md](benchmarks/RESULTS.md#does-the-leakage-matter-four-domains).

## Quality

Unit, integration (S3, Azure, GCS emulators) and security test suites run in CI on Linux for Python 3.9–3.13 (plus Windows); macOS runs locally before each release ([results](docs/local-tests.md)), alongside bandit, CodeQL, pip-audit, gitleaks and OpenSSF Scorecard. Releases are built once, carry provenance attestations, and go out through PyPI Trusted Publishing. See [SECURITY.md](SECURITY.md) for the threat model.

## Citing

If dataset-fingerprint helps your work, please cite it. GitHub's **"Cite this repository"** button uses [`CITATION.cff`](CITATION.cff),
and every release is archived on Zenodo. Cite [10.5281/zenodo.24447086](https://doi.org/10.5281/zenodo.24447086) for the project, which always resolves to the latest version.

```bibtex
@software{alamuri_dataset-fingerprint,
  author  = {Alamuri, Raj},
  title   = {dataset-fingerprint: a lockfile for training data},
  url     = {https://github.com/rajanalamuri/dataset-fingerprint},
  doi     = {10.5281/zenodo.24447086},
  version = {0.2.0},
  year    = {2026}
}
```

Apache License 2.0 © Raj Alamuri · Alpha
