"""Freeze the family-grouped splits and pin dataset/model revisions. Run once, then commit."""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from huggingface_hub import HfApi  # noqa: E402

from src.baseline.data import DATASETS, SPLITS, assign, families, load_pool  # noqa: E402
from src.discovery import load_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--per-dataset", type=int, default=100)
ap.add_argument("--out", type=Path, default=ROOT / "data/splits/splits_v1.json")
a = ap.parse_args()
if a.out.exists():
    sys.exit(f"{a.out} exists. Splits are frozen; use a new version name.")

api = HfApi()
model = load_policy()["model_id"]
revisions = {d: api.dataset_info(d).sha for d in DATASETS}
revisions[model] = api.model_info(model).sha

pool = load_pool(revisions)
rng = random.Random(42)
keep = set()
for name in ("gsm8k", "mbpp", "humaneval"):
    ids = [x["id"] for x in pool if x["dataset"] == name]
    keep |= set(rng.sample(ids, min(a.per_dataset, len(ids))))

splits = {s: {} for s in SPLITS}                 # split -> {sample_id: family_id}
for fam in families(pool):                       # group the full pool before sampling
    splits[assign(fam)].update({i: min(fam) for i in fam if i in keep})

a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps({"revisions": revisions, "splits": splits}, indent=1, sort_keys=True))
print({s: len(v) for s, v in splits.items()})
