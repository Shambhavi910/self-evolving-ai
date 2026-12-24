"""Run the 3 static baselines on Search and Promotion. The Locked Holdout is never read."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import transformers  # noqa: E402

from src.baseline.data import load_pool  # noqa: E402
from src.baseline.logger import RunLogger, summarize  # noqa: E402
from src.baseline.runner import Runner  # noqa: E402
from src.cost_gate import SampleTrace, save_traces_jsonl  # noqa: E402
from src.discovery import load_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--splits", type=Path, default=ROOT / "data/splits/splits_v1.json")
ap.add_argument("--out", type=Path, default=ROOT / "results/baseline")
ap.add_argument("--limit", type=int, help="smoke test: N problems per split, from each dataset in turn")
a = ap.parse_args()
if not torch.cuda.is_available():
    sys.exit("Select a T4 GPU runtime.")

raw = a.splits.read_bytes()
frozen, policy = json.loads(raw), load_policy()
model_id, seed = policy["model_id"], policy["seed"]
revision = frozen["revisions"][model_id]
if not all(frozen["splits"][s] for s in ("search", "promotion")):
    sys.exit("Search or Promotion split is empty; check the splits file.")
pool = {x["id"]: x for x in load_pool(frozen["revisions"])}

tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id, revision=revision, torch_dtype=torch.float16).cuda().eval()
runner = Runner(model, tok)
warm = dict(policy["profiles"]["low_budget"], max_new_tokens=16)
runner.generate({"prompt": "What is 2+2?"}, warm, seed)     # warmup, not logged

code = b"".join(p.read_bytes() for p in
                sorted([*(ROOT / "src/baseline").glob("*.py"), Path(__file__).resolve()]))
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
env = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
       "transformers": transformers.__version__, "python": platform.python_version(),
       "git_commit": commit, "model_revision": revision}

log = RunLogger(a.out / "runs.sqlite")
metrics, traces = {}, {"search": [], "promotion": []}
for name, profile in policy["profiles"].items():
    for split in ("search", "promotion"):
        members = frozen["splits"][split]
        ids = sorted(members, key=lambda i: hashlib.sha256(i.encode()).hexdigest())   # mixes datasets
        ids = ids[:a.limit]
        key = json.dumps([name, profile, seed, revision, split], sort_keys=True).encode() + raw + code
        run_id = f"{name}-{split}-{hashlib.sha256(key).hexdigest()[:12]}"
        done = log.done(run_id)
        for n, sid in enumerate(ids, 1):
            if sid in done:
                continue
            trace, record = runner.run(pool[sid], name, profile, split, members[sid], run_id, seed)
            log.log(trace, {**record, "schema_version": "baseline-1.0", "policy": profile, "env": env})
            print(run_id, f"{n}/{len(ids)}", flush=True)
        rows = [row for row in log.rows(run_id) if row[0]["sample_id"] in ids]
        summary = summarize(rows, run_id, split, len(members))
        metrics.setdefault(name, {})[split] = summary
        traces[split] += [SampleTrace.from_dict(t) for t, _ in rows]
        print(json.dumps(summary, indent=2))

for split, items in traces.items():
    save_traces_jsonl(items, a.out / f"traces_{split}.jsonl")
(a.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
