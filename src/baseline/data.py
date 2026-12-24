"""GSM8K + MBPP + HumanEval pool and family-grouped splits (mentor Q5)."""
import hashlib
import re

SPLITS = ("search", "promotion", "locked_holdout")
DATASETS = ("openai/gsm8k", "google-research-datasets/mbpp", "openai/openai_humaneval")


def load_pool(revisions):
    from datasets import load_dataset
    pool = []

    def add(sample_id, dataset, text, gold, prompt):
        pool.append({"id": sample_id, "dataset": dataset, "text": text, "gold": gold, "prompt": prompt})

    gsm, mbpp, he = DATASETS
    for i, r in enumerate(load_dataset(gsm, "main", split="test", revision=revisions[gsm])):
        add(f"gsm8k/{i}", "gsm8k", r["question"], r["answer"].split("####")[-1].strip(),
            r["question"] + "\nPut the final answer in \\boxed{}.")
    for r in load_dataset(mbpp, "sanitized", split="test", revision=revisions[mbpp]):
        add(f"mbpp/{r['task_id']}", "mbpp", r["prompt"], "\n".join(r["test_imports"] + r["test_list"]),
            f"{r['prompt']}\nYour code must pass:\n" + "\n".join(r["test_list"])
            + "\nReturn the code in one ```python block.")
    for r in load_dataset(he, split="test", revision=revisions[he]):
        add(r["task_id"], "humaneval", r["prompt"], r["test"] + f"\ncheck({r['entry_point']})",
            "Complete this function. Return the full program, including the given code, "
            "in one ```python block.\n\n" + r["prompt"])
    return pool


def shingles(text):
    words = re.findall(r"[a-z0]+", re.sub(r"\d+(\.\d+)?", "0", text.lower()))
    return {tuple(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


def families(items, threshold=0.5):
    """Union-find over word-trigram Jaccard similarity (numbers masked)."""
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sh = [shingles(x["text"]) for x in items]
    for i in range(len(items)):
        for j in range(i):
            inter = len(sh[i] & sh[j])
            if inter and inter / len(sh[i] | sh[j]) >= threshold:
                parent[find(i)] = find(j)
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item["id"])
    return list(groups.values())


def assign(family, seed=42):
    h = int(hashlib.sha256(f"{seed}:{min(family)}".encode()).hexdigest(), 16) % 100
    return SPLITS[0] if h < 60 else SPLITS[1] if h < 80 else SPLITS[2]
