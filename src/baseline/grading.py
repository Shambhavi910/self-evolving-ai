"""Pass@1 grading. Also reports where the answer ends, for Q3 log replay."""
import os
import re
import subprocess
import sys
import tempfile
import uuid

NUMBER = r"-?\d+(?:\.\d+)?"
FENCE = r"```[ \t]*(?:[Pp]ython3?|py)?[ \t]*\r?\n(.*?)```"


def answer_start(text):
    """Offset where the reply begins after thinking, or None if thinking was cut off."""
    if "</think>" in text:
        return text.rfind("</think>") + len("</think>")
    return None if "<think>" in text else 0


def _clean(s):
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.replace("{,}", ","))


def _last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth = 1
    for j in range(i + 7, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 7:j], j + 1
    return None


def grade_math(text, gold, truncated):
    start = answer_start(text)
    if start is None:
        return False, None
    reply = text[start:]
    boxed = _last_boxed(reply)
    if boxed:
        body, end = boxed
    elif truncated:           # never credit the last number of a cut-off working
        return False, None
    else:
        body, end = reply, len(reply)
    body = _clean(body)
    if re.search(r"\\[dt]?frac", body):
        return False, start + end
    found = re.findall(NUMBER, body)
    if not found:
        return False, None
    return float(found[-1]) == float(_clean(gold)), start + end


def first_seen_end(text, gold):
    """End offset of the first time the gold number appears (inside <think> counts)."""
    for m in re.finditer(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text):
        if float(m.group().replace(",", "")) == float(_clean(gold)):
            return m.end()
    return None


def grade_code(text, tests, timeout=10):
    """Runs model-written code. Use only in a throwaway VM such as Colab."""
    start = answer_start(text)
    if start is None:
        return False, None
    reply = text[start:]
    blocks = list(re.finditer(FENCE, reply, re.S))
    defs = [b for b in blocks if re.search(r"^\s*(?:async\s+def|def|class)\s", b.group(1), re.M)]
    chosen = (defs or blocks)[-1] if blocks else None
    code = chosen.group(1) if chosen else reply
    end = start + (chosen.end() if chosen else len(reply))
    if not code.strip():
        return False, None

    marker = uuid.uuid4().hex   # printed only if the tests run to the end
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sol.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + "\n\n" + tests + f"\nprint('{marker}')\n")
        try:
            r = subprocess.run([sys.executable, path], cwd=d, timeout=timeout, capture_output=True,
                               stdin=subprocess.DEVNULL,
                               env={"PATH": os.environ.get("PATH", ""), "HOME": d})
        except subprocess.TimeoutExpired:
            return False, end
    return r.returncode == 0 and marker.encode() in r.stdout, end
