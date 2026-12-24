"""Run one problem under one profile of configs/baseline_policy.yaml."""
import time

import torch
from transformers import LogitsProcessor, LogitsProcessorList, set_seed

from src.cost_gate import SampleTrace, analytical_flops
from .grading import first_seen_end, grade_code, grade_math

SYSTEM_PROMPTS = {"baseline_system": ""}      # names used by prompt_scaffold.system_template


class ChosenProb(LogitsProcessor):
    """Probability of each chosen token under the raw logits, keeping only one vector."""

    def __init__(self):
        self.previous, self.probs = None, []

    def __call__(self, input_ids, scores):
        if self.previous is not None:
            self.probs.append(self.previous[input_ids[0, -1]])
        self.previous = torch.softmax(scores[0].float(), -1)
        return scores

    def finish(self, last_token):
        self.probs.append(self.previous[last_token])
        return torch.stack(self.probs).clamp(0, 1).tolist()


def token_at(tokenizer, ids, char_end):
    """Index of the first token at which the decoded text reaches char_end."""
    if char_end is None:
        return None
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tokenizer.decode(ids[:mid + 1], skip_special_tokens=True)) >= char_end:
            hi = mid
        else:
            lo = mid + 1
    return lo


class Runner:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer

    def generate(self, problem, profile, seed):
        if profile["verification_steps"] != 0 or profile["early_exit_threshold"] is not None:
            raise ValueError("Static baselines use no verification and no early exit.")
        system = SYSTEM_PROMPTS[profile["prompt_scaffold"]["system_template"]]
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": problem["prompt"]})
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=profile["reasoning_mode"] != "no_think")
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)

        set_seed(seed)
        probe = ChosenProb()
        cuda = self.model.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=profile["max_new_tokens"], do_sample=True,
                temperature=profile["temperature"], top_p=profile["top_p"], top_k=profile["top_k"],
                logits_processor=LogitsProcessorList([probe]))
        if cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        vram = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0

        n_in = inputs["input_ids"].shape[1]
        ids = out[0, n_in:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos) if isinstance(eos, list) else {eos}
        finish = "length" if len(ids) >= profile["max_new_tokens"] and ids[-1] not in eos else "eos"
        return {"ids": ids, "input_tokens": n_in, "finish_reason": finish,
                "confidences": probe.finish(ids[-1]), "gpu_seconds": seconds, "peak_vram_mb": vram,
                "text": self.tok.decode(ids, skip_special_tokens=True)}

    def run(self, problem, name, profile, split, family_id, run_id, seed):
        g = self.generate(problem, profile, seed)
        ids, text = g["ids"], g["text"]
        math = problem["dataset"] == "gsm8k"
        if math:
            correct, end = grade_math(text, problem["gold"], g["finish_reason"] == "length")
        else:
            correct, end = grade_code(text, problem["gold"])
        answer = token_at(self.tok, ids, end)
        first = token_at(self.tok, ids, first_seen_end(text, problem["gold"])) if math and correct else None
        if first is not None and first > answer:
            first = None

        trace = SampleTrace(
            sample_id=problem["id"], split=split, profile=name,
            reasoning_mode=profile["reasoning_mode"], max_new_tokens=profile["max_new_tokens"],
            input_tokens=g["input_tokens"], output_tokens=len(ids), correct=bool(correct),
            finish_reason=g["finish_reason"], answer_token_index=answer,
            step_confidences=g["confidences"], answer_first_seen_index=first, family_id=family_id,
            dataset=problem["dataset"], run_id=run_id, seed=seed,
            temperature=profile["temperature"], top_p=profile["top_p"], top_k=profile["top_k"])
        trace.validate()
        record = {"flops": analytical_flops(g["input_tokens"], len(ids)), "gpu_seconds": g["gpu_seconds"],
                  "peak_vram_mb": g["peak_vram_mb"], "token_ids": ids, "output": text}
        return trace.to_dict(), record
