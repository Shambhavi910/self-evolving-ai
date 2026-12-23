"""Offline dry run of the Evolutionary Discovery Engine with the Q3 Cost Gate.

Candidates are "evaluated" by log replay of recorded traces instead of running
Qwen3 on a GPU, so the whole loop can be tested and tuned at zero GPU cost.
Replay metrics are ESTIMATES: use this to debug and tune the search, never as
reported results.

Examples (run from the repository root):

    # with synthetic traces (no data needed)
    python scripts/run_discovery_replay.py --synthetic

    # with real Phase 2 traces from the Search split
    python scripts/run_discovery_replay.py --traces data/traces/gsm8k_search.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_gate import CostGate, CostGateConfig, TraceLibrary, load_traces_jsonl, savings_table  # noqa: E402
from src.cost_gate.synthetic import make_synthetic_traces  # noqa: E402
from src.discovery import DiscoveryConfig, EvolutionaryDiscoveryEngine, SearchSpace, load_policy, seeds_from_policy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--traces", type=Path, help="JSONL file of SampleTrace records (Search split).")
    source.add_argument("--synthetic", action="store_true", help="Use synthetic traces (testing only).")
    parser.add_argument("--policy", type=Path, default=ROOT / "configs" / "baseline_policy.yaml")
    parser.add_argument("--search-space", type=Path, default=ROOT / "configs" / "search_space.yaml")
    parser.add_argument("--discovery-config", type=Path, default=ROOT / "configs" / "discovery.yaml")
    parser.add_argument("--cost-gate-config", type=Path, default=ROOT / "configs" / "cost_gate.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Defaults to the seed in baseline_policy.yaml.")
    parser.add_argument("--generations", type=int, default=None, help="Override max_generations.")
    parser.add_argument("--no-gate", action="store_true", help="Disable the cost gate (for comparison).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "discovery")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy = load_policy(args.policy)
    seed = args.seed if args.seed is not None else int(policy.get("seed", 42))

    space = SearchSpace.from_yaml(args.search_space, args.policy)
    config = DiscoveryConfig.from_yaml(args.discovery_config)
    config.output_dir = str(args.output_dir)
    if args.generations is not None:
        config.max_generations = args.generations
    gate_config = CostGateConfig.from_yaml(args.cost_gate_config)
    if abs(gate_config.accuracy_margin - config.accuracy_margin) > 1e-12:
        print("WARNING: accuracy_margin differs between discovery.yaml and cost_gate.yaml")

    traces = make_synthetic_traces(n_samples=150, seed=seed) if args.synthetic else load_traces_jsonl(args.traces)
    library = TraceLibrary(traces, allowed_splits=gate_config.allowed_splits)
    gate = CostGate(library, gate_config)

    def evaluate(batch):
        # Offline stand-in for the Verification Engine: replay point estimates.
        return [gate.estimator.estimate(c.genome).as_metrics() for c in batch]

    phase2_metrics = {
        name: gate.estimator.estimate(profile).as_metrics()
        for name, profile in policy["profiles"].items()
        if name in library.profiles()
    }
    engine = EvolutionaryDiscoveryEngine(space, config, cost_gate=None if args.no_gate else gate, seed=seed)
    engine.initialize(seeds=seeds_from_policy(policy, phase2_metrics), baseline_seed=gate_config.baseline_profile)
    result = engine.run(evaluate)

    base = gate.baseline
    print(f"\nRun {result['run_id']}  ({'SYNTHETIC traces' if args.synthetic else args.traces})")
    print(f"Stop reason: {result['stop_reason']}; evaluations: {result['evaluations_used']}; "
          f"gated out before evaluation: {result['gated_out_total']}; duplicates skipped: {result['duplicates_skipped']}")
    print(f"Baseline '{gate_config.baseline_profile}': accuracy {base['accuracy']:.3f}, "
          f"{base['mean_flops']:.3e} FLOPs/sample; accuracy floor {result['accuracy_floor']:.3f}\n")

    header = f"{'candidate':<18}{'origin':<11}{'mode':<10}{'max_tok':>8}{'exit':>6}{'temp':>6}{'acc':>7}{'FLOPs/sample':>14}{'saving':>8}"
    print("Pareto front (replay estimates):")
    print(header)
    print("-" * len(header))
    for cand in result["pareto_front"]:
        g, m = cand["genome"], cand["metrics"]
        per_sample = m.get("flops_per_sample", m["flops"])
        saving = 1 - per_sample / base["mean_flops"]
        exit_t = "-" if g["early_exit_threshold"] is None else f"{g['early_exit_threshold']:.2f}"
        name = cand["label"] or cand["candidate_id"]
        print(f"{name:<18}{cand['origin']:<11}{g['reasoning_mode']:<10}{g['max_new_tokens']:>8}{exit_t:>6}"
              f"{g['temperature']:>6.2f}{m['accuracy']:>7.3f}{per_sample:>14.3e}{saving:>8.1%}")

    best = result["recommended"]
    if best:
        per_sample = best["metrics"].get("flops_per_sample", best["metrics"]["flops"])
        table = savings_table(result["search_cost"], base["mean_flops"], per_sample)
        print(f"\nRecommended: {best['label'] or best['candidate_id']}  changes vs parent: {best['changes']}")
        print(f"If the {result['evaluations_used']} evaluations had been real, break-even after "
              f"{table['break_even_executions']} executions:")
        for row in table["rows"]:
            print(f"  N={row['executions']:>9,}  S_net={row['net_savings_percent']:8.2f}%")
    print(f"\nLogs: {args.output_dir / result['run_id']}")


if __name__ == "__main__":
    main()
