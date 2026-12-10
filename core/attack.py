"""
Main attack loop — agent-agnostic.

AttackRunner coordinates:
  1. Loading samples
  2. Running agent.attack_sample() on each
  3. Live progress with tqdm
  4. Collecting and saving results
"""

import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

# ANSI color codes (keep as module-level constants for tiny speedup)
_COLOR_GREEN = "\033[32m"
_COLOR_RED = "\033[31m"
_COLOR_YELLOW = "\033[33m"
_COLOR_RESET = "\033[0m"

from agents.base import BaseAgent
from classifiers.base import BaseClassifier, QueryCountingClassifier
from core.config import Config
from evm.disassembler import disassemble, normalize_hex
from evm.opcodes import OPCODES
from evm.validator import EVM_MAX_SIZE, is_deployable


def _static_gas(bytecode: str) -> int:
    """Sum of base gas costs for all instructions (static approximation)."""
    total = 0
    for inst in disassemble(bytecode):
        op = OPCODES.get(inst.opcode)
        if op is not None:
            total += op.gas
    return total


class AttackRunner:
    """Runs adversarial attack on a set of bytecode samples."""

    def __init__(self, agent: BaseAgent, classifier: BaseClassifier,
                 max_steps: int = 50, verbose: bool = True):
        self.agent = agent
        self.classifier = QueryCountingClassifier(classifier)
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, bytecodes: List[str], names: Optional[List[str]] = None) -> Dict:
        """
        Attack all bytecodes.

        Returns dict with overall metrics and per-sample results.
        """
        n = len(bytecodes)
        if names is None:
            names = [f"sample_{i}" for i in range(n)]

        results = []
        n_evasions = 0
        n_already_benign = 0
        n_undeployable = 0
        transform_counts = Counter()
        total_bytes_added = 0
        total_gas_added = 0
        total_original_gas = 0
        gas_overhead_pcts = []
        conf_drops = []
        steps_used = []
        queries_used = []
        queries_evasions = []
        queries_failures = []
        start_time = time.time()

        pbar = tqdm(
            enumerate(bytecodes),
            total=n,
            desc="Attacking",
            disable=not self.verbose,
        )

        for i, bc in pbar:
            bc = normalize_hex(bc)
            original_size = len(bc) // 2

            # Reset query counter for this sample
            self.classifier.reset_count()

            # Check if already benign
            is_mal, conf = self.classifier.predict(bc)
            if not is_mal:
                sample_queries = self.classifier.query_count
                results.append({
                    "name": names[i],
                    "evasive": True,
                    "steps": 0,
                    "queries": sample_queries,
                    "initial_confidence": conf,
                    "final_confidence": conf,
                    "original_size": original_size,
                    "final_size": original_size,
                    "transforms_applied": [],
                    "note": "already_benign",
                })
                n_evasions += 1
                n_already_benign += 1
                self._update_bar(pbar, i + 1, n_evasions, n_already_benign, n_undeployable,
                                 "BENIGN", 0, conf, conf, 0)
                continue

            # Run attack
            result = self.agent.attack_sample(bc, self.classifier, self.max_steps)
            sample_queries = self.classifier.query_count
            result["name"] = names[i]
            result["queries"] = sample_queries
            result["initial_confidence"] = conf
            result["final_confidence"] = result["confidence_history"][-1]
            result["original_size"] = original_size

            final_bc = result.get("final_bytecode", bc)
            final_size = len(final_bc) // 2
            result["final_size"] = final_size
            result["bytes_added"] = final_size - original_size
            result["budget_used_pct"] = round(
                result["bytes_added"] / max(1, EVM_MAX_SIZE - original_size) * 100, 1
            )

            # Static gas overhead (base opcode gas only, doesn't account for
            # execution frequency — dead-code and loops are misrepresented).
            original_gas = _static_gas(bc)
            final_gas = _static_gas(final_bc)
            result["original_gas"] = original_gas
            result["final_gas"] = final_gas
            result["gas_added"] = final_gas - original_gas
            result["gas_overhead_pct"] = round(
                result["gas_added"] / max(1, original_gas) * 100, 2
            )

            # Check deployability
            deployable, reason = is_deployable(final_bc)
            result["deployable"] = deployable
            if not deployable:
                n_undeployable += 1
                result["deploy_reason"] = reason

            results.append(result)

            if result["evasive"]:
                n_evasions += 1

            # Track stats
            for t_name in result.get("transforms_applied", []):
                transform_counts[t_name] += 1
            total_bytes_added += result["bytes_added"]
            total_gas_added += result["gas_added"]
            total_original_gas += original_gas
            gas_overhead_pcts.append(result["gas_overhead_pct"])
            conf_drops.append(conf - result["final_confidence"])
            steps_used.append(result["steps"])
            queries_used.append(sample_queries)
            if result["evasive"]:
                queries_evasions.append(sample_queries)
            else:
                queries_failures.append(sample_queries)

            status = "EVADED" if result["evasive"] else "FAILED"
            self._update_bar(pbar, i + 1, n_evasions, n_already_benign, n_undeployable,
                             status, result["steps"], conf, result["final_confidence"],
                             result["bytes_added"], sample_queries)

        pbar.close()
        elapsed = time.time() - start_time
        evasion_rate = n_evasions / n if n > 0 else 0.0

        # Summary
        attacked = [r for r in results if r.get("note") != "already_benign"]
        # Gate instrumentation: how many classifier-flip evasions we found and, of
        # those we discarded, why. Lets us separate a genuine attack failure from
        # an evasion we found and threw away (recoverable via a better tracker).
        _gate_keys = ("n_classifier_flips", "n_gate_reject_tracker",
                      "n_gate_reject_equiv", "n_gate_reject_reclassify")
        gate_sums = {k: int(sum(r.get(k, 0) for r in results)) for k in _gate_keys}
        gate_sums["gate_reject_tracker_rate"] = round(
            gate_sums["n_gate_reject_tracker"] / max(1, gate_sums["n_classifier_flips"]), 4)
        summary = {
            "n_samples": n,
            "n_evasions": n_evasions,
            "n_already_benign": n_already_benign,
            "n_attacked": len(attacked),
            "n_evasions_from_attack": n_evasions - n_already_benign,
            "evasion_rate": evasion_rate,
            "attack_evasion_rate": (
                (n_evasions - n_already_benign) / len(attacked)
                if attacked else 0.0
            ),
            "n_undeployable": n_undeployable,
            "avg_confidence_drop": float(np.mean(conf_drops)) if conf_drops else 0.0,
            "median_confidence_drop": float(np.median(conf_drops)) if conf_drops else 0.0,
            "avg_steps": float(np.mean(steps_used)) if steps_used else 0.0,
            "avg_bytes_added": round(total_bytes_added / max(len(attacked), 1), 1),
            "avg_gas_added": round(total_gas_added / max(len(attacked), 1), 1),
            "avg_gas_overhead_pct": round(
                float(np.mean(gas_overhead_pcts)) if gas_overhead_pcts else 0.0, 2
            ),
            "total_gas_overhead_pct": round(
                total_gas_added / max(1, total_original_gas) * 100, 2
            ),
            "total_queries": int(sum(queries_used)),
            "avg_queries": round(float(np.mean(queries_used)), 1) if queries_used else 0.0,
            "avg_queries_evasions": round(float(np.mean(queries_evasions)), 1) if queries_evasions else 0.0,
            "avg_queries_failures": round(float(np.mean(queries_failures)), 1) if queries_failures else 0.0,
            "transform_usage": dict(transform_counts.most_common()),
            "elapsed_seconds": round(elapsed, 1),
            "agent": self.agent.name,
            "max_steps": self.max_steps,
            **gate_sums,
        }

        if self.verbose:
            self._print_final_report(summary, transform_counts, conf_drops, attacked)

        return {
            "summary": summary,
            "results": results,
        }

    def _update_bar(self, pbar, done, evasions, already_benign, undeployable,
                    status="", steps=0, init_conf=0.0, final_conf=0.0, bytes_added=0,
                    queries=0):
        """Update tqdm bar and print a per-sample summary line."""
        attacked = done - already_benign
        attack_evasions = evasions - already_benign
        rate = evasions / done * 100 if done > 0 else 0.0

        postfix = {
            "evaded": f"{evasions}/{done} ({rate:.1f}%)",
        }
        if undeployable > 0:
            postfix["BAD"] = undeployable
        pbar.set_postfix(postfix, refresh=True)

        # Color status (green for EVADED, red for FAILED, yellow for BENIGN)
        plain_status = f"{status:6s}"
        status_up = status.upper()
        if status_up.startswith("EVA"):
            colored_status = f"{_COLOR_GREEN}{plain_status}{_COLOR_RESET}"
        elif status_up.startswith("FAIL"):
            colored_status = f"{_COLOR_RED}{plain_status}{_COLOR_RESET}"
        elif status_up.startswith("BEN"):
            colored_status = f"{_COLOR_YELLOW}{plain_status}{_COLOR_RESET}"
        else:
            colored_status = plain_status

        # Also print one line per sample above the bar
        tqdm.write(
            f"  [{done}] {colored_status:6s} | "
            f"conf {init_conf:.2f}->{final_conf:.2f} | "
            f"steps={steps:>2} | q={queries:>4} | +{bytes_added:>5}B | "
            f"evasion={evasions}/{done} ({rate:.1f}%)"
        )

    def _print_final_report(self, summary, transform_counts, conf_drops, attacked):
        """Print detailed final report."""
        print(f"\n{'='*60}")
        print(f"  ATTACK COMPLETE — {summary['agent'].upper()} agent")
        print(f"{'='*60}")

        print(f"\n  Samples:          {summary['n_samples']}")
        if summary["n_already_benign"] > 0:
            print(f"  Already benign:   {summary['n_already_benign']}")
        print(f"  Attacked:         {summary['n_attacked']}")
        print(f"  Evasions:         {summary['n_evasions']}/{summary['n_samples']} "
              f"({summary['evasion_rate']:.1%})")
        if summary["n_attacked"] > 0:
            print(f"  Attack evasions:  {summary['n_evasions_from_attack']}/{summary['n_attacked']} "
                  f"({summary['attack_evasion_rate']:.1%})")
        if summary["n_undeployable"] > 0:
            print(f"  UNDEPLOYABLE:     {summary['n_undeployable']}")

        print(f"\n  Confidence drop:")
        print(f"    Mean:   {summary['avg_confidence_drop']:.4f}")
        print(f"    Median: {summary['median_confidence_drop']:.4f}")
        if conf_drops:
            print(f"    Max:    {max(conf_drops):.4f}")
            print(f"    Min:    {min(conf_drops):.4f}")

        print(f"\n  Steps:    avg={summary['avg_steps']:.1f}, max={self.max_steps}")
        print(f"  Queries:  total={summary['total_queries']}, "
              f"avg={summary['avg_queries']:.1f}/sample")
        if summary['avg_queries_evasions'] > 0 or summary['avg_queries_failures'] > 0:
            print(f"            avg evasions={summary['avg_queries_evasions']:.1f}, "
                  f"avg failures={summary['avg_queries_failures']:.1f}")
        print(f"  Size:     avg +{summary['avg_bytes_added']}B added")
        print(f"  Gas:      avg +{summary['avg_gas_added']} "
              f"(avg {summary['avg_gas_overhead_pct']:.1f}% per sample, "
              f"total ratio {summary['total_gas_overhead_pct']:.1f}%)")

        if attacked:
            budgets = [r.get("budget_used_pct", 0) for r in attacked]
            print(f"  Budget:   avg {np.mean(budgets):.0f}% used "
                  f"(max {max(budgets):.0f}%)")

        if transform_counts:
            total_apps = sum(transform_counts.values())
            print(f"\n  Transform usage ({total_apps} total applications):")
            for name, count in transform_counts.most_common():
                pct = count / total_apps * 100
                print(f"    {name:25s} {count:5d}  ({pct:4.1f}%)")

        print(f"\n  Time: {summary['elapsed_seconds']}s "
              f"({summary['elapsed_seconds']/max(summary['n_samples'],1):.2f}s/sample)")
        print(f"{'='*60}")

    def save_results(self, output: Dict, output_dir: str):
        """Save attack results to JSON."""
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)

        # Save summary
        with open(p / "summary.json", "w") as f:
            json.dump(output["summary"], f, indent=2)

        # Save per-sample results (exclude raw bytecode for size)
        clean_results = []
        for r in output["results"]:
            cr = {k: v for k, v in r.items() if k != "final_bytecode"}
            clean_results.append(cr)

        with open(p / "results.json", "w") as f:
            json.dump(clean_results, f, indent=2)

        # Save evasive bytecodes separately
        evasive = [r for r in output["results"] if r.get("evasive")]
        if evasive:
            with open(p / "evasive_bytecodes.txt", "w") as f:
                for r in evasive:
                    f.write(f"{r.get('final_bytecode', '')}\n")

        print(f"Results saved to {p}/")
