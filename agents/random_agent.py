"""
Random agent: uniform random transform selection (baseline).
"""

import random
from typing import Dict, List

import numpy as np

from agents.base import BaseAgent
from agents.chain_finalize import TrackedChain, capture_chain_step
from evm.disassembler import normalize_hex
from evm.validator import EVM_MAX_SIZE


class RandomAgent(BaseAgent):
    """Uniformly random transform selection. Baseline for comparison."""

    name = "random"

    def __init__(self, transforms=None, classifier=None):
        self.transforms = transforms or []
        self.classifier = classifier

    def select_transform(self, state: np.ndarray) -> int:
        return random.randint(0, len(self.transforms) - 1)

    def attack_sample(self, bytecode: str, classifier, max_steps: int) -> Dict:
        """Problem-space attack: validate (gate) every candidate BEFORE querying,
        and only spend a query on gate-valid candidates. ``max_steps`` is the
        QUERY BUDGET (number of model queries on valid, deployable candidates).
        A candidate that fails the equivalence gate is treated exactly like an
        oversize/no-change candidate: skipped, not queried, no budget spent.
        The query is on the finalized (deployable) bytecode the attacker would
        actually submit, so any evasion returned is validated by construction."""
        bytecode = normalize_hex(bytecode)
        current = bytecode
        confidence_history = []
        transforms_applied = []
        chain = TrackedChain(bytecode)  # jump-target provenance across the chain
        gate = {"n_classifier_flips": 0, "n_gate_reject_tracker": 0,
                "n_gate_reject_equiv": 0, "n_gate_reject_reclassify": 0}

        query_budget = max_steps
        # Budget is denominated in QUERIES: a gate-rejected candidate costs no
        # query (free retry) — a realistic problem-space attacker discards an
        # invalid candidate locally and only spends a query on a deployable one.
        # The search stops when the query budget is spent or no feasible transform
        # remains. attempt_cap is a HIGH safety backstop for the pathological case
        # where a sample almost never yields a gate-valid candidate; it must NOT
        # bind on any feasible sample (max_steps*5 did, silently capping ASR).
        # Sized by measurement: spending the budget needs ~max_steps/(1-r)
        # attempts at rejection rate r, so x20 covers r<=95%; ponzi measures
        # r=37% mean / 17-20% median (~38-48 attempts). The ~12% of samples
        # whose every transform breaks equivalence can never succeed and will
        # hit any cap: x20 costs them 3.7s instead of 185s at x1000.
        attempt_cap = max_steps * 20
        queries_used = 0

        # Recon: label of the original (not a query on a crafted candidate, so it
        # does not consume the candidate-query budget).
        _, conf = classifier.predict(current)
        confidence_history.append(conf)

        attempts = 0
        while queries_used < query_budget and attempts < attempt_cap:
            attempts += 1
            remaining = EVM_MAX_SIZE - len(current) // 2
            feasible = [
                i for i, t in enumerate(self.transforms)
                if t.is_feasible(remaining)
            ]
            if not feasible:
                break

            idx = random.choice(feasible)
            transform = self.transforms[idx]
            try:
                with capture_chain_step() as cap:
                    new_bc, record = transform.apply(current, budget=remaining)
            except Exception:
                continue

            if len(new_bc) // 2 > EVM_MAX_SIZE or new_bc == current:
                continue  # invalid candidate (like the size constraint): skip

            # --- GATE BEFORE QUERY, COMMIT AFTER -----------------------------
            # Validate the deployable candidate offline (no query) WITHOUT
            # mutating the chain. A rejected candidate must leave the working
            # state exactly as it was, otherwise one bad transform poisons the
            # chain and every later candidate is rejected forever.
            trial, final_bc, equivalent = chain.trial_step(cap, new_bc)
            if not equivalent:
                if chain.tracker_is_active(trial):
                    gate["n_gate_reject_equiv"] += 1     # genuine divergence
                else:
                    gate["n_gate_reject_tracker"] += 1   # tracker gave up
                continue                                 # state unchanged

            # Gate passed: NOW commit the candidate to the working state.
            current = new_bc
            chain.commit(trial)
            transforms_applied.append(transform.name)

            # --- QUERY the validated, deployable candidate (spends budget) ----
            is_mal, conf = classifier.predict(final_bc)
            queries_used += 1
            confidence_history.append(conf)
            if not is_mal:
                gate["n_classifier_flips"] += 1
                return {
                    "evasive": True,
                    "final_bytecode": final_bc,
                    "steps": queries_used,
                    "confidence_history": confidence_history,
                    "transforms_applied": transforms_applied,
                    "queries_used": queries_used,
                    "attempts": attempts,
                    "attempt_cap": attempt_cap,
                    "hit_attempt_cap": attempts >= attempt_cap,
                    **gate,
                }

        final_bc, _ = chain.finalize_equivalent(current)
        return {
            "evasive": False,
            "final_bytecode": final_bc,
            "steps": len(transforms_applied),
            "confidence_history": confidence_history,
            "transforms_applied": transforms_applied,
            "queries_used": queries_used,
                    "attempts": attempts,
                    "attempt_cap": attempt_cap,
                    "hit_attempt_cap": attempts >= attempt_cap,
            **gate,
        }
