"""
MAB agent: Thompson Sampling multi-armed bandit for adversarial bytecode attack.

Reproduces the MAB-Malware framework (Song et al., 2021) adapted for
EVM bytecode transforms:
  - Each transform is an arm with Beta(alpha, beta) reward distribution
  - Thompson Sampling selects arms: sample theta_i ~ Beta(alpha_i, beta_i),
    pick argmax among feasible arms
  - Binary reward: evasion -> alpha++, failure -> beta++
  - Action minimization: post-evasion, replay sequence removing redundant
    transforms, reward only essential ones
  - Cross-sample learning: Beta parameters persist across samples

Unlike soft-label optimizers (e.g. ga_soft), the MAB agent uses only
binary feedback (evasion or not). It is naturally suited to the hard-label
setting and does not require confidence scores.
"""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from agents.base import BaseAgent
from agents.chain_finalize import TrackedChain, capture_chain_step
from evm.disassembler import normalize_hex
from evm.validator import EVM_MAX_SIZE


class MABAgent(BaseAgent):
    """Thompson Sampling MAB agent following Song et al. (2021)."""

    name = "mab"

    def __init__(self, transforms=None, classifier=None, max_steps: int = 50,
                 minimize: bool = True):
        self.transforms = transforms or []
        self.classifier = classifier
        self.max_steps = max_steps
        self.minimize = minimize
        self.n_arms = len(self.transforms)

        # Beta distribution parameters per arm (shared across samples)
        self.alpha = np.ones(self.n_arms, dtype=np.float64)
        self.beta = np.ones(self.n_arms, dtype=np.float64)

    def select_transform(self, state: np.ndarray) -> int:
        """Thompson Sampling: sample from Beta posteriors, pick argmax."""
        samples = np.array([
            np.random.beta(self.alpha[i], self.beta[i])
            for i in range(self.n_arms)
        ])
        return int(np.argmax(samples))

    def _select_feasible(self, remaining_budget: int) -> Optional[int]:
        """Thompson Sampling with feasibility filtering."""
        feasible = [
            i for i, t in enumerate(self.transforms)
            if t.is_feasible(remaining_budget)
        ]
        if not feasible:
            return None

        # Sample from Beta posteriors for feasible arms only
        best_idx = None
        best_val = -1.0
        for i in feasible:
            theta = np.random.beta(self.alpha[i], self.beta[i])
            if theta > best_val:
                best_val = theta
                best_idx = i
        return best_idx

    def _minimize_actions(self, original: str, action_sequence: List[Tuple[int, dict]],
                          classifier) -> Tuple[str, List[Tuple[int, dict]], List[int]]:
        """
        Action minimization (Algorithm 2 from Song et al.).

        Try removing each action from the sequence. If the result is still
        evasive, that action was redundant. Return the minimal sequence and
        the indices of essential actions.
        """
        if len(action_sequence) <= 1:
            return self._replay(original, action_sequence), action_sequence, list(range(len(action_sequence)))

        essential = list(range(len(action_sequence)))

        # Try removing each action (from last to first for stability)
        for try_remove in reversed(range(len(action_sequence))):
            candidate = [action_sequence[i] for i in essential if i != try_remove]
            if not candidate:
                continue

            result_bc = self._replay(original, candidate)
            if result_bc is None:
                continue

            is_mal, _ = classifier.predict(result_bc)
            if not is_mal:
                # Still evasive without this action — it's redundant
                essential = [i for i in essential if i != try_remove]

        minimal_seq = [action_sequence[i] for i in essential]
        final_bc = self._replay(original, minimal_seq)
        return final_bc, minimal_seq, essential

    def _replay(self, bytecode: str, action_sequence: List[Tuple[int, dict]]) -> Optional[str]:
        """Re-apply a sequence of transforms freshly on the original bytecode.

        Stored records hold instruction indices that were valid only against
        the intermediate bytecode the transform originally saw.  When an
        earlier action is removed by ``_minimize_actions`` and we replay a
        strict subset, those indices point into unrelated instructions.
        Code-rewriting transforms that mutate the instruction at a stored
        index (notably ``PUSH_EXTEND``: ``opcode += 1``) then silently
        corrupt live opcodes — e.g. ``CALLVALUE`` (0x34) becomes
        ``CALLDATALOAD`` (0x35) with two spurious ``STOP`` bytes in its
        place.  We therefore ignore records on replay and re-sample each
        transform's random choices against the bytecode it actually sees,
        matching the semantics already used by the Random and GA agents.
        """
        current = bytecode
        chain = TrackedChain(bytecode)
        for idx, _record in action_sequence:
            remaining = EVM_MAX_SIZE - len(current) // 2
            try:
                with capture_chain_step() as cap:
                    current, _ = self.transforms[idx].apply(current, budget=remaining)
            except Exception:
                return None
            if len(current) % 2 != 0:
                return None
            if len(current) // 2 > EVM_MAX_SIZE:
                return None
            chain.record(cap, current)
        # Side channel for gate instrumentation: whether this replay's tracker
        # stayed active (see attack_sample attribution of the minimized path).
        self._last_replay_tracker_active = chain.tracker_active
        # Return the jump-target-correct bytecode so minimization decisions and
        # the emitted sample operate on deployable code.
        return chain.finalize(current)

    def attack_sample(self, bytecode: str, classifier, max_steps: int) -> Dict:
        """Problem-space MAB attack: the equivalence gate runs on every candidate
        BEFORE it is queried. A candidate that fails the gate is treated exactly
        like an oversize/no-change candidate — the arm is penalized (beta++) and
        no query is spent. ``max_steps`` is the QUERY BUDGET: only queries on
        gate-valid, deployable candidates count. The query is on the finalized
        bytecode the attacker would submit, so any evasion returned is validated
        by construction (no separate re-classification needed)."""
        from evm.mini_evm import verify_equivalent
        bytecode = normalize_hex(bytecode)
        current = bytecode
        confidence_history = []
        transforms_applied = []
        action_sequence = []  # (transform_idx, record) for replay
        chain = TrackedChain(bytecode)  # jump-target provenance (non-minimized path)
        gate = {"n_classifier_flips": 0, "n_gate_reject_tracker": 0,
                "n_gate_reject_equiv": 0, "n_gate_reject_reclassify": 0}

        query_budget = max_steps
        # Budget is denominated in QUERIES: a gate-rejected candidate costs no
        # query (free retry). The search stops when the query budget is spent or
        # no feasible transform remains. attempt_cap is a safety backstop for the
        # pathological all-reject sample; it must NOT bind on any feasible one.
        # Sized by measurement: ~max_steps/(1-r) attempts at rejection rate r,
        # so x20 covers r<=95% (ponzi: r=37% mean / 17-20% median). Samples whose
        # every transform breaks equivalence hit any cap; x20 costs 3.7s not 185s.
        attempt_cap = max_steps * 20
        queries_used = 0

        # Recon: label of the original (not a crafted-candidate query).
        _, conf = classifier.predict(current)
        confidence_history.append(conf)

        attempts = 0
        while queries_used < query_budget and attempts < attempt_cap:
            attempts += 1
            remaining = EVM_MAX_SIZE - len(current) // 2

            idx = self._select_feasible(remaining)
            if idx is None:
                break
            transform = self.transforms[idx]

            try:
                with capture_chain_step() as cap:
                    new_bc, record = transform.apply(current, budget=remaining)
            except Exception:
                self.beta[idx] += 1
                continue
            if len(new_bc) // 2 > EVM_MAX_SIZE or new_bc == current:
                self.beta[idx] += 1
                continue

            # --- GATE BEFORE QUERY (no query), COMMIT AFTER -------------------
            # Gate the candidate WITHOUT mutating the chain or the action
            # sequence: a rejected candidate must leave the working state
            # untouched, else one bad transform poisons the chain and every
            # later candidate is rejected forever (silent loss of search).
            trial, final_bc, equivalent = chain.trial_step(cap, new_bc)
            if not equivalent:
                # invalid candidate — penalize the arm, like the size constraint
                self.beta[idx] += 1
                if chain.tracker_is_active(trial):
                    gate["n_gate_reject_equiv"] += 1
                else:
                    gate["n_gate_reject_tracker"] += 1
                continue                                  # state unchanged

            # Gate passed: NOW commit the candidate to the working state.
            current = new_bc
            chain.commit(trial)
            transforms_applied.append(transform.name)
            action_sequence.append((idx, record))

            # --- QUERY the validated, deployable candidate (spends budget) ----
            is_mal, conf = classifier.predict(final_bc)
            queries_used += 1
            confidence_history.append(conf)
            if is_mal:
                continue  # valid submission, but did not evade — keep searching

            # Validated evasion. Try to minimize; the minimized sample must ALSO
            # be gate-valid and still evade, else keep the full validated one.
            gate["n_classifier_flips"] += 1
            candidate = final_bc
            minimized = False
            if self.minimize and len(action_sequence) > 1:
                min_bc, min_seq, essential_indices = self._minimize_actions(
                    bytecode, action_sequence, classifier
                )
                if (min_bc is not None and verify_equivalent(bytecode, min_bc)
                        and not classifier.predict(min_bc)[0]):
                    essential_arms = set(action_sequence[i][0] for i in essential_indices)
                    for arm_idx in essential_arms:
                        self.alpha[arm_idx] += 1
                    for arm_idx in set(s[0] for s in action_sequence) - essential_arms:
                        self.beta[arm_idx] += 1
                    candidate = min_bc
                    transforms_applied = [self.transforms[s[0]].name for s in min_seq]
                    minimized = True
                    _, min_conf = classifier.predict(min_bc)
                    confidence_history.append(min_conf)
                else:
                    for seq_idx, _ in action_sequence:
                        self.alpha[seq_idx] += 1
            else:
                for seq_idx, _ in action_sequence:
                    self.alpha[seq_idx] += 1

            return {
                "evasive": True,
                "final_bytecode": candidate,
                "steps": queries_used,
                "confidence_history": confidence_history,
                "transforms_applied": transforms_applied,
                "minimized": minimized,
                "queries_used": queries_used,
                    "attempts": attempts,
                    "attempt_cap": attempt_cap,
                    "hit_attempt_cap": attempts >= attempt_cap,
                **gate,
            }

        # Failed — penalize all arms used in this attempt
        for seq_idx, _ in action_sequence:
            self.beta[seq_idx] += 1

        return {
            "evasive": False,
            "final_bytecode": chain.finalize(current),
            "steps": len(transforms_applied),
            "confidence_history": confidence_history,
            "transforms_applied": transforms_applied,
            "minimized": False,
            "queries_used": queries_used,
                    "attempts": attempts,
                    "attempt_cap": attempt_cap,
                    "hit_attempt_cap": attempts >= attempt_cap,
            **gate,
        }

    def get_arm_stats(self) -> Dict[str, Dict]:
        """Return current arm statistics for debugging."""
        stats = {}
        for i, t in enumerate(self.transforms):
            mean = self.alpha[i] / (self.alpha[i] + self.beta[i])
            stats[t.name] = {
                "alpha": float(self.alpha[i]),
                "beta": float(self.beta[i]),
                "mean": round(float(mean), 4),
                "pulls": int(self.alpha[i] + self.beta[i] - 2),  # subtract priors
            }
        return stats
