"""
Genetic Algorithm (GA) agent for adversarial bytecode attack.

Encodes a transform sequence as a chromosome (list of transform indices).
Uses tournament selection, single-point crossover, and mutation.
Per-sample, zeroth-order, black-box optimization — no transfer across
samples. Two label modes: ``ga_soft`` uses the classifier's continuous
confidence as fitness; ``ga_hard`` uses only the binary label.
"""

import random as _random
from typing import Dict, List, Optional

import numpy as np

from agents.base import BaseAgent
from agents.chain_finalize import TrackedChain, capture_chain_step
from evm.disassembler import normalize_hex
from evm.validator import EVM_MAX_SIZE


class GAAgent(BaseAgent):
    """Genetic Algorithm agent for adversarial bytecode attack."""

    name = "ga"

    def __init__(self, transforms=None, classifier=None,
                 popsize: int = 30, n_generations: int = 25,
                 tournament_k: int = 3,
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.15,
                 elite_frac: float = 0.1,
                 max_fevals: int = 500,
                 max_steps: int = 50,
                 seed: int = 42):
        self.transforms = transforms or []
        self.classifier = classifier
        self.n_actions = len(self.transforms)
        self.popsize = popsize
        self.n_generations = n_generations
        self.tournament_k = tournament_k
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_frac = elite_frac
        self.max_fevals = max_fevals
        self.max_steps = max_steps
        self.seed = seed

    def select_transform(self, state: np.ndarray) -> int:
        """Not used in GA (per-sample optimization)."""
        return 0

    def _apply_sequence(self, bytecode: str, action_sequence: List[int]) -> str:
        """Apply a sequence of transforms to bytecode."""
        current = bytecode
        for action_idx in action_sequence:
            if action_idx < 0 or action_idx >= self.n_actions:
                continue

            transform = self.transforms[action_idx]
            remaining = EVM_MAX_SIZE - len(current) // 2

            if not transform.is_feasible(remaining):
                continue

            try:
                new_bc, _ = transform.apply(current, budget=remaining)
            except Exception:
                continue

            if len(new_bc) // 2 > EVM_MAX_SIZE:
                continue

            if new_bc == current:
                continue

            current = new_bc

        return current

    def _apply_sequence_final(self, bytecode: str, action_sequence: List[int]):
        """Apply a chromosome with jump-target provenance tracking; return
        (deployable_bytecode, is_execution_equivalent_to_original, tracker_active)."""
        current = bytecode
        chain = TrackedChain(bytecode)
        for action_idx in action_sequence:
            if action_idx < 0 or action_idx >= self.n_actions:
                continue
            transform = self.transforms[action_idx]
            remaining = EVM_MAX_SIZE - len(current) // 2
            if not transform.is_feasible(remaining):
                continue
            try:
                with capture_chain_step() as cap:
                    new_bc, _ = transform.apply(current, budget=remaining)
            except Exception:
                continue
            if len(new_bc) // 2 > EVM_MAX_SIZE or new_bc == current:
                continue
            current = new_bc
            chain.record(cap, current)
        final, equivalent = chain.finalize_equivalent(current)
        return final, equivalent, chain.tracker_active

    def _fitness(self, chromosome: List[int], bytecode: str) -> float:
        """
        Fitness function: classifier confidence on transformed bytecode.
        Lower is better (GA minimizes).
        """
        transformed = self._apply_sequence(bytecode, chromosome)
        _, conf = self.classifier.predict(transformed)
        return conf

    def _fitness_batch(self, chromosomes: List[List[int]], bytecode: str) -> List[float]:
        """Fitness for a whole generation in one classifier call.

        Transform application stays per-chromosome (it is CPU work), but the
        model forward — 96-98% of predict() for CNN/ECA — collapses into a
        single batched call. Results are identical to calling _fitness in a
        loop; QueryCountingClassifier still counts one query per chromosome.
        """
        if not chromosomes:
            return []
        transformed = [self._apply_sequence(bytecode, c) for c in chromosomes]
        return [conf for _, conf in self.classifier.predict_batch(transformed)]

    def _fitness_batch_gated(self, chromosomes, bytecode, query_budget_left):
        """Problem-space fitness: GATE every candidate BEFORE querying.

        For each chromosome, build the deployable (finalized) candidate and check
        equivalence. A candidate that fails the gate is treated like the size
        constraint — worst fitness (1.0), NOT queried. Only gate-valid candidates
        are queried (batched), up to ``query_budget_left`` of them; valid ones
        beyond the budget also get 1.0 (unqueried).

        Returns (fitnesses, finals, n_queries) where finals[i] is the deployable
        bytecode for chromosome i (validated iff its fitness < 1.0 came from a
        real query — i.e. iff it was gate-valid and within budget)."""
        n = len(chromosomes)
        fits = [1.0] * n
        finals = [None] * n
        to_query = []
        qidx = []
        for ci, ch in enumerate(chromosomes):
            final, equivalent, _ = self._apply_sequence_final(bytecode, ch)
            finals[ci] = final
            if equivalent and len(qidx) < query_budget_left:
                to_query.append(final)
                qidx.append(ci)
        if to_query:
            results = self.classifier.predict_batch(to_query)
            for k, ci in enumerate(qidx):
                fits[ci] = results[k][1]
        # mark which indices were actually queried+valid (fitness is meaningful)
        self._last_valid = set(qidx)
        return fits, finals, len(to_query)

    def _random_chromosome(self, length: int) -> List[int]:
        """Generate a random chromosome (transform sequence)."""
        return [_random.randint(0, self.n_actions - 1) for _ in range(length)]

    def _tournament_select(self, population: List[List[int]],
                           fitnesses: List[float]) -> List[int]:
        """Select one individual via tournament selection."""
        indices = _random.sample(range(len(population)), min(self.tournament_k, len(population)))
        best_idx = min(indices, key=lambda i: fitnesses[i])
        return list(population[best_idx])

    def _crossover(self, parent1: List[int], parent2: List[int]) -> tuple:
        """Single-point crossover."""
        if _random.random() > self.crossover_rate or len(parent1) < 2:
            return list(parent1), list(parent2)

        point = _random.randint(1, len(parent1) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2

    def _mutate(self, chromosome: List[int]) -> List[int]:
        """Per-gene mutation with probability mutation_rate."""
        result = list(chromosome)
        for i in range(len(result)):
            if _random.random() < self.mutation_rate:
                result[i] = _random.randint(0, self.n_actions - 1)
        return result

    def attack_sample(self, bytecode: str, classifier, max_steps: int) -> Dict:
        """Problem-space GA attack: fitness is the confidence of the GATE-VALID,
        deployable (finalized) candidate — the gate runs on every chromosome
        BEFORE it is queried. A chromosome whose candidate fails the gate gets
        worst fitness (1.0) and is NOT queried, exactly like the size constraint.
        ``self.max_fevals`` is the QUERY BUDGET: only queries on gate-valid
        candidates count. A best fitness < 0.5 therefore comes from a queried,
        gate-valid candidate that evades — validated by construction."""
        self.classifier = classifier
        bytecode = normalize_hex(bytecode)
        gate = {"n_classifier_flips": 0, "n_gate_reject_tracker": 0,
                "n_gate_reject_equiv": 0, "n_gate_reject_reclassify": 0}

        # Recon: label of the original.
        is_mal, init_conf = classifier.predict(bytecode)
        if not is_mal:
            return {
                "evasive": True, "final_bytecode": bytecode, "steps": 0,
                "confidence_history": [init_conf], "transforms_applied": [],
                "queries_used": 0, **gate,
            }

        seq_len = min(max_steps, self.max_steps)
        n_elite = max(1, int(self.popsize * self.elite_frac))
        _random.seed(self.seed)
        np.random.seed(self.seed)

        query_budget = self.max_fevals
        queries_used = 0

        def _names(chromo):
            return [self.transforms[a].name for a in chromo if 0 <= a < self.n_actions]

        # Initial population — gated fitness (gate before query).
        population = [self._random_chromosome(seq_len) for _ in range(self.popsize)]
        fitnesses, finals, nq = self._fitness_batch_gated(
            population, bytecode, query_budget - queries_used)
        queries_used += nq

        best_idx = min(range(len(fitnesses)), key=lambda i: fitnesses[i])
        best_conf = fitnesses[best_idx]
        best_chromosome = list(population[best_idx])
        best_final = finals[best_idx]
        confidence_history = [init_conf, best_conf]

        if best_conf < 0.5:   # queried + gate-valid + evades
            gate["n_classifier_flips"] += 1
            return {
                "evasive": True, "final_bytecode": best_final, "steps": 1,
                "confidence_history": confidence_history,
                "transforms_applied": _names(best_chromosome),
                "ga_generations": 1, "ga_fevals": queries_used,
                "queries_used": queries_used, **gate,
            }

        for gen in range(self.n_generations):
            if queries_used >= query_budget:
                break

            # Sort population + fitnesses + finals together (best first).
            order = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i])
            population = [population[i] for i in order]
            fitnesses = [fitnesses[i] for i in order]
            finals = [finals[i] for i in order]

            new_population = [list(population[i]) for i in range(n_elite)]
            while len(new_population) < self.popsize:
                p1 = self._tournament_select(population, fitnesses)
                p2 = self._tournament_select(population, fitnesses)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                new_population.append(c1)
                if len(new_population) < self.popsize:
                    new_population.append(c2)

            # Elites keep their (fitness, final); evaluate only the children.
            elite_fits = fitnesses[:n_elite]
            elite_finals = finals[:n_elite]
            to_eval = new_population[n_elite:]
            cfits, cfinals, nq = self._fitness_batch_gated(
                to_eval, bytecode, query_budget - queries_used)
            queries_used += nq
            fitnesses = elite_fits + cfits
            finals = elite_finals + cfinals
            population = new_population

            gen_best_idx = min(range(len(fitnesses)), key=lambda i: fitnesses[i])
            if fitnesses[gen_best_idx] < best_conf:
                best_conf = fitnesses[gen_best_idx]
                best_chromosome = list(population[gen_best_idx])
                best_final = finals[gen_best_idx]
            confidence_history.append(best_conf)

            if best_conf < 0.5:
                gate["n_classifier_flips"] += 1
                return {
                    "evasive": True, "final_bytecode": best_final, "steps": gen + 2,
                    "confidence_history": confidence_history,
                    "transforms_applied": _names(best_chromosome),
                    "ga_generations": gen + 2, "ga_fevals": queries_used,
                    "queries_used": queries_used, **gate,
                }

        return {
            "evasive": False, "final_bytecode": best_final,
            "steps": len(confidence_history) - 1,
            "confidence_history": confidence_history,
            "transforms_applied": _names(best_chromosome),
            "ga_generations": len(confidence_history) - 1,
            "ga_fevals": queries_used, "queries_used": queries_used, **gate,
        }
