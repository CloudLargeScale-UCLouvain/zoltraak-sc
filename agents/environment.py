"""
Gym-like environment for the adversarial bytecode attack.

State (260-dim float32):
  - 256-bin normalized opcode histogram
  - current_size / 24576
  - remaining_budget / 24576
  - current_confidence
  - step / max_steps

Action: Discrete(N) where N = number of transforms.

Reward: prev_confidence - new_confidence
  + 10.0 bonus on evasion
  - 1.0 penalty on infeasible / no-change
"""

from typing import List, Optional, Tuple

import numpy as np

from classifiers.opcode_histogram.features import bytecode_to_histogram
from evm.disassembler import normalize_hex
from evm.validator import EVM_MAX_SIZE
from transforms.base import BaseTransform


STATE_DIM = 260


class AttackEnv:
    """Gym-like environment for adversarial bytecode attack."""

    def __init__(self, transforms: List[BaseTransform], classifier,
                 max_steps: int = 50):
        self.transforms = transforms
        self.classifier = classifier
        self.max_steps = max_steps
        self.n_actions = len(transforms)

        # Episode state
        self._bytecode: str = ""
        self._original: str = ""
        self._confidence: float = 1.0
        self._step: int = 0
        self._done: bool = False

    def reset(self, bytecode: str) -> np.ndarray:
        """Reset environment with a new sample."""
        self._bytecode = normalize_hex(bytecode)
        self._original = self._bytecode
        self._step = 0
        self._done = False

        _, conf = self.classifier.predict(self._bytecode)
        self._confidence = conf

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take a step: apply transform[action] to current bytecode.

        Returns: (next_state, reward, done, info)
        """
        if self._done:
            return self._get_state(), 0.0, True, {"reason": "already_done"}

        transform = self.transforms[action]
        remaining = EVM_MAX_SIZE - len(self._bytecode) // 2
        prev_conf = self._confidence

        # Check feasibility
        if not transform.is_feasible(remaining):
            self._step += 1
            done = self._step >= self.max_steps
            self._done = done
            return self._get_state(), -1.0, done, {"reason": "infeasible"}

        # Apply transform
        try:
            new_bc, record = transform.apply(self._bytecode, budget=remaining)
        except Exception:
            self._step += 1
            done = self._step >= self.max_steps
            self._done = done
            return self._get_state(), -1.0, done, {"reason": "error"}

        # Check size limit
        if len(new_bc) // 2 > EVM_MAX_SIZE:
            self._step += 1
            done = self._step >= self.max_steps
            self._done = done
            return self._get_state(), -1.0, done, {"reason": "oversize"}

        # Check if anything changed
        if new_bc == self._bytecode:
            self._step += 1
            done = self._step >= self.max_steps
            self._done = done
            return self._get_state(), -1.0, done, {"reason": "no_change"}

        # Update state
        self._bytecode = new_bc
        is_mal, new_conf = self.classifier.predict(self._bytecode)
        self._confidence = new_conf
        self._step += 1

        # Compute reward
        reward = prev_conf - new_conf  # positive when confidence drops

        # Evasion bonus
        if not is_mal:
            reward += 10.0
            self._done = True
            return self._get_state(), reward, True, {
                "reason": "evasion",
                "transform": transform.name,
            }

        done = self._step >= self.max_steps
        if done:
            # Check if no feasible transforms remain
            remaining_new = EVM_MAX_SIZE - len(self._bytecode) // 2
            if not any(t.is_feasible(remaining_new) for t in self.transforms):
                done = True
        self._done = done

        return self._get_state(), reward, done, {
            "reason": "step",
            "transform": transform.name,
            "confidence_delta": prev_conf - new_conf,
        }

    def _get_state(self) -> np.ndarray:
        """Build 260-dim state vector."""
        # 256-bin normalized opcode histogram
        hist = bytecode_to_histogram(self._bytecode)
        total = hist.sum()
        if total > 0:
            hist = hist / total

        size = len(self._bytecode) // 2
        state = np.zeros(STATE_DIM, dtype=np.float32)
        state[:256] = hist
        state[256] = size / EVM_MAX_SIZE
        state[257] = max(0, EVM_MAX_SIZE - size) / EVM_MAX_SIZE
        state[258] = self._confidence
        state[259] = self._step / max(1, self.max_steps)

        return state

    @property
    def current_bytecode(self) -> str:
        return self._bytecode

    @property
    def current_confidence(self) -> float:
        return self._confidence
