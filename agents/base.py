"""
Base agent interface for attack strategies.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np


class BaseAgent(ABC):
    """Abstract base class for attack agents."""

    name: str = ""

    @abstractmethod
    def select_transform(self, state: np.ndarray) -> int:
        """
        Select a transform index given the current state.

        Args:
            state: State vector (260-dim for default env).

        Returns:
            Index into the transform list.
        """
        ...

    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool):
        """Update agent with a transition. No-op by default."""
        pass

    @abstractmethod
    def attack_sample(self, bytecode: str, classifier, max_steps: int) -> Dict:
        """
        Run a full attack on one sample.

        Args:
            bytecode: Original bytecode hex string.
            classifier: Classifier instance with predict()/get_confidence().
            max_steps: Maximum number of transform steps.

        Returns:
            Dict with keys: evasive, final_bytecode, steps, confidence_history, transforms_applied
        """
        ...

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name})"


def create_agent(agent_type: str, transforms=None, classifier=None, **kwargs) -> BaseAgent:
    """Factory function for creating agents."""
    if agent_type == "random":
        from agents.random_agent import RandomAgent
        return RandomAgent(transforms=transforms, classifier=classifier)
    elif agent_type == "ga":
        from agents.ga_agent import GAAgent
        return GAAgent(transforms=transforms, classifier=classifier, **kwargs)
    elif agent_type == "mab":
        from agents.mab_agent import MABAgent
        return MABAgent(transforms=transforms, classifier=classifier, **kwargs)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
