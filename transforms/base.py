"""
Base transform interface and registry.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Type


class BaseTransform(ABC):
    """Abstract base class for all bytecode transforms."""

    name: str = ""
    description: str = ""
    estimated_cost: int = 0  # expected bytes added per application

    @abstractmethod
    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        """
        Apply the transform to bytecode.

        Args:
            bytecode: Hex bytecode string (no 0x prefix).
            budget: Remaining byte budget (None = no limit).
            record: If provided, replay a previous application deterministically.

        Returns:
            (new_bytecode, transform_record) for deterministic replay.
        """
        ...

    def is_feasible(self, budget: int) -> bool:
        """Check if this transform can fit within the remaining budget."""
        return self.estimated_cost <= budget + 50

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, cost~{self.estimated_cost}B)"


# Global registry
REGISTRY: Dict[str, Type[BaseTransform]] = {}

def register(cls: Type[BaseTransform]) -> Type[BaseTransform]:
    """Decorator to register a transform class."""
    REGISTRY[cls.name] = cls
    return cls


def get_all_transforms(
    active: Optional[List[str]] = None,
) -> List[BaseTransform]:
    """
    Instantiate registered transforms, optionally filtered to an active set.

    Args:
        active: If provided, only return transforms whose names are in this list.
            Raises ValueError if any name doesn't match a registered transform.
    """
    # Import all transform modules to trigger registration.
    import transforms.nop_injection
    import transforms.opcode_mimicry
    import transforms.cfg_obfuscation
    import transforms.sensitive_dilution
    import transforms.code_rewrite
    import transforms.jumpdest_scatter
    import transforms.live_nops
    import transforms.byte_mimicry

    if active is not None:
        unknown = [n for n in active if n not in REGISTRY]
        if unknown:
            raise ValueError(
                f"Unknown transform(s): {unknown}. "
                f"Available: {sorted(REGISTRY.keys())}"
            )
        return [REGISTRY[n]() for n in active]

    return [cls() for cls in REGISTRY.values()]


def get_transform(name: str) -> BaseTransform:
    """Get a single transform by name."""
    if name not in REGISTRY:
        # Try importing
        get_all_transforms()
    if name not in REGISTRY:
        raise ValueError(f"Unknown transform: {name}. Available: {list(REGISTRY.keys())}")
    return REGISTRY[name]()
