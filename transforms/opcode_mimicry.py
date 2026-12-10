"""
Targeted opcode injection transform.

Computes which opcodes are under-represented in a malicious sample
relative to the benign mean, then injects exactly those opcodes
in a single unreachable dead-code block at a safe position.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from evm.disassembler import normalize_hex, disassemble
from evm.insertion import insert_dead_code_blocks
from core.config import PROJECT_ROOT
from transforms.base import BaseTransform, register


# Opcode injection templates: dead code inside unreachable JUMP-over blocks.
# Stack neutrality is not required (code never executes), but maintained where
# simple.  Templates only need to be valid bytecode for the disassembler to
# parse and count the target opcode.
INJECTION_TEMPLATES: Dict[str, str] = {
    # --- Original templates (stack-neutral) ---
    "PUSH1":  "600050",              # PUSH1 0x00, POP
    "PUSH2":  "61000050",            # PUSH2 0x0000, POP
    "POP":    "600050",              # PUSH1, POP (contains a POP)
    "DUP1":   "600080505050",        # PUSH1, DUP1, POP, POP
    "DUP2":   "60006000815050",      # PUSH1, PUSH1, DUP2, POP, POP
    "SWAP1":  "6000600090505050",    # PUSH1, PUSH1, SWAP1, POP, POP
    "ADD":    "60006001015050",      # PUSH1, PUSH1, ADD, POP
    "SUB":    "60006001035050",      # PUSH1, PUSH1, SUB, POP
    "MUL":    "60016001025050",      # PUSH1, PUSH1, MUL, POP
    "LT":     "60006001105050",      # PUSH1, PUSH1, LT, POP
    "GT":     "60016000115050",      # PUSH1, PUSH1, GT, POP
    "EQ":     "60006000145050",      # PUSH1, PUSH1, EQ, POP
    "ISZERO": "6000155050",          # PUSH1, ISZERO, POP
    "AND":    "60ff60ff165050",      # PUSH1, PUSH1, AND, POP
    "OR":     "60006000175050",      # PUSH1, PUSH1, OR, POP
    "NOT":    "6000195050",          # PUSH1, NOT, POP
    "MLOAD":  "60005150",            # PUSH1, MLOAD, POP
    "MSTORE": "6000600052",          # PUSH1, PUSH1, MSTORE
    "SLOAD":  "60005450",            # PUSH1, SLOAD, POP
    # --- New: top RF feature opcodes (unreachable, never executed) ---
    # RETURNDATASIZE+RETURNDATACOPY+STATICCALL compound block:
    # PUSH1 0 PUSH1 0 PUSH1 0 PUSH1 0 PUSH1 0 GAS STATICCALL POP
    # RETURNDATASIZE POP PUSH1 0 PUSH1 0 RETURNDATASIZE RETURNDATACOPY
    # Gives: +1 STATICCALL, +1 GAS, +2 RETURNDATASIZE, +1 RETURNDATACOPY
    "STATICCALL":      "60006000600060006000"  # 5x PUSH1 0
                       "5a"                     # GAS
                       "fa"                     # STATICCALL
                       "50"                     # POP (success flag)
                       "3d"                     # RETURNDATASIZE
                       "50"                     # POP
                       "60006000"               # PUSH1 0, PUSH1 0
                       "3d"                     # RETURNDATASIZE (as size arg)
                       "3e",                    # RETURNDATACOPY (consumes 3)
    # Standalone RETURNDATASIZE: 2 bytes each
    "RETURNDATASIZE":  "3d50",                  # RETURNDATASIZE, POP
    # Standalone RETURNDATACOPY (consumes 3 from stack — unreachable)
    "RETURNDATACOPY":  "6000" "6000" "6000" "3e",  # PUSH1 0 x3, RETURNDATACOPY
    # LOG opcodes (consume N+2 stack items: offset, size, topic1..topicN)
    # Unreachable — stack underflow at runtime is irrelevant
    "LOG0":  "60006000a0",                      # PUSH1 0, PUSH1 0, LOG0 (2 args)
    "LOG1":  "600060006000a1",                  # 3x PUSH1 0, LOG1 (3 args)
    "LOG2":  "6000600060006000a2",              # 4x PUSH1 0, LOG2 (4 args)
    "LOG3":  "60006000600060006000a3",          # 5x PUSH1 0, LOG3 (5 args)
    "LOG4":  "600060006000600060006000a4",      # 6x PUSH1 0, LOG4 (6 args)
    # CALL-family opcodes (unreachable, for histogram shifting)
    "CALL":            "600060006000600060006000" "6000" "f1" "50",  # 7x PUSH1, CALL, POP
    "DELEGATECALL":    "60006000600060006000" "6000" "f4" "50",     # 6x PUSH1, DELEGATECALL, POP
    # REVERT (consumes 2: offset, size)
    "REVERT":          "60006000fd",            # PUSH1 0, PUSH1 0, REVERT
    # Simple zero-arg opcodes: OPCODE POP (2 bytes each)
    "GAS":             "5a50",                  # GAS, POP
    "ADDRESS":         "3050",                  # ADDRESS, POP
    "SELFBALANCE":     "4750",                  # SELFBALANCE, POP
    "CALLDATASIZE":    "3650",                  # CALLDATASIZE, POP
    "CALLER":          "3350",                  # CALLER, POP
    "CALLVALUE":       "3450",                  # CALLVALUE, POP
    "ORIGIN":          "3250",                  # ORIGIN, POP
    # Opcodes needing one arg
    "CALLDATALOAD":    "60003550",              # PUSH1 0, CALLDATALOAD, POP
    "SHL":             "600060001b50",          # PUSH1 0, PUSH1 0, SHL, POP
    "SHR":             "600060001c50",          # PUSH1 0, PUSH1 0, SHR, POP
    # Multi-byte PUSH variants
    "PUSH4":           "630000000050",          # PUSH4 0x00000000, POP
    "PUSH20":          "73" + "00" * 20 + "50", # PUSH20 0x00..., POP
    # Stack manipulation needing more items
    "SWAP2":  "600060006000915050505050",  # 3x PUSH1, SWAP2, 4x POP
    "SWAP3":  "6000600060006000925050505050",  # 4x PUSH1, SWAP3, 4x POP
    "DUP3":   "60006000600082505050505050",    # 3x PUSH1, DUP3, 4x POP
    "DUP4":   "600060006000600083505050505050",  # 4x PUSH1, DUP4, 5x POP
    "DUP5":   "6000600060006000600084505050505050",  # 5x PUSH1, DUP5, 6x POP
}

# Benign profile cache
_BENIGN_MEAN: Optional[np.ndarray] = None
_OPCODE_NAMES: Optional[List[str]] = None


def _load_benign_profile():
    global _BENIGN_MEAN, _OPCODE_NAMES
    if _BENIGN_MEAN is not None:
        return _BENIGN_MEAN, _OPCODE_NAMES
    mean_path = PROJECT_ROOT / "models" / "benign_mean.npy"
    names_path = PROJECT_ROOT / "models" / "opcode_histogram" / "opcode_names.json"
    if not mean_path.exists():
        raise FileNotFoundError(
            f"Benign profile not found at {mean_path}. "
            f"Run: python scripts/compute_benign_profile.py"
        )
    _BENIGN_MEAN = np.load(mean_path)
    if names_path.exists():
        import json
        _OPCODE_NAMES = json.loads(names_path.read_text())
    else:
        from evm.opcodes import opcode_name
        _OPCODE_NAMES = [opcode_name(i) for i in range(256)]
    return _BENIGN_MEAN, _OPCODE_NAMES


def _get_sample_histogram(bytecode: str) -> np.ndarray:
    instructions = disassemble(bytecode)
    hist = np.zeros(256, dtype=np.float64)
    for inst in instructions:
        hist[inst.opcode] += 1
    return hist


@register
class OpcodeMimicryTransform(BaseTransform):
    """
    Per-sample benign profile gap injection (~600 bytes, budget-adaptive).

    Computes which opcodes are under-represented vs the benign mean,
    then injects dead-code blocks containing those opcodes at a safe position.
    """

    name = "OPCODE_MIMICRY"
    description = "Inject opcodes to shift histogram toward benign mean"
    estimated_cost = 1000

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)

        if record is not None:
            return self._replay(bytecode, record)

        return self._fresh(bytecode, budget)

    def _fresh(self, bytecode: str, budget: Optional[int]) -> Tuple[str, dict]:
        benign_mean, opcode_names = _load_benign_profile()
        sample_hist = _get_sample_histogram(bytecode)

        deficit = benign_mean - sample_hist

        targets = {}  # name -> copies_needed
        for i, (name, d) in enumerate(zip(opcode_names, deficit)):
            if d > 0 and name in INJECTION_TEMPLATES:
                targets[name] = min(int(np.ceil(d)), 40)

        if budget is not None:
            max_bytes = min(budget - 50, 1500)
        else:
            max_bytes = 1500

        # Round-robin: inject one copy of each deficit opcode per round,
        # cycling until budget is exhausted. This ensures ALL deficit opcodes
        # get coverage rather than spending the entire budget on whichever
        # opcode has the largest raw deficit (e.g. PUSH1).
        # Fully black-box: no model internals, just benign profile + sample.
        payload_parts = []
        injected = []
        total_bytes = 0
        remaining = dict(targets)  # copies still needed per opcode

        while remaining and total_bytes < max_bytes:
            made_progress = False
            for name in list(remaining):
                template = INJECTION_TEMPLATES[name]
                template_bytes = len(template) // 2
                if total_bytes + template_bytes > max_bytes:
                    continue
                payload_parts.append(template)
                injected.append(name)
                total_bytes += template_bytes
                remaining[name] -= 1
                if remaining[name] <= 0:
                    del remaining[name]
                made_progress = True
            if not made_progress:
                break

        if not payload_parts:
            return bytecode, {"no_targets": True}

        payload_hex = "".join(payload_parts)

        # Insert as a single wrapped dead-code block at a safe position
        result, ins_rec = insert_dead_code_blocks(bytecode, [payload_hex])

        out_record = {
            "payload_hex": payload_hex,
            "targets": targets,
            "injected": injected,
            "ins": ins_rec,
        }
        return result, out_record

    def _replay(self, bytecode: str, record: dict) -> Tuple[str, dict]:
        if record.get("no_targets"):
            return bytecode, record

        payload_hex = record["payload_hex"]
        ins_rec = record.get("ins")
        result, new_ins_rec = insert_dead_code_blocks(bytecode, [payload_hex], ins_rec)
        return result, {**record, "ins": new_ins_rec}
