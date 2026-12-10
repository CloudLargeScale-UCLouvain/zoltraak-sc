"""
Per-block opcode category features for CFG-GNN.

Each basic block is represented by a feature vector counting opcodes
in semantic categories. This is inspired by ByteEye's feature extraction
but adapted for malicious-vs-benign classification (not vulnerability
detection).

Categories (20 dimensions):
  0  arithmetic     ADD, MUL, SUB, DIV, SDIV, MOD, SMOD, ADDMOD, MULMOD, EXP, SIGNEXTEND
  1  comparison     LT, GT, SLT, SGT, EQ, ISZERO
  2  bitwise        AND, OR, XOR, NOT, BYTE, SHL, SHR, SAR
  3  keccak         KECCAK256
  4  env_info       ADDRESS..EXTCODEHASH (0x30-0x3F)
  5  block_info     BLOCKHASH..BASEFEE (0x40-0x48)
  6  memory         MLOAD, MSTORE, MSTORE8
  7  storage        SLOAD, SSTORE
  8  flow           JUMP, JUMPI, PC, JUMPDEST
  9  stack_pop      POP
 10  push           PUSH0..PUSH32 (0x5F-0x7F)
 11  dup            DUP1..DUP16 (0x80-0x8F)
 12  swap           SWAP1..SWAP16 (0x90-0x9F)
 13  log            LOG0..LOG4 (0xA0-0xA4)
 14  create         CREATE, CREATE2
 15  call           CALL, CALLCODE, DELEGATECALL, STATICCALL
 16  terminator     STOP, RETURN, REVERT, INVALID, SELFDESTRUCT
 17  other          GAS, MSIZE, CALLDATACOPY, CODECOPY, etc.
 18  n_instructions total instruction count in the block
 19  total_gas      sum of base gas costs for all instructions
"""

from typing import List

import numpy as np

from evm.opcodes import OPCODES
from classifiers.cfg_gnn.cfg_builder import BasicBlock

NUM_FEATURES = 20

# Map opcode byte -> category index
_OPCODE_CATEGORY = {}

# 0: arithmetic (0x01-0x0B)
for b in range(0x01, 0x0C):
    _OPCODE_CATEGORY[b] = 0

# 1: comparison (0x10-0x15)
for b in range(0x10, 0x16):
    _OPCODE_CATEGORY[b] = 1

# 2: bitwise (0x16-0x1D)
for b in range(0x16, 0x1E):
    _OPCODE_CATEGORY[b] = 2

# 3: keccak
_OPCODE_CATEGORY[0x20] = 3

# 4: environment info (0x30-0x3F)
for b in range(0x30, 0x40):
    _OPCODE_CATEGORY[b] = 4

# 5: block info (0x40-0x48)
for b in range(0x40, 0x49):
    _OPCODE_CATEGORY[b] = 5

# 6: memory
_OPCODE_CATEGORY[0x51] = 6  # MLOAD
_OPCODE_CATEGORY[0x52] = 6  # MSTORE
_OPCODE_CATEGORY[0x53] = 6  # MSTORE8

# 7: storage
_OPCODE_CATEGORY[0x54] = 7  # SLOAD
_OPCODE_CATEGORY[0x55] = 7  # SSTORE

# 8: flow
_OPCODE_CATEGORY[0x56] = 8  # JUMP
_OPCODE_CATEGORY[0x57] = 8  # JUMPI
_OPCODE_CATEGORY[0x58] = 8  # PC
_OPCODE_CATEGORY[0x5B] = 8  # JUMPDEST

# 9: stack_pop
_OPCODE_CATEGORY[0x50] = 9  # POP

# 10: push (PUSH0..PUSH32)
for b in range(0x5F, 0x80):
    _OPCODE_CATEGORY[b] = 10

# 11: dup (DUP1..DUP16)
for b in range(0x80, 0x90):
    _OPCODE_CATEGORY[b] = 11

# 12: swap (SWAP1..SWAP16)
for b in range(0x90, 0xA0):
    _OPCODE_CATEGORY[b] = 12

# 13: log (LOG0..LOG4)
for b in range(0xA0, 0xA5):
    _OPCODE_CATEGORY[b] = 13

# 14: create
_OPCODE_CATEGORY[0xF0] = 14  # CREATE
_OPCODE_CATEGORY[0xF5] = 14  # CREATE2

# 15: call
_OPCODE_CATEGORY[0xF1] = 15  # CALL
_OPCODE_CATEGORY[0xF2] = 15  # CALLCODE
_OPCODE_CATEGORY[0xF4] = 15  # DELEGATECALL
_OPCODE_CATEGORY[0xFA] = 15  # STATICCALL

# 16: terminator
for b in (0x00, 0xF3, 0xFD, 0xFE, 0xFF):
    _OPCODE_CATEGORY[b] = 16

# 17: other — anything not in the above categories
# (GAS=0x5A, MSIZE=0x59, etc.)
_OPCODE_CATEGORY[0x59] = 17  # MSIZE
_OPCODE_CATEGORY[0x5A] = 17  # GAS


def block_features(block: BasicBlock) -> np.ndarray:
    """
    Extract a feature vector for a single basic block.

    Returns:
        np.ndarray of shape (NUM_FEATURES,) with float32 values.
    """
    feats = np.zeros(NUM_FEATURES, dtype=np.float32)

    total_gas = 0
    for inst in block.instructions:
        cat = _OPCODE_CATEGORY.get(inst.opcode, 17)
        feats[cat] += 1

        op_def = OPCODES.get(inst.opcode)
        if op_def is not None:
            total_gas += op_def.gas

    feats[18] = len(block.instructions)
    feats[19] = total_gas

    return feats


def cfg_to_feature_matrix(blocks: List[BasicBlock]) -> np.ndarray:
    """
    Extract features for all blocks in a CFG.

    Returns:
        np.ndarray of shape (n_blocks, NUM_FEATURES).
    """
    if not blocks:
        return np.zeros((1, NUM_FEATURES), dtype=np.float32)

    return np.stack([block_features(b) for b in blocks])
