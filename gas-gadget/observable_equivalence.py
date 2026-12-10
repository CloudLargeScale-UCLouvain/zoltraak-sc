#!/usr/bin/env python3
"""
Observable-behaviour equivalence for counterfactual replay.

The base gadget scores equivalence by transaction STATUS (+ a gas delta). That
answers "does A' succeed/fail like A" but not the paper's threat-model definition
("A' produces the same return data and the same storage writes for the same
input"). This module adds that stronger check, as SEPARATE metrics, so both can
be reported side by side:

    Metric 1 (existing): status-equivalent   -> both_succeed
    Metric 2 (this file): observably-equivalent -> both_succeed AND
                          same return data AND same storage writes AND same logs

It compares three observables of the SAME real transaction, once with code A and
once with code A' (via anvil_setCode), on identical pre-state:

  * return data  -- top-level output, from debug_traceTransaction callTracer
  * storage      -- post-state storage writes for every touched account, from
                    debug_traceTransaction prestateTracer(diffMode) [balances and
                    nonces are IGNORED: they legitimately differ by the gas the
                    two codes spend, which is the A6 axis, not behaviour]
  * logs         -- (address, topics, data) from the receipt

Graceful degradation: if a node does not support a tracer, the affected
dimension is reported as None (unknown) rather than raising, so the status/gas
metric is never lost.

Requires an anvil (or other debug_traceTransaction-capable) endpoint.
"""
from __future__ import annotations

from typing import Any, Optional


def _norm_hex(v: Any) -> str:
    if not isinstance(v, str):
        return ""
    return (v[2:] if v.startswith(("0x", "0X")) else v).lower()


# ---------------------------------------------------------------- extraction

def trace_return_data(rpc, tx_hash: str) -> Optional[str]:
    """Top-level return data of the mined tx (callTracer .output). None if the
    tracer is unavailable."""
    ok, res = rpc.try_call("debug_traceTransaction", [tx_hash, {"tracer": "callTracer"}])
    if not ok or not isinstance(res, dict):
        return None
    return _norm_hex(res.get("output", "0x"))


def trace_storage_writes(rpc, tx_hash: str) -> Optional[dict[str, dict[str, str]]]:
    """Post-transaction storage per touched account (prestateTracer diffMode).
    Returns {address: {slot: value}} with balances/nonces/code dropped. None if
    the tracer is unavailable."""
    ok, res = rpc.try_call(
        "debug_traceTransaction",
        [tx_hash, {"tracer": "prestateTracer", "tracerConfig": {"diffMode": True}}],
    )
    if not ok or not isinstance(res, dict):
        return None
    post = res.get("post") or {}
    out: dict[str, dict[str, str]] = {}
    for addr, state in post.items():
        storage = (state or {}).get("storage") or {}
        if storage:
            out[_norm_hex(addr)] = {_norm_hex(k): _norm_hex(v) for k, v in storage.items()}
    return out


def receipt_logs(receipt: dict[str, Any]) -> list[tuple[str, tuple[str, ...], str]]:
    """Normalised (address, topics, data) list from a receipt, order-preserved."""
    logs = receipt.get("logs") or []
    out = []
    for lg in logs:
        out.append((
            _norm_hex(lg.get("address")),
            tuple(_norm_hex(t) for t in (lg.get("topics") or [])),
            _norm_hex(lg.get("data")),
        ))
    return out


# ---------------------------------------------------------------- comparison

def capture_observables(rpc, tx_hash: str) -> dict[str, Any]:
    """Capture return data + storage writes of one mined tx. Call this WHILE the
    tx is still on the node (before any snapshot revert)."""
    return {
        "return_data": trace_return_data(rpc, tx_hash),
        "storage_writes": trace_storage_writes(rpc, tx_hash),
    }


def compare_captured(
    original_capture: dict[str, Any],
    transformed_capture: dict[str, Any],
    original_receipt: dict[str, Any],
    transformed_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Compare pre-captured observables (see capture_observables) plus receipt
    logs. Use this variant when the original tx has already been reverted off the
    node, so it can no longer be traced — capture at run time, compare at the end."""
    o_ret = original_capture.get("return_data")
    t_ret = transformed_capture.get("return_data")
    o_sto = original_capture.get("storage_writes")
    t_sto = transformed_capture.get("storage_writes")
    return _assemble(o_ret, t_ret, o_sto, t_sto, original_receipt, transformed_receipt)


def compare_observables(
    rpc,
    original_tx_hash: str,
    transformed_tx_hash: str,
    original_receipt: dict[str, Any],
    transformed_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Convenience path when BOTH txs are still traceable (no revert in between)."""
    o_ret = trace_return_data(rpc, original_tx_hash)
    t_ret = trace_return_data(rpc, transformed_tx_hash)
    o_sto = trace_storage_writes(rpc, original_tx_hash)
    t_sto = trace_storage_writes(rpc, transformed_tx_hash)
    return _assemble(o_ret, t_ret, o_sto, t_sto, original_receipt, transformed_receipt)


def _assemble(o_ret, t_ret, o_sto, t_sto, original_receipt, transformed_receipt) -> dict[str, Any]:
    o_log = receipt_logs(original_receipt)
    t_log = receipt_logs(transformed_receipt)

    ret_match = None if (o_ret is None or t_ret is None) else (o_ret == t_ret)
    sto_match = None if (o_sto is None or t_sto is None) else (o_sto == t_sto)
    log_match = o_log == t_log  # always measurable (from receipts)

    # Verdict: a measured mismatch => False. Otherwise require the SUBSTANTIVE
    # dimensions (return data AND storage) to have been measured — logs alone do
    # not establish observable equivalence — else the verdict is None (unknown).
    if False in (ret_match, sto_match, log_match):
        observable_equivalent = False
    elif ret_match is None or sto_match is None:
        observable_equivalent = None
    else:
        observable_equivalent = True

    return {
        "observable_return_data_match": ret_match,
        "observable_storage_match": sto_match,
        "observable_logs_match": log_match,
        "observable_equivalent": observable_equivalent,
        "observable_return_data_original": o_ret,
        "observable_return_data_transformed": t_ret,
        "observable_n_logs_original": len(o_log),
        "observable_n_logs_transformed": len(t_log),
        "observable_storage_measured": o_sto is not None and t_sto is not None,
    }
