#!/usr/bin/env python3
"""
Grouped receipt-based counterfactual replay for phishing bytecode mappings.

This runner is optimized for archives that contain many bytecode_mapping.json
files over the same set of original contracts.  For each selected historical
transaction it:

1. forks at B-1,
2. replays the prefix transactions before the target transaction in block B,
3. validates the original transaction receipt against the historical receipt,
4. reuses that exact pre-target snapshot to execute every A' variant,
5. appends one row per (mapping, contract, tx) to a combined CSV.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
import sys
import time
import zipfile
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from counterfactual_receipt import (
    PrototypeError,
    RpcClient,
    find_target_index,
    free_port,
    maybe_limit_prefix,
    normalize_hex,
    parse_quantity,
    revert_snapshot_and_clear_pool,
    send_impersonated,
    start_anvil,
    stop_anvil,
    to_quantity,
    wait_for_rpc,
)


SUCCESSFUL_ORIGINAL_CATEGORIES = {
    "both_succeed",
    "both_succeed_equal_gas",
    "both_succeed_different_gas",
    "original_succeeds_transformed_reverts",
}

CSV_FIELDS = [
    "dataset",
    "classifier",
    "run",
    "mapping_id",
    "mapping_json",
    "label",
    "address",
    "tx_hash",
    "candidate_source_files",
    "target_block",
    "parent_block",
    "target_index_in_block",
    "prefix_txs_replayed",
    "ok",
    "error",
    "validated_original_receipt_match",
    "parent_code_matches_mapping_original",
    "counterfactual_outcome",
    "historical_gas_used",
    "historical_status",
    "local_original_gas_used",
    "local_original_status",
    "local_original_trace_json",
    "local_original_trace_log",
    "local_original_trace_error",
    "local_transformed_gas_used",
    "local_transformed_status",
    "local_transformed_trace_json",
    "local_transformed_trace_log",
    "local_transformed_trace_error",
    "relaxed_gas_on_oog_enabled",
    "local_transformed_failure_kind",
    "local_transformed_failure_reason",
    "local_transformed_oog_detected",
    "local_transformed_relaxed_attempted",
    "local_transformed_relaxed_gas_limit",
    "local_transformed_relaxed_sender_balance_adjusted",
    "local_transformed_relaxed_sender_balance_before",
    "local_transformed_relaxed_sender_balance_after",
    "local_transformed_relaxed_gas_used",
    "local_transformed_relaxed_status",
    "local_transformed_relaxed_outcome",
    "local_transformed_relaxed_trace_json",
    "local_transformed_relaxed_trace_log",
    "local_transformed_relaxed_trace_error",
    "local_transformed_relaxed_failure_kind",
    "local_transformed_relaxed_failure_reason",
    "local_transformed_relaxed_error",
    "relaxed_gas_delta_if_validated",
    "gas_delta_if_validated",
    "unvalidated_gas_delta",
    "original_bytecode_bytes",
    "transformed_bytecode_bytes",
    "original_bytecode_sha256",
    "transformed_bytecode_sha256",
    "elapsed_group_seconds",
    "elapsed_variant_seconds",
]

TRACE_PATH_FIELDS = (
    "local_original_trace_json",
    "local_original_trace_log",
    "local_transformed_trace_json",
    "local_transformed_trace_log",
    "local_transformed_relaxed_trace_json",
    "local_transformed_relaxed_trace_log",
)

RETRYABLE_GROUP_ERROR_MARKERS = (
    "rate limit",
    "429",
    "anvil rpc did not become ready",
    "upstream request failed",
    "read timed out",
    "connection refused",
    "failed to establish a new connection",
    "replacement transaction underpriced",
)


_PROCESS_WORKER_ARGS: argparse.Namespace | None = None
_PROCESS_WORKER_VARIANTS: dict[tuple[str, str], list["Variant"]] = {}


@dataclass(frozen=True)
class Variant:
    dataset: str
    classifier: str
    run: str
    mapping_id: str
    mapping_json: Path
    label: str
    address: str
    original_bytecode: str
    transformed_bytecode: str


@dataclass(frozen=True)
class Candidate:
    label: str
    address: str
    tx_hash: str
    source_files: tuple[str, ...]
    target_index_in_block: int
    target_block: int
    parent_block: int


@dataclass
class TransformedReplay:
    receipt: dict[str, Any] | None
    error: str | None
    trace: dict[str, Any] | None
    relaxed_attempted: bool = False
    relaxed_gas_limit: int | None = None
    relaxed_sender_balance_adjusted: bool = False
    relaxed_sender_balance_before: int | None = None
    relaxed_sender_balance_after: int | None = None
    relaxed_receipt: dict[str, Any] | None = None
    relaxed_error: str | None = None
    relaxed_trace: dict[str, Any] | None = None


@dataclass
class RelaxedReplayNode:
    args: argparse.Namespace
    parent_block: int
    prefix_txs: list[dict[str, Any]]
    block: dict[str, Any]
    top_up_senders: bool
    process: Any = None
    client: RpcClient | None = None

    def get_client(self) -> RpcClient:
        if self.client is not None:
            return self.client

        relaxed_args = argparse.Namespace(**vars(self.args))
        relaxed_args.trace = False
        relaxed_args.trace_failures = False
        relaxed_args.anvil_arg = list(self.args.anvil_arg)
        port = free_port()
        self.process = start_anvil(relaxed_args, self.parent_block, port)
        self.client = RpcClient(
            f"http://127.0.0.1:{port}",
            timeout=self.args.local_rpc_timeout,
        )
        try:
            wait_for_rpc(self.client)
            for prefix_tx in self.prefix_txs:
                send_impersonated(
                    self.client,
                    prefix_tx,
                    self.block,
                    top_up_sender=self.top_up_senders,
                )
        except Exception:
            self.close()
            raise
        return self.client

    def close(self) -> None:
        if self.process is not None:
            stop_anvil(self.process)
        self.process = None
        self.client = None


def log(message: str) -> None:
    print(message, flush=True)


def duration(seconds: float) -> str:
    total = max(int(seconds), 0)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def byte_len(hex_value: str) -> int:
    return max((len(hex_value) - 2) // 2, 0)


def mapping_paths(zip_path: Path, dataset: str) -> list[str]:
    with zipfile.ZipFile(zip_path) as archive:
        paths = [
            name
            for name in archive.namelist()
            if name.startswith(f"{dataset}/")
            and name.endswith("/bytecode_mapping.json")
            and not name.startswith("__MACOSX/")
        ]
    return sorted(paths)


def extract_inputs(zip_path: Path, output_root: Path, dataset: str) -> list[Path]:
    inputs_root = output_root / "inputs"
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as archive:
        wanted: list[str] = []
        for name in archive.namelist():
            if not name.startswith(f"{dataset}/") or name.startswith("__MACOSX/"):
                continue
            if name.endswith("/bytecode_mapping.json") or name.endswith("/summary.json"):
                wanted.append(name)

        for name in sorted(wanted):
            relative = Path(*Path(name).parts[1:])
            destination = inputs_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
            if destination.name == "bytecode_mapping.json":
                extracted.append(destination)
    return sorted(extracted)


def parse_mapping_identity(path: Path, inputs_root: Path, dataset: str) -> tuple[str, str, str]:
    relative = path.relative_to(inputs_root)
    parts = relative.parts
    if len(parts) < 3:
        raise PrototypeError(f"unexpected mapping path: {path}")
    classifier = parts[0]
    run = parts[1]
    mapping_id = f"{classifier}/{run}"
    return dataset, classifier, run if run else mapping_id


def load_variants(
    mapping_jsons: list[Path],
    inputs_root: Path,
    dataset: str,
) -> tuple[dict[str, list[Variant]], list[dict[str, Any]]]:
    variants: dict[str, list[Variant]] = defaultdict(list)
    invalid: list[dict[str, Any]] = []
    for mapping_json in mapping_jsons:
        map_dataset, classifier, run = parse_mapping_identity(mapping_json, inputs_root, dataset)
        mapping_id = f"{classifier}/{run}"
        data = json.loads(mapping_json.read_text())
        if not isinstance(data, dict):
            raise PrototypeError(f"expected object in {mapping_json}")
        for label, entry in data.items():
            if not entry.get("address") or not entry.get("original_bytecode") or not entry.get("final_bytecode"):
                invalid.append(
                    {
                        "dataset": map_dataset,
                        "classifier": classifier,
                        "run": run,
                        "mapping_id": mapping_id,
                        "mapping_json": str(mapping_json),
                        "label": label,
                        "address": entry.get("address"),
                        "evasive": entry.get("evasive"),
                        "reason": "missing address/original_bytecode/final_bytecode",
                    }
                )
                continue
            try:
                address = str(entry["address"]).lower()
                original = normalize_hex(str(entry["original_bytecode"]))
                transformed = normalize_hex(str(entry["final_bytecode"]))
            except Exception as exc:  # noqa: BLE001 - skip only this variant.
                invalid.append(
                    {
                        "dataset": map_dataset,
                        "classifier": classifier,
                        "run": run,
                        "mapping_id": mapping_id,
                        "mapping_json": str(mapping_json),
                        "label": label,
                        "address": entry.get("address"),
                        "evasive": entry.get("evasive"),
                        "reason": f"invalid bytecode/address field: {exc}",
                    }
                )
                continue
            variants[label].append(
                Variant(
                    dataset=map_dataset,
                    classifier=classifier,
                    run=run,
                    mapping_id=mapping_id,
                    mapping_json=mapping_json,
                    label=label,
                    address=address,
                    original_bytecode=original,
                    transformed_bytecode=transformed,
                )
            )
    return dict(sorted(variants.items())), invalid


def write_invalid_variants(output_root: Path, rows: list[dict[str, Any]]) -> None:
    path = output_root / "invalid_variants.csv"
    keys = ["dataset", "classifier", "run", "mapping_id", "mapping_json", "label", "address", "evasive", "reason"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def candidate_csv_paths(output_root: Path, explicit: list[str]) -> list[Path]:
    if explicit:
        return [Path(item) for item in explicit]
    paths = sorted(Path("replay_results").glob("*/outcome_breakdown.csv"))
    output_root_resolved = output_root.resolve()
    return [path for path in paths if output_root_resolved not in path.resolve().parents]


def row_original_succeeded(row: dict[str, str]) -> bool:
    if row.get("local_original_status"):
        return row.get("local_original_status") == "0x1"
    category = row.get("category", "")
    if category.startswith("skipped::") or row.get("skip_reason"):
        return False
    if category not in SUCCESSFUL_ORIGINAL_CATEGORIES:
        return False
    value = row.get("original_call_success")
    return value in {"True", "true", "1", True}


def load_candidate_hashes(paths: list[Path], labels: set[str]) -> dict[str, OrderedDict[str, set[str]]]:
    candidates: dict[str, OrderedDict[str, set[str]]] = {
        label: OrderedDict() for label in sorted(labels)
    }
    for path in paths:
        if not path.exists():
            raise PrototypeError(f"candidate CSV not found: {path}")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                label = row.get("label")
                tx_hash = (row.get("tx_hash") or "").lower()
                if label not in candidates or not tx_hash.startswith("0x"):
                    continue
                if not row_original_succeeded(row):
                    continue
                candidates[label].setdefault(tx_hash, set()).add(str(path))
    return candidates


def load_failed_variant_keys(paths: list[Path]) -> dict[tuple[str, str], set[str]]:
    failed: dict[tuple[str, str], set[str]] = defaultdict(set)
    for path in paths:
        if not path.exists():
            raise PrototypeError(f"candidate CSV not found: {path}")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                label = row.get("label") or ""
                tx_hash = (row.get("tx_hash") or "").lower()
                mapping_id = row.get("mapping_id") or ""
                if (
                    label
                    and tx_hash.startswith("0x")
                    and mapping_id
                    and row.get("local_original_status") == "0x1"
                    and row.get("local_transformed_status") != "0x1"
                ):
                    failed[(label, tx_hash)].add(mapping_id)
    return failed


def representative_by_label(variants_by_label: dict[str, list[Variant]]) -> dict[str, Variant]:
    representatives: dict[str, Variant] = {}
    for label, variants in variants_by_label.items():
        if not variants:
            continue
        first = variants[0]
        for variant in variants[1:]:
            if variant.address != first.address:
                raise PrototypeError(f"{label}: inconsistent address across mappings")
        representatives[label] = first
    return representatives


def build_plan(
    *,
    rpc: RpcClient,
    candidates_by_label: dict[str, OrderedDict[str, set[str]]],
    representatives: dict[str, Variant],
    max_txs_per_contract: int,
    max_prefix_txs: int,
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    plan: list[Candidate] = []
    skipped: list[dict[str, Any]] = []
    total_labels = len(representatives)
    for label_index, label in enumerate(sorted(representatives), start=1):
        rep = representatives[label]
        accepted: list[Candidate] = []
        label_candidates = candidates_by_label.get(label, OrderedDict())
        log(
            f"planning {label_index}/{total_labels} {label}: "
            f"candidate_txs={len(label_candidates)}"
        )
        for tx_hash, source_files in label_candidates.items():
            try:
                tx = rpc.call("eth_getTransactionByHash", [tx_hash])
                receipt = rpc.call("eth_getTransactionReceipt", [tx_hash])
                if not tx or not receipt:
                    skipped.append({"label": label, "tx_hash": tx_hash, "reason": "tx_or_receipt_missing"})
                    continue
                if (tx.get("to") or "").lower() != rep.address:
                    skipped.append({"label": label, "tx_hash": tx_hash, "reason": "not_direct_call"})
                    continue
                if receipt.get("status") != "0x1":
                    skipped.append({"label": label, "tx_hash": tx_hash, "reason": "historical_status_not_success"})
                    continue
                target_index = parse_quantity(tx.get("transactionIndex"))
                if max_prefix_txs > 0 and target_index > max_prefix_txs:
                    skipped.append(
                        {
                            "label": label,
                            "tx_hash": tx_hash,
                            "reason": "prefix_too_long",
                            "target_index_in_block": target_index,
                        }
                    )
                    continue
                block_number = parse_quantity(tx.get("blockNumber"))
                accepted.append(
                    Candidate(
                        label=label,
                        address=rep.address,
                        tx_hash=tx_hash,
                        source_files=tuple(sorted(source_files)),
                        target_index_in_block=target_index,
                        target_block=block_number,
                        parent_block=block_number - 1,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - recorded in skipped plan.
                skipped.append({"label": label, "tx_hash": tx_hash, "reason": f"plan_error: {exc}"})

        accepted.sort(key=lambda item: (item.target_index_in_block, item.tx_hash))
        plan.extend(accepted[:max_txs_per_contract])
        log(f"planning {label}: selected={len(accepted[:max_txs_per_contract])}")
    return plan, skipped


def write_plan(output_root: Path, plan: list[Candidate], skipped: list[dict[str, Any]]) -> None:
    with (output_root / "tx_plan.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "address",
                "tx_hash",
                "target_block",
                "parent_block",
                "target_index_in_block",
                "candidate_source_files",
            ],
        )
        writer.writeheader()
        for item in plan:
            writer.writerow(
                {
                    "label": item.label,
                    "address": item.address,
                    "tx_hash": item.tx_hash,
                    "target_block": item.target_block,
                    "parent_block": item.parent_block,
                    "target_index_in_block": item.target_index_in_block,
                    "candidate_source_files": ";".join(item.source_files),
                }
            )
    with (output_root / "tx_plan_skipped.csv").open("w", newline="") as handle:
        keys = ["label", "tx_hash", "reason", "target_index_in_block"]
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in skipped:
            writer.writerow({key: row.get(key) for key in keys})


def load_existing_plan(output_root: Path) -> list[Candidate] | None:
    path = output_root / "tx_plan.csv"
    if not path.exists():
        return None
    plan: list[Candidate] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            plan.append(
                Candidate(
                    label=row["label"],
                    address=row["address"],
                    tx_hash=row["tx_hash"].lower(),
                    source_files=tuple(filter(None, row.get("candidate_source_files", "").split(";"))),
                    target_index_in_block=int(row["target_index_in_block"]),
                    target_block=int(row["target_block"]),
                    parent_block=int(row["parent_block"]),
                )
            )
    return plan


def receipt_summary(receipt: dict[str, Any] | None) -> tuple[str | None, str | None, int | None]:
    if receipt is None:
        return None, None, None
    gas_hex = receipt.get("gasUsed")
    return gas_hex, receipt.get("status"), parse_quantity(gas_hex)


def base_error_row(
    *,
    variant: Variant,
    candidate: Candidate,
    error: str,
    elapsed_group_seconds: float,
) -> dict[str, Any]:
    return {
        "dataset": variant.dataset,
        "classifier": variant.classifier,
        "run": variant.run,
        "mapping_id": variant.mapping_id,
        "mapping_json": str(variant.mapping_json),
        "label": candidate.label,
        "address": candidate.address,
        "tx_hash": candidate.tx_hash,
        "candidate_source_files": ";".join(candidate.source_files),
        "target_block": candidate.target_block,
        "parent_block": candidate.parent_block,
        "target_index_in_block": candidate.target_index_in_block,
        "prefix_txs_replayed": "",
        "ok": False,
        "error": error,
        "validated_original_receipt_match": "",
        "parent_code_matches_mapping_original": "",
        "counterfactual_outcome": "",
        "historical_gas_used": "",
        "historical_status": "",
        "local_original_gas_used": "",
        "local_original_status": "",
        "local_original_trace_json": "",
        "local_original_trace_log": "",
        "local_original_trace_error": "",
        "local_transformed_gas_used": "",
        "local_transformed_status": "",
        "local_transformed_trace_json": "",
        "local_transformed_trace_log": "",
        "local_transformed_trace_error": "",
        "relaxed_gas_on_oog_enabled": "",
        "local_transformed_failure_kind": "",
        "local_transformed_failure_reason": "",
        "local_transformed_oog_detected": "",
        "local_transformed_relaxed_attempted": "",
        "local_transformed_relaxed_gas_limit": "",
        "local_transformed_relaxed_sender_balance_adjusted": "",
        "local_transformed_relaxed_sender_balance_before": "",
        "local_transformed_relaxed_sender_balance_after": "",
        "local_transformed_relaxed_gas_used": "",
        "local_transformed_relaxed_status": "",
        "local_transformed_relaxed_outcome": "",
        "local_transformed_relaxed_trace_json": "",
        "local_transformed_relaxed_trace_log": "",
        "local_transformed_relaxed_trace_error": "",
        "local_transformed_relaxed_failure_kind": "",
        "local_transformed_relaxed_failure_reason": "",
        "local_transformed_relaxed_error": "",
        "relaxed_gas_delta_if_validated": "",
        "gas_delta_if_validated": "",
        "unvalidated_gas_delta": "",
        "original_bytecode_bytes": byte_len(variant.original_bytecode),
        "transformed_bytecode_bytes": byte_len(variant.transformed_bytecode),
        "original_bytecode_sha256": sha256_hex(variant.original_bytecode),
        "transformed_bytecode_sha256": sha256_hex(variant.transformed_bytecode),
        "elapsed_group_seconds": round(elapsed_group_seconds, 3),
        "elapsed_variant_seconds": "",
    }


def variant_row(
    *,
    variant: Variant,
    candidate: Candidate,
    prefix_count: int,
    historical_receipt: dict[str, Any],
    original_receipt: dict[str, Any],
    transformed: TransformedReplay,
    original_trace: dict[str, Any] | None,
    parent_code_matches: bool,
    relaxed_gas_on_oog_enabled: bool,
    elapsed_group_seconds: float,
    elapsed_variant_seconds: float,
) -> dict[str, Any]:
    transformed_receipt = transformed.receipt
    transformed_error = transformed.error
    transformed_trace = transformed.trace
    historical_gas_hex, historical_status, historical_gas = receipt_summary(historical_receipt)
    original_gas_hex, original_status, original_gas = receipt_summary(original_receipt)
    transformed_gas_hex, transformed_status, transformed_gas = receipt_summary(transformed_receipt)
    relaxed_gas_hex, relaxed_status, relaxed_gas = receipt_summary(transformed.relaxed_receipt)
    validated = historical_gas == original_gas and historical_status == original_status
    original_success = original_status == "0x1"
    transformed_success = transformed_status == "0x1"
    if transformed_error:
        outcome = "transformed_execution_error"
    elif original_success and transformed_success:
        outcome = "both_succeed"
    elif original_success and not transformed_success:
        outcome = "original_succeeds_transformed_fails"
    elif not original_success and transformed_success:
        outcome = "original_fails_transformed_succeeds"
    else:
        outcome = "both_fail"

    comparable_delta = (
        transformed_gas - original_gas
        if validated and original_success and transformed_success and transformed_gas is not None and original_gas is not None
        else None
    )
    unvalidated_delta = (
        transformed_gas - original_gas
        if transformed_gas is not None and original_gas is not None
        else None
    )
    relaxed_delta = (
        relaxed_gas - original_gas
        if (
            validated
            and original_success
            and relaxed_status == "0x1"
            and relaxed_gas is not None
            and original_gas is not None
        )
        else None
    )
    if not transformed.relaxed_attempted:
        relaxed_outcome = "not_attempted"
    elif transformed.relaxed_error:
        relaxed_outcome = "execution_error"
    elif relaxed_status == "0x1":
        relaxed_outcome = "succeeds"
    else:
        relaxed_outcome = "fails"

    return {
        "dataset": variant.dataset,
        "classifier": variant.classifier,
        "run": variant.run,
        "mapping_id": variant.mapping_id,
        "mapping_json": str(variant.mapping_json),
        "label": candidate.label,
        "address": candidate.address,
        "tx_hash": candidate.tx_hash,
        "candidate_source_files": ";".join(candidate.source_files),
        "target_block": candidate.target_block,
        "parent_block": candidate.parent_block,
        "target_index_in_block": candidate.target_index_in_block,
        "prefix_txs_replayed": prefix_count,
        "ok": transformed_error is None,
        "error": transformed_error or "",
        "validated_original_receipt_match": validated,
        "parent_code_matches_mapping_original": parent_code_matches,
        "counterfactual_outcome": outcome,
        "historical_gas_used": historical_gas_hex,
        "historical_status": historical_status,
        "local_original_gas_used": original_gas_hex,
        "local_original_status": original_status,
        "local_original_trace_json": (original_trace or {}).get("json", ""),
        "local_original_trace_log": (original_trace or {}).get("log", ""),
        "local_original_trace_error": (original_trace or {}).get("error", ""),
        "local_transformed_gas_used": transformed_gas_hex or "",
        "local_transformed_status": transformed_status or "",
        "local_transformed_trace_json": (transformed_trace or {}).get("json", ""),
        "local_transformed_trace_log": (transformed_trace or {}).get("log", ""),
        "local_transformed_trace_error": (transformed_trace or {}).get("error", ""),
        "relaxed_gas_on_oog_enabled": relaxed_gas_on_oog_enabled,
        "local_transformed_failure_kind": (transformed_trace or {}).get("failure_kind", ""),
        "local_transformed_failure_reason": (transformed_trace or {}).get("failure_reason", ""),
        "local_transformed_oog_detected": bool((transformed_trace or {}).get("out_of_gas", False)),
        "local_transformed_relaxed_attempted": transformed.relaxed_attempted,
        "local_transformed_relaxed_gas_limit": (
            to_quantity(transformed.relaxed_gas_limit)
            if transformed.relaxed_gas_limit is not None
            else ""
        ),
        "local_transformed_relaxed_sender_balance_adjusted": (
            transformed.relaxed_sender_balance_adjusted
        ),
        "local_transformed_relaxed_sender_balance_before": (
            to_quantity(transformed.relaxed_sender_balance_before)
            if transformed.relaxed_sender_balance_before is not None
            else ""
        ),
        "local_transformed_relaxed_sender_balance_after": (
            to_quantity(transformed.relaxed_sender_balance_after)
            if transformed.relaxed_sender_balance_after is not None
            else ""
        ),
        "local_transformed_relaxed_gas_used": relaxed_gas_hex or "",
        "local_transformed_relaxed_status": relaxed_status or "",
        "local_transformed_relaxed_outcome": relaxed_outcome,
        "local_transformed_relaxed_trace_json": (transformed.relaxed_trace or {}).get("json", ""),
        "local_transformed_relaxed_trace_log": (transformed.relaxed_trace or {}).get("log", ""),
        "local_transformed_relaxed_trace_error": (transformed.relaxed_trace or {}).get("error", ""),
        "local_transformed_relaxed_failure_kind": (
            transformed.relaxed_trace or {}
        ).get("failure_kind", ""),
        "local_transformed_relaxed_failure_reason": (
            transformed.relaxed_trace or {}
        ).get("failure_reason", ""),
        "local_transformed_relaxed_error": transformed.relaxed_error or "",
        "relaxed_gas_delta_if_validated": relaxed_delta if relaxed_delta is not None else "",
        "gas_delta_if_validated": comparable_delta if comparable_delta is not None else "",
        "unvalidated_gas_delta": unvalidated_delta if unvalidated_delta is not None else "",
        "original_bytecode_bytes": byte_len(variant.original_bytecode),
        "transformed_bytecode_bytes": byte_len(variant.transformed_bytecode),
        "original_bytecode_sha256": sha256_hex(variant.original_bytecode),
        "transformed_bytecode_sha256": sha256_hex(variant.transformed_bytecode),
        "elapsed_group_seconds": round(elapsed_group_seconds, 3),
        "elapsed_variant_seconds": round(elapsed_variant_seconds, 3),
    }


def trace_requested(args: argparse.Namespace, receipt: dict[str, Any] | None) -> bool:
    if getattr(args, "trace", False):
        return True
    if getattr(args, "trace_failures", False):
        return receipt is None or receipt.get("status") != "0x1"
    return False


def trace_paths(args: argparse.Namespace, candidate: Candidate, variant: Variant, role: str) -> tuple[Path, Path, Path]:
    trace_dir = Path(args.output_root) / "dynamic_traces" / candidate.label / candidate.tx_hash
    trace_dir.mkdir(parents=True, exist_ok=True)
    if role == "original":
        stem = f"{safe_name(candidate.address)}_original_{safe_name(candidate.tx_hash)}_trace"
    else:
        role_suffix = "transformed_relaxed" if role == "transformed_relaxed" else "transformed"
        stem = (
            f"{safe_name(candidate.address)}_{safe_name(variant.mapping_id)}_"
            f"{role_suffix}_{safe_name(candidate.tx_hash)}_trace"
        )
    compression = getattr(args, "trace_compression", "gzip")
    compression_suffix = ".gz" if compression == "gzip" else ""
    return (
        trace_dir / f"{stem}.json{compression_suffix}",
        trace_dir / f"{stem}.log{compression_suffix}",
        trace_dir / f"{stem}_error.txt",
    )


def trace_transaction(
    anvil: RpcClient,
    tx_hash: str,
    *,
    include_memory: bool = False,
) -> dict[str, Any]:
    config = {
        "disableStorage": True,
        "disableStack": False,
        "disableMemory": not include_memory,
        "enableMemory": include_memory,
        "enableReturnData": True,
    }
    try:
        return anvil.call("debug_traceTransaction", [tx_hash, config])
    except Exception:
        # Some clients support debug_traceTransaction but not every config key.
        return anvil.call("debug_traceTransaction", [tx_hash, {}])


def classify_trace_failure(payload: dict[str, Any]) -> tuple[str, bool]:
    errors = [str(payload.get("error") or "")]
    top_level_steps = [
        step
        for step in payload.get("structLogs") or []
        if step.get("depth") in {None, 0, 1}
    ]
    errors.extend(str(step.get("error") or "") for step in top_level_steps)
    error_text = " ".join(errors).lower()
    compact_error = "".join(character for character in error_text if character.isalnum())

    if "out of gas" in error_text or "outofgas" in compact_error:
        return "out_of_gas", True
    # revm suffixes every OutOfGas halt sub-variant with "OOG"
    # (ReentrancySentryOOG, InvalidOperandOOG, MemoryLimitOOG, PrecompileOOG,
    # BasicOutOfGas, ...). The plain "outofgas" match above does not catch the
    # sub-variant spellings, so those halts were mis-scored as genuine reverts
    # and never handed to the relaxed-gas retry. They ARE out-of-gas: classify
    # them as such so the equivalence rule ("genuine break = failure that is NOT
    # (OOG and recovers under relaxed gas)") is applied consistently regardless
    # of which halt name revm emits. A relaxed retry that still fails (e.g. an
    # InvalidOperand that no gas can satisfy) is then correctly kept as genuine.
    if "oog" in compact_error:
        return "out_of_gas", True
    if "invalid jump" in error_text or "invalidjump" in compact_error:
        return "invalid_jump", False
    if "stack underflow" in error_text or "stackunderflow" in compact_error:
        return "stack_underflow", False
    if "stack overflow" in error_text or "stackoverflow" in compact_error:
        return "stack_overflow", False
    if "invalid opcode" in error_text or "opcode not found" in error_text:
        return "invalid_opcode", False
    if any(step.get("op") == "REVERT" for step in top_level_steps):
        return "revert", False
    if payload.get("failed"):
        return "unknown_failure", False
    return "", False


def decode_revert_data(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw_value = value[2:] if value.startswith("0x") else value
    try:
        raw = bytes.fromhex(raw_value)
    except ValueError:
        return ""
    if len(raw) >= 68 and raw[:4].hex() == "08c379a0":
        length = int.from_bytes(raw[36:68], "big")
        message = raw[68 : 68 + length].decode("utf-8", errors="replace")
        return f'Error("{message}")'
    if len(raw) >= 36 and raw[:4].hex() == "4e487b71":
        return f"Panic(0x{int.from_bytes(raw[4:36], 'big'):x})"
    return ""


def trace_failure_reason(payload: dict[str, Any], failure_kind: str) -> str:
    if payload.get("error"):
        return str(payload["error"])
    top_level_steps = [
        step
        for step in payload.get("structLogs") or []
        if step.get("depth") in {None, 0, 1}
    ]
    for step in reversed(top_level_steps):
        if step.get("error"):
            return str(step["error"])
    decoded = decode_revert_data(payload.get("returnValue"))
    if decoded:
        return decoded
    for step in reversed(top_level_steps):
        if step.get("op") == "REVERT":
            pc = parse_trace_number(step.get("pc"))
            return f"REVERT at pc 0x{pc:x}" if pc is not None else "REVERT"
    if failure_kind:
        return failure_kind
    return ""


def parse_trace_number(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        if value.startswith(("0x", "0X")):
            return int(value, 16)
        return int(value)
    return None


def iter_trace_log_lines(payload: dict[str, Any]):
    yield "trace.local.DebugTrace|MESSAGE COMPUTATION STARTING\n"
    yield (
        "trace.local.DebugTrace|SUMMARY: "
        f"gas={payload.get('gas')} | failed={payload.get('failed')} | "
        f"returnValue={payload.get('returnValue', '')}\n"
    )
    if payload.get("error"):
        yield f"trace.local.DebugTrace|ERROR: {payload['error']}\n"

    for index, step in enumerate(payload.get("structLogs") or []):
        pc = parse_trace_number(step.get("pc"))
        gas = parse_trace_number(step.get("gas"))
        gas_cost = parse_trace_number(step.get("gasCost"))
        pc_text = f"0x{pc:x}" if pc is not None else str(step.get("pc"))
        gas_text = str(gas) if gas is not None else str(step.get("gas"))
        gas_cost_text = str(gas_cost) if gas_cost is not None else str(step.get("gasCost"))
        yield (
            f"trace.local.DebugTrace|STEP {index}: OPCODE: {step.get('op')} | "
            f"pc: {pc_text} | gas: {gas_text} | gasCost: {gas_cost_text} | "
            f"depth: {step.get('depth')} | stack: {step.get('stack', [])!r}\n"
        )
        if step.get("error"):
            yield f"trace.local.DebugTrace|STEP {index} ERROR: {step['error']}\n"

    yield "trace.local.DebugTrace|COMPUTATION COMPLETE\n"


def format_trace_log(payload: dict[str, Any]) -> str:
    return "".join(iter_trace_log_lines(payload))


def write_trace_payload(
    *,
    payload: dict[str, Any],
    json_path: Path,
    log_path: Path,
    compression: str,
) -> None:
    if compression == "gzip":
        with gzip.open(json_path, "wt", compresslevel=3) as handle:
            json.dump(payload, handle, separators=(",", ":"))
            handle.write("\n")
        with gzip.open(log_path, "wt", compresslevel=3) as handle:
            handle.writelines(iter_trace_log_lines(payload))
        return

    with json_path.open("w") as handle:
        json.dump(payload, handle, separators=(",", ":"))
        handle.write("\n")
    with log_path.open("w") as handle:
        handle.writelines(iter_trace_log_lines(payload))


def maybe_write_trace(
    *,
    args: argparse.Namespace,
    anvil: RpcClient,
    candidate: Candidate,
    variant: Variant,
    role: str,
    local_tx_hash: str,
    receipt: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not trace_requested(args, receipt):
        return None

    json_path, log_path, error_path = trace_paths(args, candidate, variant, role)
    try:
        payload = trace_transaction(
            anvil,
            local_tx_hash,
            include_memory=getattr(args, "trace_memory", False),
        )
        failure_kind, out_of_gas = classify_trace_failure(payload)
        failure_reason = trace_failure_reason(payload, failure_kind)
        # Nested out-of-gas: a wrapper (delegatecall proxy, Multicall, try/catch)
        # can catch a callee that ran out of gas and re-emit a clean top-level
        # REVERT, so classify_trace_failure (top-level only) sees "revert". Scan
        # every depth for an OutOfGas halt; if the top level did not already OOG
        # but a deeper frame did, the root cause is gas -- mark it so the
        # relaxed-gas retry fires and the equivalence rule is applied to the true
        # cause. A relaxed retry that still fails keeps it genuine.
        if not out_of_gas:
            for step in payload.get("structLogs") or []:
                err = str(step.get("error") or "")
                compact = "".join(c for c in err.lower() if c.isalnum())
                if "outofgas" in compact or "oog" in compact:
                    out_of_gas = True
                    failure_kind = "out_of_gas"
                    failure_reason = f"nested_oog(depth>={step.get('depth')}): {failure_reason}"
                    break
        write_trace_payload(
            payload=payload,
            json_path=json_path,
            log_path=log_path,
            compression=getattr(args, "trace_compression", "gzip"),
        )
        return {
            "json": str(json_path.resolve()),
            "log": str(log_path.resolve()),
            "error": "",
            "failure_kind": failure_kind,
            "failure_reason": failure_reason,
            "out_of_gas": out_of_gas,
        }
    except Exception as exc:  # noqa: BLE001 - tracing is diagnostic, not core replay.
        error_path.write_text(str(exc) + "\n")
        return {
            "json": "",
            "log": str(error_path.resolve()),
            "error": str(exc),
            "failure_kind": "trace_error",
            "failure_reason": str(exc),
            "out_of_gas": False,
        }


def run_transformed_once(
    *,
    args: argparse.Namespace,
    anvil: RpcClient,
    candidate: Candidate,
    variant: Variant,
    block: dict[str, Any],
    tx: dict[str, Any],
    code: str,
    address: str,
    top_up_senders: bool,
    gas_limit: int | None = None,
    role: str = "transformed",
    write_trace: bool = True,
) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    snapshot = anvil.call("evm_snapshot", [])
    try:
        anvil.call("anvil_setCode", [address, code])
        result = send_impersonated(
            anvil,
            tx,
            block,
            top_up_sender=top_up_senders,
            gas_override=gas_limit,
            receipt_timeout_seconds=300.0 if gas_limit is not None else 60.0,
        )
        receipt = result["receipt"]
        trace = (
            maybe_write_trace(
                args=args,
                anvil=anvil,
                candidate=candidate,
                variant=variant,
                role=role,
                local_tx_hash=result["local_tx_hash"],
                receipt=receipt,
            )
            if write_trace
            else None
        )
        return receipt, None, trace
    except Exception as exc:  # noqa: BLE001 - preserve batch progress.
        return None, str(exc), None
    finally:
        try:
            revert_snapshot_and_clear_pool(anvil, snapshot)
        except Exception:
            pass


def relaxed_block_gas_limit(tx: dict[str, Any], block: dict[str, Any]) -> int:
    strict_limit = parse_quantity(tx.get("gas"))
    block_limit = parse_quantity(block.get("gasLimit"))
    return max(strict_limit, block_limit)


def ensure_relaxed_sender_affordability(
    anvil: RpcClient,
    tx: dict[str, Any],
    gas_limit: int,
) -> tuple[bool, int, int]:
    sender = tx["from"]
    balance = parse_quantity(anvil.call("eth_getBalance", [sender, "latest"]))
    fee_cap = parse_quantity(tx.get("maxFeePerGas") or tx.get("gasPrice"))
    required = parse_quantity(tx.get("value")) + gas_limit * fee_cap
    adjusted_balance = max(balance, required)
    if adjusted_balance != balance:
        anvil.call("anvil_setBalance", [sender, to_quantity(adjusted_balance)])
    return adjusted_balance != balance, balance, adjusted_balance


def run_transformed_with_relaxed_oog(
    *,
    args: argparse.Namespace,
    anvil: RpcClient,
    candidate: Candidate,
    variant: Variant,
    block: dict[str, Any],
    tx: dict[str, Any],
    code: str,
    address: str,
    top_up_senders: bool,
    relaxed_node: RelaxedReplayNode | None = None,
) -> TransformedReplay:
    receipt, error, trace = run_transformed_once(
        args=args,
        anvil=anvil,
        candidate=candidate,
        variant=variant,
        block=block,
        tx=tx,
        code=code,
        address=address,
        top_up_senders=top_up_senders,
    )
    replay = TransformedReplay(receipt=receipt, error=error, trace=trace)
    if not getattr(args, "relaxed_gas_on_oog", False):
        return replay
    if receipt is None or receipt.get("status") == "0x1" or not (trace or {}).get("out_of_gas", False):
        return replay

    replay.relaxed_attempted = True
    replay.relaxed_gas_limit = relaxed_block_gas_limit(tx, block)
    try:
        retry_anvil = relaxed_node.get_client() if relaxed_node is not None else anvil
    except Exception as exc:  # noqa: BLE001 - strict result remains valid.
        replay.relaxed_error = f"relaxed_node_setup_error: {exc}"
        return replay
    try:
        (
            replay.relaxed_sender_balance_adjusted,
            replay.relaxed_sender_balance_before,
            replay.relaxed_sender_balance_after,
        ) = ensure_relaxed_sender_affordability(
            retry_anvil,
            tx,
            replay.relaxed_gas_limit,
        )
    except Exception as exc:  # noqa: BLE001 - strict result remains valid.
        replay.relaxed_error = f"relaxed_sender_affordability_error: {exc}"
        return replay
    replay.relaxed_receipt, replay.relaxed_error, replay.relaxed_trace = run_transformed_once(
        args=args,
        anvil=retry_anvil,
        candidate=candidate,
        variant=variant,
        block=block,
        tx=tx,
        code=code,
        address=address,
        top_up_senders=top_up_senders,
        gas_limit=replay.relaxed_gas_limit,
        role="transformed_relaxed",
        write_trace=False,
    )
    if (
        getattr(args, "trace_failures", False)
        and (
            replay.relaxed_receipt is None
            or replay.relaxed_receipt.get("status") != "0x1"
        )
    ):
        trace_snapshot = anvil.call("evm_snapshot", [])
        try:
            ensure_relaxed_sender_affordability(anvil, tx, replay.relaxed_gas_limit)
            _trace_receipt, trace_error, relaxed_trace = run_transformed_once(
                args=args,
                anvil=anvil,
                candidate=candidate,
                variant=variant,
                block=block,
                tx=tx,
                code=code,
                address=address,
                top_up_senders=top_up_senders,
                gas_limit=replay.relaxed_gas_limit,
                role="transformed_relaxed",
                write_trace=True,
            )
            replay.relaxed_trace = relaxed_trace
            if replay.relaxed_trace is None and trace_error:
                replay.relaxed_trace = {
                    "json": "",
                    "log": "",
                    "error": f"relaxed_trace_replay_error: {trace_error}",
                    "failure_kind": "trace_error",
                    "failure_reason": f"relaxed_trace_replay_error: {trace_error}",
                    "out_of_gas": False,
                }
        except Exception as exc:  # noqa: BLE001 - relaxed receipt remains available.
            replay.relaxed_trace = {
                "json": "",
                "log": "",
                "error": f"relaxed_trace_replay_error: {exc}",
                "failure_kind": "trace_error",
                "failure_reason": f"relaxed_trace_replay_error: {exc}",
                "out_of_gas": False,
            }
        finally:
            try:
                revert_snapshot_and_clear_pool(anvil, trace_snapshot)
            except Exception:
                pass
    return replay


def run_candidate_group(
    *,
    args: argparse.Namespace,
    archive: RpcClient,
    candidate: Candidate,
    variants: list[Variant],
) -> list[dict[str, Any]]:
    group_started = time.time()
    if not variants:
        return []
    representative = variants[0]
    try:
        tx = archive.call("eth_getTransactionByHash", [candidate.tx_hash])
        historical_receipt = archive.call("eth_getTransactionReceipt", [candidate.tx_hash])
        block = archive.call("eth_getBlockByNumber", [to_quantity(candidate.target_block), True])
        parent_code = archive.call("eth_getCode", [candidate.address, to_quantity(candidate.parent_block)])
        parent_code_matches = parent_code.lower() == representative.original_bytecode.lower()
        target_index = find_target_index(block, candidate.tx_hash)
        prefix_txs = maybe_limit_prefix(block["transactions"][:target_index], args.max_prefix_txs)
    except Exception as exc:  # noqa: BLE001 - one row per variant records group failure.
        elapsed = time.time() - group_started
        return [
            base_error_row(
                variant=variant,
                candidate=candidate,
                error=f"group_setup_error: {exc}",
                elapsed_group_seconds=elapsed,
            )
            for variant in variants
        ]

    port = free_port()
    process = start_anvil(args, candidate.parent_block, port)
    anvil = RpcClient(
        f"http://127.0.0.1:{port}",
        timeout=args.local_rpc_timeout,
    )
    relaxed_node: RelaxedReplayNode | None = None
    try:
        wait_for_rpc(anvil)
        for idx, prefix_tx in enumerate(prefix_txs, start=1):
            if args.verbose_prefix:
                log(f"  prefix {idx}/{len(prefix_txs)} {prefix_tx['hash']}")
            send_impersonated(anvil, prefix_tx, block, top_up_sender=args.top_up_senders)

        if args.relaxed_gas_on_oog:
            relaxed_node = RelaxedReplayNode(
                args=args,
                parent_block=candidate.parent_block,
                prefix_txs=prefix_txs,
                block=block,
                top_up_senders=args.top_up_senders,
            )

        original_snapshot = anvil.call("evm_snapshot", [])
        try:
            original_run = send_impersonated(anvil, tx, block, top_up_sender=args.top_up_senders)
            original_receipt = original_run["receipt"]
            original_trace = maybe_write_trace(
                args=args,
                anvil=anvil,
                candidate=candidate,
                variant=representative,
                role="original",
                local_tx_hash=original_run["local_tx_hash"],
                receipt=original_receipt,
            )
        finally:
            revert_snapshot_and_clear_pool(anvil, original_snapshot)

        transformed_cache: dict[str, tuple[TransformedReplay, float]] = {}
        rows: list[dict[str, Any]] = []
        for variant in variants:
            started = time.time()
            code_hash = sha256_hex(variant.transformed_bytecode)
            if variant.transformed_bytecode.lower() == parent_code.lower():
                transformed = TransformedReplay(
                    receipt=original_receipt,
                    error=None,
                    trace=original_trace,
                )
            elif code_hash in transformed_cache:
                transformed, _elapsed = transformed_cache[code_hash]
            else:
                transformed = run_transformed_with_relaxed_oog(
                    args=args,
                    anvil=anvil,
                    candidate=candidate,
                    variant=variant,
                    block=block,
                    tx=tx,
                    code=variant.transformed_bytecode,
                    address=candidate.address,
                    top_up_senders=args.top_up_senders,
                    relaxed_node=relaxed_node,
                )
                transformed_cache[code_hash] = (transformed, time.time() - started)

            rows.append(
                variant_row(
                    variant=variant,
                    candidate=candidate,
                    prefix_count=len(prefix_txs),
                    historical_receipt=historical_receipt,
                    original_receipt=original_receipt,
                    transformed=transformed,
                    original_trace=original_trace,
                    parent_code_matches=parent_code_matches,
                    relaxed_gas_on_oog_enabled=args.relaxed_gas_on_oog,
                    elapsed_group_seconds=time.time() - group_started,
                    elapsed_variant_seconds=time.time() - started,
                )
            )
        return rows
    except Exception as exc:  # noqa: BLE001 - preserve batch progress.
        elapsed = time.time() - group_started
        return [
            base_error_row(
                variant=variant,
                candidate=candidate,
                error=f"group_replay_error: {exc}",
                elapsed_group_seconds=elapsed,
            )
            for variant in variants
        ]
    finally:
        if relaxed_node is not None:
            relaxed_node.close()
        stop_anvil(process)


def execute_candidate_group_with_retries(
    *,
    args: argparse.Namespace,
    candidate: Candidate,
    variants: list[Variant],
) -> tuple[Candidate, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for attempt in range(args.group_retries + 1):
        rows = run_candidate_group(
            args=args,
            archive=RpcClient(args.rpc_url),
            candidate=candidate,
            variants=variants,
        )
        errors = [str(row.get("error") or "").lower() for row in rows]
        retryable = bool(errors) and all(
            error
            and any(marker in error for marker in RETRYABLE_GROUP_ERROR_MARKERS)
            for error in errors
        )
        if not retryable or attempt == args.group_retries:
            return candidate, rows
        time.sleep(args.group_retry_backoff_seconds * (2**attempt))
    return candidate, rows


def process_worker_entry(candidate: Candidate) -> tuple[Candidate, list[dict[str, Any]]]:
    if _PROCESS_WORKER_ARGS is None:
        raise RuntimeError("process worker was not initialized")
    key = (candidate.label, candidate.tx_hash.lower())
    variants = _PROCESS_WORKER_VARIANTS[key]
    try:
        return execute_candidate_group_with_retries(
            args=_PROCESS_WORKER_ARGS,
            candidate=candidate,
            variants=variants,
        )
    except Exception as exc:  # noqa: BLE001 - preserve all other groups.
        return candidate, [
            base_error_row(
                variant=variant,
                candidate=candidate,
                error=f"group_worker_error: {exc}",
                elapsed_group_seconds=0.0,
            )
            for variant in variants
        ]


def append_rows(csv_path: Path, jsonl_path: Path, rows: list[dict[str, Any]], *, write_header: bool) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
    with jsonl_path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def summarize_csv(csv_path: Path) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = {
        "ok": Counter(),
        "validated_original_receipt_match": Counter(),
        "counterfactual_outcome": Counter(),
        "local_transformed_oog_detected": Counter(),
        "local_transformed_relaxed_outcome": Counter(),
        "gas_delta_if_validated": Counter(),
        "mapping_id": Counter(),
        "label": Counter(),
    }
    rows = 0
    numeric_deltas: list[int] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            for key in counts:
                counts[key][str(row.get(key, ""))] += 1
            delta = row.get("gas_delta_if_validated")
            if delta not in {"", None}:
                numeric_deltas.append(int(delta))
    return {
        "rows": rows,
        "counts": {key: dict(value) for key, value in counts.items()},
        "numeric_delta_count": len(numeric_deltas),
        "numeric_delta_min": min(numeric_deltas) if numeric_deltas else None,
        "numeric_delta_max": max(numeric_deltas) if numeric_deltas else None,
        "numeric_delta_sum": sum(numeric_deltas),
    }


def completed_group_keys(csv_path: Path) -> tuple[set[tuple[str, str]], int]:
    if not csv_path.exists():
        return set(), 0
    keys: set[tuple[str, str]] = set()
    rows = 0
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            if row.get("label") and row.get("tx_hash"):
                keys.add((row["label"], row["tx_hash"].lower()))
    return keys, rows


def row_is_incomplete(row: dict[str, str]) -> bool:
    if row.get("ok") not in {"True", "true", "1"}:
        return True
    return row.get("local_transformed_relaxed_outcome") == "execution_error"


def incomplete_group_keys(csv_path: Path) -> set[tuple[str, str]]:
    if not csv_path.exists():
        return set()
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("label") or "", (row.get("tx_hash") or "").lower())
            grouped[key].append(row)
    return {
        key
        for key, group_rows in grouped.items()
        if not group_rows or any(row_is_incomplete(row) for row in group_rows)
    }


def prune_incomplete_group_rows(
    csv_path: Path,
    jsonl_path: Path,
    diagnostics_root: Path,
) -> tuple[int, int]:
    if not csv_path.exists():
        return 0, 0
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or CSV_FIELDS
        rows = list(reader)

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("label") or "", (row.get("tx_hash") or "").lower())].append(row)
    incomplete_keys = {
        key
        for key, group_rows in grouped.items()
        if not group_rows or any(row_is_incomplete(row) for row in group_rows)
    }
    if not incomplete_keys:
        return 0, 0

    removed = [
        row
        for row in rows
        if (row.get("label") or "", (row.get("tx_hash") or "").lower()) in incomplete_keys
    ]
    kept = [
        row
        for row in rows
        if (row.get("label") or "", (row.get("tx_hash") or "").lower()) not in incomplete_keys
    ]

    diagnostics_root.mkdir(parents=True, exist_ok=True)
    removed_path = diagnostics_root / "resume_pruned_incomplete_rows.csv"
    with removed_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(removed)

    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with csv_tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
    csv_tmp.replace(csv_path)

    jsonl_tmp = jsonl_path.with_suffix(".jsonl.tmp")
    with jsonl_tmp.open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    jsonl_tmp.replace(jsonl_path)
    return len(incomplete_keys), len(removed)


def refresh_compressed_trace_paths(
    csv_path: Path,
    jsonl_path: Path,
) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or CSV_FIELDS
        rows = list(reader)

    changed = 0
    for row in rows:
        for field in TRACE_PATH_FIELDS:
            value = row.get(field) or ""
            if not value or value.endswith(".gz"):
                continue
            compressed = Path(f"{value}.gz")
            if compressed.exists() and not Path(value).exists():
                row[field] = str(compressed)
                changed += 1
    if not changed:
        return 0

    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with csv_tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    csv_tmp.replace(csv_path)

    jsonl_tmp = jsonl_path.with_suffix(".jsonl.tmp")
    with jsonl_tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    jsonl_tmp.replace(jsonl_path)
    return changed


def write_run_summary(
    *,
    output_root: Path,
    args: argparse.Namespace,
    mapping_jsons: list[Path],
    variants_by_label: dict[str, list[Variant]],
    plan: list[Candidate],
    started: float,
    completed_groups: int,
    completed_rows: int,
    csv_path: Path,
    invalid_variants: list[dict[str, Any]],
) -> None:
    payload = {
        "zip_path": str(Path(args.zip_path).resolve()),
        "dataset": args.dataset,
        "output_root": str(output_root.resolve()),
        "rpc_url": args.rpc_url,
        "mapping_files": len(mapping_jsons),
        "labels": len(variants_by_label),
        "invalid_variant_entries": len(invalid_variants),
        "invalid_variants_csv": str(output_root / "invalid_variants.csv"),
        "planned_contract_tx_groups": len(plan),
        "planned_csv_rows": getattr(
            args,
            "planned_rows",
            sum(len(variants_by_label[item.label]) for item in plan),
        ),
        "completed_contract_tx_groups": completed_groups,
        "completed_csv_rows": completed_rows,
        "max_txs_per_contract": args.max_txs_per_contract,
        "max_prefix_txs": args.max_prefix_txs,
        "trace": args.trace,
        "trace_failures": args.trace_failures,
        "relaxed_gas_on_oog": args.relaxed_gas_on_oog,
        "candidate_failures_only": args.candidate_failures_only,
        "workers": args.workers,
        "worker_mode": args.worker_mode,
        "groups_per_worker": args.groups_per_worker,
        "auto_resume_rounds": args.auto_resume_rounds,
        "auto_resume_rounds_used": getattr(args, "auto_resume_rounds_used", 0),
        "group_retries": args.group_retries,
        "group_retry_backoff_seconds": args.group_retry_backoff_seconds,
        "local_rpc_timeout": args.local_rpc_timeout,
        "trace_compression": args.trace_compression,
        "trace_memory": args.trace_memory,
        "elapsed_seconds": round(time.time() - started, 3),
        "combined_csv": str(csv_path),
    }
    if csv_path.exists():
        payload["csv_summary"] = summarize_csv(csv_path)
    (output_root / "run_summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", default="phishing1_PhishingHook.zip")
    parser.add_argument("--dataset", default="phishing1_PhishingHook")
    parser.add_argument("--output-root", default="replay_results/phishing1_PhishingHook_receipt")
    parser.add_argument("--candidate-csv", action="append", default=[])
    parser.add_argument(
        "--candidate-failures-only",
        action="store_true",
        help="Run only mapping variants whose source candidate CSV row has failed A'",
    )
    parser.add_argument("--rpc-url", default="https://eth-mainnet.public.blastapi.io")
    parser.add_argument("--anvil-bin", default="/tmp/foundry/bin/anvil")
    parser.add_argument("--chain-id", type=int, default=1)
    parser.add_argument("--anvil-arg", action="append", default=[])
    parser.add_argument("--use-storage-cache", action="store_true")
    parser.add_argument("--top-up-senders", action="store_true")
    parser.add_argument("--max-txs-per-contract", type=int, default=5)
    parser.add_argument("--max-prefix-txs", type=int, default=25)
    parser.add_argument("--limit-labels", type=int)
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--workers", type=int, default=1, help="Parallel contract/transaction groups")
    parser.add_argument(
        "--worker-mode",
        choices=("auto", "process", "thread"),
        default="auto",
        help="Use recyclable processes for traces by default; thread mode is retained for lightweight runs",
    )
    parser.add_argument(
        "--groups-per-worker",
        type=int,
        default=1,
        help="Recycle a process worker after this many groups to release trace memory",
    )
    parser.add_argument(
        "--auto-resume-rounds",
        type=int,
        default=3,
        help="Automatically prune and rerun incomplete groups this many times before failing",
    )
    parser.add_argument("--group-retries", type=int, default=3)
    parser.add_argument("--group-retry-backoff-seconds", type=float, default=5.0)
    parser.add_argument(
        "--local-rpc-timeout",
        type=int,
        default=300,
        help="Seconds to wait for local Anvil RPC calls during archive fetches and tracing",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--reuse-plan", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep complete CSV groups, prune incomplete/error groups, and continue the existing plan",
    )
    parser.add_argument("--trace", action="store_true", help="Write debug_traceTransaction JSON and opcode/stack logs")
    parser.add_argument("--trace-failures", action="store_true", help="Trace failures and retry trace-confirmed OOG A' with relaxed gas")
    parser.add_argument(
        "--trace-compression",
        choices=("gzip", "none"),
        default="gzip",
        help="Stream traces as gzip by default to bound memory and disk usage",
    )
    parser.add_argument(
        "--trace-memory",
        action="store_true",
        help="Include per-step EVM memory in raw traces; disabled by default because it can multiply trace size",
    )
    parser.add_argument(
        "--relaxed-gas-on-oog",
        "--unlimited-gas-on-oog",
        action="store_true",
        help="Retry trace-confirmed OOG A' with the target block gas limit; implied by --trace-failures",
    )
    parser.add_argument("--verbose-prefix", action="store_true")
    args = parser.parse_args(argv)
    if args.trace_failures:
        args.relaxed_gas_on_oog = True
    if args.worker_mode == "auto":
        args.worker_mode = "process" if args.trace or args.trace_failures else "thread"
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.groups_per_worker < 1:
        parser.error("--groups-per-worker must be at least 1")
    if args.auto_resume_rounds < 0:
        parser.error("--auto-resume-rounds must be non-negative")
    if args.group_retries < 0:
        parser.error("--group-retries must be non-negative")
    if args.group_retry_backoff_seconds < 0:
        parser.error("--group-retry-backoff-seconds must be non-negative")
    if args.local_rpc_timeout < 1:
        parser.error("--local-rpc-timeout must be positive")
    if args.candidate_failures_only and not args.candidate_csv:
        parser.error("--candidate-failures-only requires --candidate-csv")
    if args.relaxed_gas_on_oog and not (args.trace or args.trace_failures):
        parser.error("--relaxed-gas-on-oog requires --trace or --trace-failures")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    started = time.time()

    inputs_root = output_root / "inputs"
    existing_mapping_jsons = sorted(inputs_root.rglob("bytecode_mapping.json"))
    if args.reuse_plan and existing_mapping_jsons:
        mapping_jsons = existing_mapping_jsons
        log(f"reusing extracted inputs: {len(mapping_jsons)} mappings")
    else:
        log(f"extracting inputs to {inputs_root}")
        mapping_jsons = extract_inputs(Path(args.zip_path), output_root, args.dataset)
    variants_by_label, invalid_variants = load_variants(mapping_jsons, inputs_root, args.dataset)
    write_invalid_variants(output_root, invalid_variants)
    if args.limit_labels is not None:
        keep = set(sorted(variants_by_label)[: args.limit_labels])
        variants_by_label = {label: variants_by_label[label] for label in sorted(keep)}

    representatives = representative_by_label(variants_by_label)
    csv_paths = candidate_csv_paths(output_root, args.candidate_csv)
    log(
        f"loaded mappings={len(mapping_jsons)} labels={len(variants_by_label)} "
        f"valid_variants={sum(len(items) for items in variants_by_label.values())} "
        f"invalid_variants={len(invalid_variants)} candidate_csvs={len(csv_paths)}"
    )
    for path in csv_paths:
        log(f"candidate source: {path}")

    plan = load_existing_plan(output_root) if args.reuse_plan else None
    skipped: list[dict[str, Any]] = []
    if plan is None:
        candidates_by_label = load_candidate_hashes(csv_paths, set(representatives))
        plan, skipped = build_plan(
            rpc=RpcClient(args.rpc_url),
            candidates_by_label=candidates_by_label,
            representatives=representatives,
            max_txs_per_contract=args.max_txs_per_contract,
            max_prefix_txs=args.max_prefix_txs,
        )
        write_plan(output_root, plan, skipped)
    else:
        log(f"reusing existing tx plan: {len(plan)} groups")

    if args.limit_groups is not None:
        plan = plan[: args.limit_groups]

    failed_variant_keys = load_failed_variant_keys(csv_paths) if args.candidate_failures_only else {}

    def variants_for(candidate: Candidate) -> list[Variant]:
        variants = variants_by_label[candidate.label]
        if not args.candidate_failures_only:
            return variants
        selected_mapping_ids = failed_variant_keys.get(
            (candidate.label, candidate.tx_hash.lower()),
            set(),
        )
        return [variant for variant in variants if variant.mapping_id in selected_mapping_ids]

    plan = [candidate for candidate in plan if variants_for(candidate)]
    planned_rows = sum(len(variants_for(item)) for item in plan)
    args.planned_rows = planned_rows
    log(
        f"plan ready: groups={len(plan)} planned_csv_rows={planned_rows} "
        f"max_txs_per_contract={args.max_txs_per_contract} "
        f"max_prefix_txs={args.max_prefix_txs} workers={args.workers}"
    )
    if args.plan_only:
        write_run_summary(
            output_root=output_root,
            args=args,
            mapping_jsons=mapping_jsons,
            variants_by_label=variants_by_label,
            plan=plan,
            started=started,
            completed_groups=0,
            completed_rows=0,
            csv_path=output_root / "combined_receipt_outcomes.csv",
            invalid_variants=invalid_variants,
        )
        return 0

    combined_csv = output_root / "combined_receipt_outcomes.csv"
    combined_jsonl = output_root / "combined_receipt_outcomes.jsonl"
    existing_group_keys: set[tuple[str, str]] = set()
    existing_rows = 0
    if args.resume:
        pruned_groups, pruned_rows = prune_incomplete_group_rows(
            combined_csv,
            combined_jsonl,
            output_root / "diagnostics",
        )
        if pruned_groups:
            log(
                f"resume pruned incomplete groups={pruned_groups} rows={pruned_rows}"
            )
        refreshed_paths = refresh_compressed_trace_paths(combined_csv, combined_jsonl)
        if refreshed_paths:
            log(f"resume refreshed compressed trace paths={refreshed_paths}")
        existing_group_keys, existing_rows = completed_group_keys(combined_csv)
        if combined_jsonl.exists() and not combined_csv.exists():
            raise SystemExit(f"cannot resume from JSONL without CSV: {combined_jsonl}")
        log(f"resume enabled: completed_groups={len(existing_group_keys)} completed_rows={existing_rows}")
    elif combined_csv.exists() or combined_jsonl.exists():
        raise SystemExit(
            f"refusing to append to existing output; move it first or choose a new --output-root: {combined_csv}"
        )

    full_plan = list(plan)
    remaining_plan = [
        candidate for candidate in full_plan if (candidate.label, candidate.tx_hash.lower()) not in existing_group_keys
    ]
    completed_groups = len(existing_group_keys)
    completed_rows = existing_rows
    write_header = not combined_csv.exists()
    total_groups = len(full_plan)

    def execute_group(candidate: Candidate) -> tuple[Candidate, list[dict[str, Any]]]:
        return execute_candidate_group_with_retries(
            args=args,
            candidate=candidate,
            variants=variants_for(candidate),
        )

    def record_group(candidate: Candidate, rows: list[dict[str, Any]]) -> None:
        nonlocal write_header, completed_groups, completed_rows
        append_rows(combined_csv, combined_jsonl, rows, write_header=write_header)
        write_header = False
        completed_groups += 1
        completed_rows += len(rows)
        elapsed = time.time() - started
        done_this_process = completed_groups - len(existing_group_keys)
        avg = elapsed / done_this_process if done_this_process else None
        eta = avg * (len(remaining_plan) - done_this_process) if avg is not None else None
        outcomes = Counter(
            str(row.get("counterfactual_outcome", row.get("error", "")))
            for row in rows
        )
        log(
            f"[{completed_groups}/{total_groups}] {candidate.label} {candidate.tx_hash} "
            f"prefix={candidate.target_index_in_block} wrote_rows={len(rows)} "
            f"outcomes={dict(outcomes)} elapsed={duration(elapsed)} "
            f"eta={duration(eta) if eta is not None else 'unknown'}"
        )
        if completed_groups % 10 == 0 or completed_groups == total_groups:
            write_run_summary(
                output_root=output_root,
                args=args,
                mapping_jsons=mapping_jsons,
                variants_by_label=variants_by_label,
                plan=full_plan,
                started=started,
                completed_groups=completed_groups,
                completed_rows=completed_rows,
                csv_path=combined_csv,
                invalid_variants=invalid_variants,
            )

    def run_plan_pass(pass_plan: list[Candidate]) -> None:
        if args.worker_mode == "process" and pass_plan:
            if "fork" not in multiprocessing.get_all_start_methods():
                raise SystemExit(
                    "--worker-mode process requires a platform with multiprocessing fork support"
                )
            global _PROCESS_WORKER_ARGS, _PROCESS_WORKER_VARIANTS
            _PROCESS_WORKER_ARGS = args
            _PROCESS_WORKER_VARIANTS = {
                (candidate.label, candidate.tx_hash.lower()): variants_for(candidate)
                for candidate in pass_plan
            }
            context = multiprocessing.get_context("fork")
            try:
                with context.Pool(
                    processes=args.workers,
                    maxtasksperchild=args.groups_per_worker,
                ) as pool:
                    for candidate, rows in pool.imap_unordered(
                        process_worker_entry,
                        pass_plan,
                        chunksize=1,
                    ):
                        record_group(candidate, rows)
            finally:
                _PROCESS_WORKER_ARGS = None
                _PROCESS_WORKER_VARIANTS = {}
            return

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(execute_group, candidate): candidate
                for candidate in pass_plan
            }
            for future in as_completed(futures):
                candidate = futures.pop(future)
                try:
                    _candidate, rows = future.result()
                except Exception as exc:  # noqa: BLE001 - preserve all other groups.
                    rows = [
                        base_error_row(
                            variant=variant,
                            candidate=candidate,
                            error=f"group_worker_error: {exc}",
                            elapsed_group_seconds=time.time() - started,
                        )
                        for variant in variants_for(candidate)
                    ]
                record_group(candidate, rows)

    args.auto_resume_rounds_used = 0
    pending_plan = list(remaining_plan)
    while pending_plan:
        run_plan_pass(pending_plan)
        incomplete_keys = incomplete_group_keys(combined_csv)
        if not incomplete_keys:
            break
        if args.auto_resume_rounds_used >= args.auto_resume_rounds:
            log(
                f"automatic resume exhausted after {args.auto_resume_rounds_used} rounds; "
                f"incomplete_groups={len(incomplete_keys)}"
            )
            break

        pruned_groups, pruned_rows = prune_incomplete_group_rows(
            combined_csv,
            combined_jsonl,
            output_root / "diagnostics",
        )
        completed_groups -= pruned_groups
        completed_rows -= pruned_rows
        args.auto_resume_rounds_used += 1
        pending_plan = [
            candidate
            for candidate in full_plan
            if (candidate.label, candidate.tx_hash.lower()) in incomplete_keys
        ]
        log(
            f"automatic resume round={args.auto_resume_rounds_used}/{args.auto_resume_rounds} "
            f"pruned_groups={pruned_groups} pruned_rows={pruned_rows} "
            f"rerun_groups={len(pending_plan)}"
        )
        if not pending_plan:
            break

    write_run_summary(
        output_root=output_root,
        args=args,
        mapping_jsons=mapping_jsons,
        variants_by_label=variants_by_label,
        plan=full_plan,
        started=started,
        completed_groups=completed_groups,
        completed_rows=completed_rows,
        csv_path=combined_csv,
        invalid_variants=invalid_variants,
    )
    log(f"wrote {combined_csv}")
    log(f"wrote {combined_jsonl}")
    log(f"wrote {output_root / 'run_summary.json'}")
    remaining_incomplete = incomplete_group_keys(combined_csv)
    if remaining_incomplete:
        log(f"incomplete groups remain: {len(remaining_incomplete)}")
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
