#!/usr/bin/env python3
"""
GitHub-facing entrypoint for receipt-based counterfactual gas CSV generation.

Usage:
    python3 run.py bytecode_mapping.json

The only required CLI argument is the mapping JSON. RPC and explorer credentials
can be supplied through environment variables.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from counterfactual_receipt import PrototypeError, RpcClient, normalize_hex, parse_quantity
from phishing_receipt_batch import (
    Candidate,
    Variant,
    append_rows,
    completed_group_keys,
    duration,
    execute_candidate_group_with_retries,
    incomplete_group_keys,
    prune_incomplete_group_rows,
    refresh_compressed_trace_paths,
    representative_by_label,
    write_invalid_variants,
)


DEFAULT_CONFIG = Path(__file__).resolve().parent / "data" / "defaults.json"


def load_bundled_defaults() -> dict[str, str]:
    if not DEFAULT_CONFIG.exists():
        return {}
    try:
        data = json.loads(DEFAULT_CONFIG.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


_BUNDLED_DEFAULTS = load_bundled_defaults()
DEFAULT_RPC_URL = _BUNDLED_DEFAULTS.get(
    "rpc_url",
    "https://eth-mainnet.public.blastapi.io",
)
DEFAULT_ETHERSCAN_API_KEY = _BUNDLED_DEFAULTS.get("etherscan_api_key", "")
DEFAULT_ETHERSCAN_API_URL = "https://api.etherscan.io/v2/api"
SUCCESSFUL_ORIGINAL_CATEGORIES = {
    "both_succeed",
    "both_succeed_equal_gas",
    "both_succeed_different_gas",
    "original_succeeds_transformed_reverts",
}


def log(message: str) -> None:
    print(message, flush=True)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def output_root_for(mapping_json: Path) -> Path:
    return Path("replay_results") / f"{mapping_json.stem}_receipt_{utc_timestamp()}"


def default_anvil_bin() -> str:
    if os.environ.get("ANVIL_BIN"):
        return os.environ["ANVIL_BIN"]
    for candidate in (
        Path.home() / ".foundry" / "bin" / "anvil",
        Path("/tmp/foundry/bin/anvil"),
    ):
        if candidate.exists():
            return str(candidate)
    return "anvil"


def load_address_index(address_map_json: Path) -> tuple[dict[tuple[str, str], set[str]], dict[str, set[str]]]:
    if not address_map_json.exists():
        raise PrototypeError(f"address recovery mapping not found: {address_map_json}")
    data = json.loads(address_map_json.read_text())
    if not isinstance(data, dict):
        raise PrototypeError("address recovery mapping must be an object keyed by contract label")

    by_pair: dict[tuple[str, str], set[str]] = {}
    by_original: dict[str, set[str]] = {}
    for entry in data.values():
        if not isinstance(entry, dict) or not entry.get("address") or not entry.get("original_bytecode"):
            continue
        try:
            address = str(entry["address"]).lower()
            original = normalize_hex(str(entry["original_bytecode"]))
            transformed = (
                normalize_hex(str(entry["final_bytecode"]))
                if entry.get("final_bytecode")
                else None
            )
        except Exception:
            continue
        by_original.setdefault(original, set()).add(address)
        if transformed is not None:
            by_pair.setdefault((original, transformed), set()).add(address)
    return by_pair, by_original


def recover_address(
    *,
    original: str,
    transformed: str,
    by_pair: dict[tuple[str, str], set[str]],
    by_original: dict[str, set[str]],
) -> str | None:
    pair_matches = by_pair.get((original, transformed), set())
    if len(pair_matches) == 1:
        return next(iter(pair_matches))
    original_matches = by_original.get(original, set())
    if len(original_matches) == 1:
        return next(iter(original_matches))
    return None


def load_mapping(
    mapping_json: Path,
    address_map_json: Path | None = None,
) -> tuple[dict[str, list[Variant]], list[dict[str, Any]]]:
    data = json.loads(mapping_json.read_text())
    if not isinstance(data, dict):
        raise PrototypeError("mapping JSON must be an object keyed by contract label")

    variants: dict[str, list[Variant]] = {}
    invalid: list[dict[str, Any]] = []
    dataset = mapping_json.stem
    mapping_id = mapping_json.stem
    needs_address_recovery = any(
        isinstance(entry, dict)
        and not entry.get("address")
        and entry.get("original_bytecode")
        and entry.get("final_bytecode")
        for entry in data.values()
    )
    by_pair: dict[tuple[str, str], set[str]] = {}
    by_original: dict[str, set[str]] = {}
    if needs_address_recovery:
        if address_map_json is None:
            raise PrototypeError("entries without an address need --address-map "
                                 "(datasets/<dataset>/replay_mapping/address_map.json)")
        by_pair, by_original = load_address_index(address_map_json)

    for label, entry in sorted(data.items()):
        if not isinstance(entry, dict):
            invalid.append(invalid_row(mapping_json, label, None, None, "entry is not an object"))
            continue

        missing = [field for field in ("original_bytecode", "final_bytecode") if not entry.get(field)]
        if missing:
            invalid.append(
                invalid_row(
                    mapping_json,
                    label,
                    entry.get("address"),
                    entry.get("evasive"),
                    "missing " + ",".join(missing),
                )
            )
            continue

        try:
            original = normalize_hex(str(entry["original_bytecode"]))
            transformed = normalize_hex(str(entry["final_bytecode"]))
            address = (
                str(entry["address"]).lower()
                if entry.get("address")
                else recover_address(
                    original=original,
                    transformed=transformed,
                    by_pair=by_pair,
                    by_original=by_original,
                )
            )
            if address is None:
                raise PrototypeError(
                    "missing address and bytecode did not uniquely match the bundled address mapping"
                )
        except Exception as exc:  # noqa: BLE001 - keep loading other contracts.
            invalid.append(invalid_row(mapping_json, label, entry.get("address"), entry.get("evasive"), str(exc)))
            continue

        variants[label] = [
            Variant(
                dataset=dataset,
                classifier="single_mapping",
                run=mapping_json.stem,
                mapping_id=mapping_id,
                mapping_json=mapping_json.resolve(),
                label=label,
                address=address,
                original_bytecode=original,
                transformed_bytecode=transformed,
            )
        ]

    return variants, invalid


def invalid_row(
    mapping_json: Path,
    label: str,
    address: Any,
    evasive: Any,
    reason: str,
) -> dict[str, Any]:
    return {
        "dataset": mapping_json.stem,
        "classifier": "single_mapping",
        "run": mapping_json.stem,
        "mapping_id": mapping_json.stem,
        "mapping_json": str(mapping_json.resolve()),
        "label": label,
        "address": address,
        "evasive": evasive,
        "reason": reason,
    }


def row_original_succeeded(row: dict[str, str]) -> bool:
    if not row.get("category") and not row.get("original_call_success"):
        return True
    category = row.get("category", "")
    if category.startswith("skipped::") or row.get("skip_reason"):
        return False
    if category and category not in SUCCESSFUL_ORIGINAL_CATEGORIES:
        return False
    value = row.get("original_call_success")
    return value in {"True", "true", "1", True, ""}


def load_candidate_hashes_from_csv(
    paths: list[Path],
    representatives: dict[str, Variant],
) -> dict[str, OrderedDict[str, set[str]]]:
    by_address = {variant.address.lower(): label for label, variant in representatives.items()}
    candidates: dict[str, OrderedDict[str, set[str]]] = {
        label: OrderedDict() for label in sorted(representatives)
    }

    for path in paths:
        if not path.exists():
            raise PrototypeError(f"candidate CSV not found: {path}")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                tx_hash = (row.get("tx_hash") or row.get("hash") or "").lower()
                if not tx_hash.startswith("0x"):
                    continue

                label = row.get("label") or row.get("mapping_key") or ""
                if label not in candidates:
                    label = by_address.get((row.get("address") or row.get("to") or "").lower(), "")
                if label not in candidates:
                    continue
                if not row_original_succeeded(row):
                    continue

                candidates[label].setdefault(tx_hash, set()).add(str(path.resolve()))

    return candidates


class EtherscanClient:
    def __init__(self, api_url: str, api_key: str, timeout: int = 60) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "gas-counterfactual-csv/0.1"})

    def txlist(
        self,
        address: str,
        *,
        chain_id: int,
        start_block: int,
        end_block: int,
        offset: int,
    ) -> list[dict[str, Any]]:
        params = {
            "module": "account",
            "action": "txlist",
            "chainid": str(chain_id),
            "address": address,
            "startblock": str(start_block),
            "endblock": str(end_block),
            "page": "1",
            "offset": str(offset),
            "sort": "asc",
            "apikey": self.api_key,
        }
        response = self.session.get(self.api_url, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        status = str(payload.get("status", ""))
        message = str(payload.get("message", ""))
        result = payload.get("result")
        if status == "1" and isinstance(result, list):
            return result
        if status == "0" and "No transactions found" in message:
            return []
        raise PrototypeError(f"Etherscan txlist failed for {address}: {message} {result}")


def load_candidate_hashes_from_etherscan(
    *,
    representatives: dict[str, Variant],
    args: argparse.Namespace,
) -> tuple[dict[str, OrderedDict[str, set[str]]], list[dict[str, Any]]]:
    if not args.etherscan_api_key:
        raise PrototypeError(
            "no candidate CSV was provided and ETHERSCAN_API_KEY is unset; "
            "set ETHERSCAN_API_KEY or pass --candidate-csv"
        )

    client = EtherscanClient(args.etherscan_api_url, args.etherscan_api_key)
    candidates: dict[str, OrderedDict[str, set[str]]] = {
        label: OrderedDict() for label in sorted(representatives)
    }
    skipped: list[dict[str, Any]] = []
    total = len(representatives)

    for index, (label, variant) in enumerate(sorted(representatives.items()), start=1):
        log(f"discovering txs {index}/{total} {label} {variant.address}")
        try:
            rows = client.txlist(
                variant.address,
                chain_id=args.chain_id,
                start_block=args.start_block,
                end_block=args.end_block,
                offset=args.etherscan_offset,
            )
        except Exception as exc:  # noqa: BLE001 - record and continue.
            skipped.append({"label": label, "tx_hash": "", "reason": f"etherscan_error: {exc}"})
            continue

        checked = 0
        for row in rows:
            tx_hash = str(row.get("hash", "")).lower()
            if not tx_hash.startswith("0x"):
                continue
            if str(row.get("to", "")).lower() != variant.address.lower():
                continue
            if str(row.get("isError", "0")) not in {"0", ""}:
                continue
            candidates[label].setdefault(tx_hash, set()).add(f"etherscan:txlist:{variant.address}")
            checked += 1
            if checked >= args.max_candidate_txs_per_contract:
                break

        if args.etherscan_sleep_seconds > 0:
            time.sleep(args.etherscan_sleep_seconds)

    return candidates, skipped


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
        tx_hashes = candidates_by_label.get(label, OrderedDict())
        log(f"planning {label_index}/{total_labels} {label}: candidate_txs={len(tx_hashes)}")

        for tx_hash, source_files in tx_hashes.items():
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
            except Exception as exc:  # noqa: BLE001 - record and continue.
                skipped.append({"label": label, "tx_hash": tx_hash, "reason": f"plan_error: {exc}"})

        accepted.sort(key=lambda item: (item.target_index_in_block, item.tx_hash))
        selected = accepted[:max_txs_per_contract]
        plan.extend(selected)
        log(f"planning {label}: selected={len(selected)}")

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
            writer.writerow({key: row.get(key, "") for key in keys})


def load_plan(output_root: Path) -> list[Candidate] | None:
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


def summarize_csv(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {}
    counters: dict[str, Counter[str]] = {
        "ok": Counter(),
        "validated_original_receipt_match": Counter(),
        "parent_code_matches_mapping_original": Counter(),
        "counterfactual_outcome": Counter(),
        "local_transformed_oog_detected": Counter(),
        "local_transformed_relaxed_outcome": Counter(),
    }
    rows = 0
    deltas: list[int] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            for key, counter in counters.items():
                counter[str(row.get(key, ""))] += 1
            delta = row.get("gas_delta_if_validated")
            if delta not in {"", None}:
                deltas.append(int(delta))
    return {
        "rows": rows,
        "counts": {key: dict(counter) for key, counter in counters.items()},
        "validated_delta_count": len(deltas),
        "validated_delta_min": min(deltas) if deltas else None,
        "validated_delta_max": max(deltas) if deltas else None,
        "validated_delta_sum": sum(deltas),
    }


def write_run_summary(
    *,
    output_root: Path,
    args: argparse.Namespace,
    mapping_json: Path,
    variants_by_label: dict[str, list[Variant]],
    invalid_variants: list[dict[str, Any]],
    plan: list[Candidate],
    started: float,
    completed_groups: int,
    completed_rows: int,
) -> None:
    combined_csv = output_root / "combined_receipt_outcomes.csv"
    payload = {
        "mapping_json": str(mapping_json.resolve()),
        "address_map_json": str(Path(args.address_map).resolve()) if args.address_map else None,
        "output_root": str(output_root.resolve()),
        "rpc_url": args.rpc_url,
        "candidate_source": "candidate_csv" if args.candidate_csv else "etherscan",
        "labels": len(variants_by_label),
        "valid_variants": sum(len(items) for items in variants_by_label.values()),
        "invalid_variants": len(invalid_variants),
        "invalid_variants_csv": str((output_root / "invalid_variants.csv").resolve()),
        "planned_contract_tx_groups": len(plan),
        "planned_csv_rows": sum(len(variants_by_label[item.label]) for item in plan),
        "completed_contract_tx_groups": completed_groups,
        "completed_csv_rows": completed_rows,
        "max_txs_per_contract": args.max_txs_per_contract,
        "max_prefix_txs": args.max_prefix_txs,
        "trace": args.trace,
        "trace_failures": args.trace_failures,
        "relaxed_gas_on_oog": args.relaxed_gas_on_oog,
        "trace_compression": args.trace_compression,
        "trace_memory": args.trace_memory,
        "auto_resume_rounds": args.auto_resume_rounds,
        "auto_resume_rounds_used": getattr(args, "auto_resume_rounds_used", 0),
        "elapsed_seconds": round(time.time() - started, 3),
        "combined_csv": str(combined_csv.resolve()),
        "csv_summary": summarize_csv(combined_csv),
    }
    (output_root / "run_summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate receipt-based counterfactual gas CSVs for A/A' bytecode mappings.")
    parser.add_argument(
        "mapping_json",
        help="bytecode mapping with original_bytecode/final_bytecode; address is optional",
    )
    parser.add_argument(
        "--address-map",
        default=os.environ.get("GADGET_ADDRESS_MAP"),
        help="Bytecode-to-address mapping used when input entries omit address "
             "(datasets/<dataset>/replay_mapping/address_map.json)",
    )
    parser.add_argument("--output-root", help="Output directory; default is replay_results/<mapping>_receipt_<timestamp>")
    parser.add_argument("--rpc-url", default=os.environ.get("ETH_RPC_URL") or os.environ.get("RPC_URL") or DEFAULT_RPC_URL)
    parser.add_argument("--anvil-bin", default=default_anvil_bin())
    parser.add_argument("--chain-id", type=int, default=1)
    parser.add_argument("--anvil-arg", action="append", default=[])
    parser.add_argument("--use-storage-cache", action="store_true")
    parser.add_argument("--top-up-senders", action="store_true")
    parser.add_argument("--candidate-csv", action="append", default=[], help="Optional CSV with label/address and tx_hash columns")
    parser.add_argument(
        "--etherscan-api-key",
        default=os.environ.get("ETHERSCAN_API_KEY", DEFAULT_ETHERSCAN_API_KEY),
    )
    parser.add_argument("--etherscan-api-url", default=os.environ.get("ETHERSCAN_API_URL", DEFAULT_ETHERSCAN_API_URL))
    parser.add_argument("--etherscan-offset", type=int, default=10000)
    parser.add_argument("--etherscan-sleep-seconds", type=float, default=0.21)
    parser.add_argument("--start-block", type=int, default=0)
    parser.add_argument("--end-block", type=int, default=99999999)
    parser.add_argument("--max-candidate-txs-per-contract", type=int, default=50)
    parser.add_argument("--max-txs-per-contract", type=int, default=5)
    parser.add_argument("--max-prefix-txs", type=int, default=25)
    parser.add_argument("--local-rpc-timeout", type=int, default=300)
    parser.add_argument("--group-retries", type=int, default=3)
    parser.add_argument("--group-retry-backoff-seconds", type=float, default=5.0)
    parser.add_argument(
        "--auto-resume-rounds",
        type=int,
        default=3,
        help="Automatically prune and rerun incomplete groups this many times",
    )
    parser.add_argument("--limit-contracts", type=int)
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--reuse-plan", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Write debug_traceTransaction JSON and opcode/stack logs")
    parser.add_argument("--trace-failures", action="store_true", help="Trace failures and retry trace-confirmed OOG A' with relaxed gas")
    parser.add_argument("--trace-compression", choices=("gzip", "none"), default="gzip")
    parser.add_argument("--trace-memory", action="store_true")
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
    if args.local_rpc_timeout < 1:
        parser.error("--local-rpc-timeout must be positive")
    if args.group_retries < 0:
        parser.error("--group-retries must be non-negative")
    if args.group_retry_backoff_seconds < 0:
        parser.error("--group-retry-backoff-seconds must be non-negative")
    if args.auto_resume_rounds < 0:
        parser.error("--auto-resume-rounds must be non-negative")
    if args.relaxed_gas_on_oog and not (args.trace or args.trace_failures):
        parser.error("--relaxed-gas-on-oog requires --trace or --trace-failures")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    mapping_json = Path(args.mapping_json)
    if not mapping_json.exists():
        raise SystemExit(f"mapping JSON not found: {mapping_json}")

    output_root = Path(args.output_root) if args.output_root else output_root_for(mapping_json)
    output_root.mkdir(parents=True, exist_ok=True)
    args.output_root = str(output_root)
    started = time.time()

    variants_by_label, invalid_variants = load_mapping(mapping_json, Path(args.address_map) if args.address_map else None)
    if args.limit_contracts is not None:
        keep = set(sorted(variants_by_label)[: args.limit_contracts])
        variants_by_label = {label: variants_by_label[label] for label in sorted(keep)}
    write_invalid_variants(output_root, invalid_variants)
    representatives = representative_by_label(variants_by_label)

    log(
        f"loaded labels={len(variants_by_label)} "
        f"valid_variants={sum(len(items) for items in variants_by_label.values())} "
        f"invalid_variants={len(invalid_variants)}"
    )

    plan = load_plan(output_root) if args.reuse_plan else None
    skipped: list[dict[str, Any]] = []
    if plan is None:
        if args.candidate_csv:
            candidates_by_label = load_candidate_hashes_from_csv([Path(path) for path in args.candidate_csv], representatives)
        else:
            candidates_by_label, skipped = load_candidate_hashes_from_etherscan(
                representatives=representatives,
                args=args,
            )
        built_plan, plan_skipped = build_plan(
            rpc=RpcClient(args.rpc_url),
            candidates_by_label=candidates_by_label,
            representatives=representatives,
            max_txs_per_contract=args.max_txs_per_contract,
            max_prefix_txs=args.max_prefix_txs,
        )
        plan = built_plan
        skipped.extend(plan_skipped)
        write_plan(output_root, plan, skipped)
    else:
        log(f"reusing existing tx plan: {len(plan)} groups")

    if args.limit_groups is not None:
        plan = plan[: args.limit_groups]

    planned_rows = sum(len(variants_by_label[item.label]) for item in plan)
    log(
        f"plan ready: groups={len(plan)} planned_csv_rows={planned_rows} "
        f"max_txs_per_contract={args.max_txs_per_contract} max_prefix_txs={args.max_prefix_txs}"
    )

    write_run_summary(
        output_root=output_root,
        args=args,
        mapping_json=mapping_json,
        variants_by_label=variants_by_label,
        invalid_variants=invalid_variants,
        plan=plan,
        started=started,
        completed_groups=0,
        completed_rows=0,
    )
    if args.plan_only:
        log(f"wrote {output_root / 'tx_plan.csv'}")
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
            log(f"resume pruned incomplete groups={pruned_groups} rows={pruned_rows}")
        refreshed_paths = refresh_compressed_trace_paths(combined_csv, combined_jsonl)
        if refreshed_paths:
            log(f"resume refreshed compressed trace paths={refreshed_paths}")
        existing_group_keys, existing_rows = completed_group_keys(combined_csv)
        if combined_jsonl.exists() and not combined_csv.exists():
            raise SystemExit(f"cannot resume from JSONL without CSV: {combined_jsonl}")
        log(f"resume enabled: completed_groups={len(existing_group_keys)} completed_rows={existing_rows}")
    elif combined_csv.exists() or combined_jsonl.exists():
        raise SystemExit(f"refusing to append to existing output; choose --resume or a new --output-root: {combined_csv}")

    full_plan = list(plan)
    remaining = [item for item in full_plan if (item.label, item.tx_hash.lower()) not in existing_group_keys]
    completed_groups = len(existing_group_keys)
    completed_rows = existing_rows
    write_header = not combined_csv.exists()
    total_groups = len(full_plan)

    def record_group(candidate: Candidate, rows: list[dict[str, Any]]) -> None:
        nonlocal write_header, completed_groups, completed_rows
        append_rows(combined_csv, combined_jsonl, rows, write_header=write_header)
        write_header = False
        completed_groups += 1
        completed_rows += len(rows)
        elapsed = time.time() - started
        done_this_process = completed_groups - len(existing_group_keys)
        avg = elapsed / done_this_process if done_this_process else None
        eta = avg * max(0, total_groups - completed_groups) if avg is not None else None
        outcomes = Counter(str(row.get("counterfactual_outcome") or row.get("error", "")) for row in rows)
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
                mapping_json=mapping_json,
                variants_by_label=variants_by_label,
                invalid_variants=invalid_variants,
                plan=full_plan,
                started=started,
                completed_groups=completed_groups,
                completed_rows=completed_rows,
            )

    def run_plan_pass(pass_plan: list[Candidate]) -> None:
        for candidate in pass_plan:
            _candidate, rows = execute_candidate_group_with_retries(
                args=args,
                candidate=candidate,
                variants=variants_by_label[candidate.label],
            )
            record_group(candidate, rows)

    args.auto_resume_rounds_used = 0
    pending = list(remaining)
    while pending:
        run_plan_pass(pending)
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
        pending = [
            candidate
            for candidate in full_plan
            if (candidate.label, candidate.tx_hash.lower()) in incomplete_keys
        ]
        log(
            f"automatic resume round={args.auto_resume_rounds_used}/{args.auto_resume_rounds} "
            f"pruned_groups={pruned_groups} pruned_rows={pruned_rows} "
            f"rerun_groups={len(pending)}"
        )

    write_run_summary(
        output_root=output_root,
        args=args,
        mapping_json=mapping_json,
        variants_by_label=variants_by_label,
        invalid_variants=invalid_variants,
        plan=full_plan,
        started=started,
        completed_groups=completed_groups,
        completed_rows=completed_rows,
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
