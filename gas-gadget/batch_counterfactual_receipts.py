#!/usr/bin/env python3
"""
Batch runner for counterfactual receipt replay.

Selects contract/transaction pairs from an outcome_breakdown.csv, prefers
transactions with short in-block prefixes, and runs counterfactual_receipt.py's
validated fork replay for each selected transaction.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from counterfactual_receipt import PrototypeError, RpcClient, parse_quantity, run


SUCCESSFUL_ORIGINAL_CATEGORIES = {
    "both_succeed",
    "both_succeed_equal_gas",
    "both_succeed_different_gas",
    "original_succeeds_transformed_reverts",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def tx_index(rpc: RpcClient, tx_hash: str) -> int:
    tx = rpc.call("eth_getTransactionByHash", [tx_hash])
    if not tx:
        raise PrototypeError(f"transaction not found: {tx_hash}")
    return parse_quantity(tx["transactionIndex"])


def select_candidates(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rpc = RpcClient(args.rpc_url)
    rows = load_rows(Path(args.breakdown_csv))
    selected_by_label: dict[str, list[dict[str, Any]]] = {}
    skipped: list[dict[str, Any]] = []

    for row in rows:
        if len(selected_by_label) >= args.limit_labels:
            break
        label = row["label"]
        if row["category"] not in SUCCESSFUL_ORIGINAL_CATEGORIES:
            continue
        if row.get("original_call_success") not in {"True", "true", "1"}:
            continue
        if len(selected_by_label.get(label, [])) >= args.max_tx_per_label:
            continue

        try:
            index = tx_index(rpc, row["tx_hash"])
        except Exception as exc:  # noqa: BLE001 - recorded in skipped list.
            skipped.append({"label": label, "tx_hash": row["tx_hash"], "reason": f"tx_index_error: {exc}"})
            continue

        if index > args.candidate_max_prefix_txs:
            skipped.append(
                {
                    "label": label,
                    "tx_hash": row["tx_hash"],
                    "reason": "prefix_too_long",
                    "target_index_in_block": index,
                }
            )
            continue

        selected = {
            "label": label,
            "address": row["address"],
            "tx_hash": row["tx_hash"],
            "category": row["category"],
            "historical_receipt_gas_used_csv": row.get("receipt_gas_used"),
            "target_index_in_block": index,
        }
        selected_by_label.setdefault(label, []).append(selected)

    flattened: list[dict[str, Any]] = []
    for label_rows in selected_by_label.values():
        flattened.extend(label_rows)
    return flattened, skipped


def output_path(output_dir: Path, label: str, tx_hash: str) -> Path:
    return output_dir / label / f"{label}_{tx_hash.lower()}_counterfactual_receipt.json"


def run_one(args: argparse.Namespace, item: dict[str, Any]) -> dict[str, Any]:
    label = item["label"]
    tx_hash = item["tx_hash"].lower()
    item_output_dir = Path(args.output_dir) / label
    item_output_dir.mkdir(parents=True, exist_ok=True)

    ns = argparse.Namespace(
        mapping_json=args.mapping_json,
        mapping_key=label,
        tx_hash=tx_hash,
        rpc_url=args.rpc_url,
        output_dir=str(item_output_dir),
        anvil_bin=args.anvil_bin,
        anvil_port=0,
        anvil_arg=args.anvil_arg,
        chain_id=args.chain_id,
        use_storage_cache=args.use_storage_cache,
        max_prefix_txs=args.candidate_max_prefix_txs,
        top_up_senders=args.top_up_senders,
        verbose=args.verbose_replays,
    )

    started = time.time()
    try:
        result = run(ns)
        result = {"ok": True, **result}
        out = output_path(Path(args.output_dir), label, tx_hash)
        out.write_text(json.dumps(result, indent=2) + "\n")
        elapsed = time.time() - started
        return summarize_result(item, result, out, elapsed, None)
    except Exception as exc:  # noqa: BLE001 - batch should continue.
        error = {"ok": False, "label": label, "tx_hash": tx_hash, "error": str(exc)}
        out = item_output_dir / f"{label}_{tx_hash}_counterfactual_receipt_error.json"
        out.write_text(json.dumps(error, indent=2) + "\n")
        elapsed = time.time() - started
        return summarize_result(item, error, out, elapsed, str(exc))


def summarize_result(
    item: dict[str, Any],
    result: dict[str, Any],
    path: Path,
    elapsed: float,
    error: str | None,
) -> dict[str, Any]:
    if error:
        return {
            "label": item["label"],
            "address": item["address"],
            "tx_hash": item["tx_hash"],
            "selected_category": item["category"],
            "target_index_in_block": item["target_index_in_block"],
            "ok": False,
            "error": error,
            "elapsed_seconds": round(elapsed, 3),
            "output_json": str(path),
        }

    hist = result["historical_receipt"]
    orig = result["local_original_receipt"]
    transformed = result["local_transformed_receipt"]
    return {
        "label": result["label"],
        "address": result["address"],
        "tx_hash": result["tx_hash"],
        "selected_category": item["category"],
        "target_index_in_block": result["target_index_in_block"],
        "prefix_txs_replayed": result["prefix_txs_replayed"],
        "ok": True,
        "validated_original_receipt_match": result["validated_original_receipt_match"],
        "counterfactual_outcome": result["counterfactual_outcome"],
        "historical_gas_used": hist["gasUsed"],
        "historical_status": hist["status"],
        "local_original_gas_used": orig["gasUsed"],
        "local_original_status": orig["status"],
        "local_transformed_gas_used": transformed["gasUsed"],
        "local_transformed_status": transformed["status"],
        "gas_delta_if_validated": result["gas_delta_if_validated"],
        "unvalidated_gas_delta": result["unvalidated_gas_delta"],
        "elapsed_seconds": round(elapsed, 3),
        "output_json": str(path),
    }


def write_summary(output_dir: Path, rows: list[dict[str, Any]], skipped: list[dict[str, Any]], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = {
        "mapping_json": args.mapping_json,
        "breakdown_csv": args.breakdown_csv,
        "rpc_url": args.rpc_url,
        "limit_labels": args.limit_labels,
        "max_tx_per_label": args.max_tx_per_label,
        "candidate_max_prefix_txs": args.candidate_max_prefix_txs,
        "selected_count": len(rows),
        "selected_labels": sorted({row["label"] for row in rows}),
        "rows": rows,
        "skipped_candidate_count": len(skipped),
        "skipped_candidates": skipped[: args.max_skipped_in_summary],
    }
    (output_dir / "batch_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")

    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with (output_dir / "batch_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-json", default="bytecode_mapping_05061635.json")
    parser.add_argument(
        "--breakdown-csv",
        default="replay_results/outcome_breakdown.csv",
    )
    parser.add_argument("--rpc-url", default="https://eth-mainnet.public.blastapi.io")
    parser.add_argument("--output-dir", default="replay_results/counterfactual_receipts_batch_20x5")
    parser.add_argument("--anvil-bin", default="/tmp/foundry/bin/anvil")
    parser.add_argument("--limit-labels", type=int, default=20)
    parser.add_argument("--max-tx-per-label", type=int, default=5)
    parser.add_argument("--candidate-max-prefix-txs", type=int, default=25)
    parser.add_argument("--chain-id", type=int, default=1)
    parser.add_argument("--anvil-arg", action="append", default=[])
    parser.add_argument("--use-storage-cache", action="store_true")
    parser.add_argument("--top-up-senders", action="store_true")
    parser.add_argument("--verbose-replays", action="store_true")
    parser.add_argument("--max-skipped-in-summary", type=int, default=500)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected, skipped = select_candidates(args)
    if not selected:
        raise SystemExit("no candidates selected")

    rows: list[dict[str, Any]] = []
    total = len(selected)
    labels = sorted({item["label"] for item in selected})
    print(f"Selected {total} txs across {len(labels)} labels", flush=True)
    for idx, item in enumerate(selected, 1):
        print(
            f"[{idx}/{total}] {item['label']} {item['tx_hash']} "
            f"prefix={item['target_index_in_block']}",
            flush=True,
        )
        row = run_one(args, item)
        rows.append(row)
        status = row.get("counterfactual_outcome") if row.get("ok") else row.get("error")
        print(f"  -> {status}", flush=True)
        write_summary(output_dir, rows, skipped, args)

    write_summary(output_dir, rows, skipped, args)
    print(f"Wrote {output_dir / 'batch_summary.csv'}", flush=True)
    print(f"Wrote {output_dir / 'batch_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
