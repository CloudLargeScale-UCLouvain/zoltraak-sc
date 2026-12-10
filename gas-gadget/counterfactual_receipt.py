#!/usr/bin/env python3
"""
Prototype counterfactual receipt replay using an Anvil archive fork.

This is intentionally separate from scripts/replay_historic_compare.py.  It
produces local fork receipts and validates the original-code replay against the
historical receipt before trusting the transformed-code counterfactual.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

from observable_equivalence import capture_observables, compare_captured


DEFAULT_RPC_URL = "https://ethereum-rpc.publicnode.com"


class PrototypeError(RuntimeError):
    pass


class RpcClient:
    def __init__(self, url: str, timeout: int = 60) -> None:
        self.url = url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "gas-counterfactual-replay/0.1"})
        self._id = 0

    def call(self, method: str, params: list[Any]) -> Any:
        self._id += 1
        payload = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        response = self.session.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise PrototypeError(f"{method} error: {data['error']}")
        return data["result"]

    def try_call(self, method: str, params: list[Any]) -> tuple[bool, Any]:
        try:
            return True, self.call(method, params)
        except Exception as exc:  # noqa: BLE001 - saved in diagnostics.
            return False, str(exc)


def revert_snapshot_and_clear_pool(anvil: RpcClient, snapshot: str) -> Any:
    try:
        return anvil.call("evm_revert", [snapshot])
    finally:
        # Reverted mined transactions can reappear in Anvil's pool and block
        # the next exact-envelope replay as an underpriced replacement.
        anvil.try_call("anvil_dropAllTransactions", [])


def parse_quantity(value: str | None) -> int:
    if value is None:
        return 0
    return int(value, 16)


def to_quantity(value: int) -> str:
    return hex(max(value, 0))


def normalize_hex(value: str) -> str:
    text = value.strip()
    if text.startswith(("0x", "0X")):
        text = text[2:]
    if len(text) % 2:
        raise PrototypeError("hex string has odd length")
    int(text or "0", 16)
    return "0x" + text.lower()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_rpc(client: RpcClient, timeout_seconds: float = 30.0) -> None:
    deadline = time.time() + timeout_seconds
    last_error = "not started"
    while time.time() < deadline:
        try:
            client.call("eth_chainId", [])
            return
        except Exception as exc:  # noqa: BLE001 - startup polling.
            last_error = str(exc)
            time.sleep(0.25)
    raise PrototypeError(f"Anvil RPC did not become ready: {last_error}")


def load_mapping_entry(path: Path, key: str) -> dict[str, str]:
    data = json.loads(path.read_text())
    if key not in data:
        raise PrototypeError(f"mapping key not found: {key}")
    entry = data[key]
    for field in ("address", "original_bytecode", "final_bytecode"):
        if field not in entry:
            raise PrototypeError(f"mapping entry {key} missing {field}")
    return {
        "label": key,
        "address": entry["address"].lower(),
        "original_bytecode": normalize_hex(entry["original_bytecode"]),
        "transformed_bytecode": normalize_hex(entry["final_bytecode"]),
    }


def build_send_tx(tx: dict[str, Any], *, gas_override: int | None = None) -> dict[str, Any]:
    send: dict[str, Any] = {
        "from": tx["from"],
        "gas": to_quantity(gas_override) if gas_override is not None else tx["gas"],
        "value": tx.get("value", "0x0"),
        "nonce": tx["nonce"],
        "data": tx.get("input", "0x"),
    }
    if tx.get("to") is not None:
        send["to"] = tx["to"]
    if tx.get("type") is not None:
        send["type"] = tx["type"]
    if tx.get("accessList") is not None:
        send["accessList"] = tx["accessList"]
    if tx.get("maxFeePerGas") is not None:
        send["maxFeePerGas"] = tx["maxFeePerGas"]
    if tx.get("maxPriorityFeePerGas") is not None:
        send["maxPriorityFeePerGas"] = tx["maxPriorityFeePerGas"]
    if tx.get("gasPrice") is not None and tx.get("maxFeePerGas") is None:
        send["gasPrice"] = tx["gasPrice"]
    return send


def pin_next_block_env(anvil: RpcClient, block: dict[str, Any]) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    timestamp = parse_quantity(block.get("timestamp"))
    if timestamp:
        ok, result = anvil.try_call("evm_setNextBlockTimestamp", [timestamp])
        diagnostics["evm_setNextBlockTimestamp"] = {"ok": ok, "result": result}
    if block.get("baseFeePerGas") is not None:
        ok, result = anvil.try_call("anvil_setNextBlockBaseFeePerGas", [block["baseFeePerGas"]])
        diagnostics["anvil_setNextBlockBaseFeePerGas"] = {"ok": ok, "result": result}
    if block.get("miner"):
        ok, result = anvil.try_call("anvil_setCoinbase", [block["miner"]])
        diagnostics["anvil_setCoinbase"] = {"ok": ok, "result": result}
    if block.get("gasLimit") is not None:
        ok, result = anvil.try_call("anvil_setBlockGasLimit", [block["gasLimit"]])
        diagnostics["anvil_setBlockGasLimit"] = {"ok": ok, "result": result}
    return diagnostics


def send_impersonated(
    anvil: RpcClient,
    tx: dict[str, Any],
    block_env: dict[str, Any],
    *,
    top_up_sender: bool,
    gas_override: int | None = None,
    receipt_timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    sender = tx["from"]
    if top_up_sender:
        # Explicit opt-in: this can perturb BALANCE-sensitive contracts.
        anvil.call("anvil_setBalance", [sender, "0x3635c9adc5dea00000"])  # 1000 ETH
    pin_diag = pin_next_block_env(anvil, block_env)
    anvil.call("anvil_impersonateAccount", [sender])
    try:
        local_hash = anvil.call("eth_sendTransaction", [build_send_tx(tx, gas_override=gas_override)])
        anvil.try_call("evm_mine", [])
    finally:
        anvil.try_call("anvil_stopImpersonatingAccount", [sender])
    receipt = wait_for_receipt(anvil, local_hash, timeout_seconds=receipt_timeout_seconds)
    return {"local_tx_hash": local_hash, "receipt": receipt, "pin_diagnostics": pin_diag}


def wait_for_receipt(client: RpcClient, tx_hash: str, timeout_seconds: float = 60.0) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        receipt = client.call("eth_getTransactionReceipt", [tx_hash])
        if receipt is not None:
            return receipt
        time.sleep(0.25)
    raise PrototypeError(f"timed out waiting for receipt: {tx_hash}")


def start_anvil(args: argparse.Namespace, parent_block: int, port: int) -> subprocess.Popen[str]:
    anvil_bin = shutil.which(args.anvil_bin) if os.path.sep not in args.anvil_bin else args.anvil_bin
    if not anvil_bin:
        raise PrototypeError(f"could not find Anvil binary: {args.anvil_bin}")
    cmd = [
        anvil_bin,
        "--fork-url",
        args.rpc_url,
        "--fork-block-number",
        str(parent_block),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chain-id",
        str(args.chain_id),
        "--silent",
    ]
    if not args.use_storage_cache:
        cmd.append("--no-storage-caching")
    if getattr(args, "trace", False) or getattr(args, "trace_failures", False):
        if "--steps-tracing" not in args.anvil_arg and "--tracing" not in args.anvil_arg:
            cmd.append("--steps-tracing")
    if getattr(args, "relaxed_gas_on_oog", False):
        if "--disable-pool-balance-checks" not in args.anvil_arg:
            # Avoid rejecting a relaxed envelope on its maximum upfront cost.
            # Any later relaxed-only balance adjustment is recorded in the CSV.
            cmd.append("--disable-pool-balance-checks")
    cmd.extend(args.anvil_arg)
    return subprocess.Popen(  # noqa: S603 - anvil path comes from CLI/PATH.
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def stop_anvil(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except Exception:  # noqa: BLE001 - best-effort cleanup.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            pass


def collect_stderr(process: subprocess.Popen[str]) -> str:
    if process.stderr is None:
        return ""
    try:
        return process.stderr.read()
    except Exception:  # noqa: BLE001
        return ""


def find_target_index(block: dict[str, Any], tx_hash: str) -> int:
    tx_hash = tx_hash.lower()
    for idx, tx in enumerate(block["transactions"]):
        if tx["hash"].lower() == tx_hash:
            return idx
    raise PrototypeError(f"tx {tx_hash} not found in full block {block.get('number')}")


def maybe_limit_prefix(prefix: list[dict[str, Any]], max_prefix_txs: int) -> list[dict[str, Any]]:
    if max_prefix_txs <= 0:
        return prefix
    if len(prefix) > max_prefix_txs:
        raise PrototypeError(
            f"target has {len(prefix)} earlier txs in block, exceeding --max-prefix-txs={max_prefix_txs}; "
            "use --max-prefix-txs 0 to disable this guard"
        )
    return prefix


def run(args: argparse.Namespace) -> dict[str, Any]:
    entry = load_mapping_entry(Path(args.mapping_json), args.mapping_key)
    tx_hash = args.tx_hash.lower()
    archive = RpcClient(args.rpc_url)

    historical_tx = archive.call("eth_getTransactionByHash", [tx_hash])
    if not historical_tx:
        raise PrototypeError(f"transaction not found: {tx_hash}")
    historical_receipt = archive.call("eth_getTransactionReceipt", [tx_hash])
    if not historical_receipt:
        raise PrototypeError(f"receipt not found: {tx_hash}")

    block_number = parse_quantity(historical_tx["blockNumber"])
    parent_block_number = block_number - 1
    block = archive.call("eth_getBlockByNumber", [to_quantity(block_number), True])
    parent_code = archive.call("eth_getCode", [entry["address"], to_quantity(parent_block_number)])
    latest_at_parent_matches_mapping = parent_code.lower() == entry["original_bytecode"].lower()

    target_index = find_target_index(block, tx_hash)
    prefix_txs = maybe_limit_prefix(block["transactions"][:target_index], args.max_prefix_txs)

    if (historical_tx.get("to") or "").lower() != entry["address"].lower():
        raise PrototypeError(
            f"target tx is not a direct call to mapping address: tx.to={historical_tx.get('to')} "
            f"mapping.address={entry['address']}"
        )

    port = args.anvil_port or free_port()
    anvil_url = f"http://127.0.0.1:{port}"
    process = start_anvil(args, parent_block_number, port)
    anvil = RpcClient(anvil_url)
    try:
        wait_for_rpc(anvil)
        replayed_prefix: list[dict[str, Any]] = []
        for idx, prefix_tx in enumerate(prefix_txs):
            if args.verbose:
                print(f"replaying prefix tx {idx + 1}/{len(prefix_txs)} {prefix_tx['hash']}", flush=True)
            result = send_impersonated(anvil, prefix_tx, block, top_up_sender=args.top_up_senders)
            replayed_prefix.append(
                {
                    "index": idx,
                    "historical_tx_hash": prefix_tx["hash"],
                    "local_tx_hash": result["local_tx_hash"],
                    "gasUsed": result["receipt"].get("gasUsed"),
                    "status": result["receipt"].get("status"),
                }
            )

        snapshot = anvil.call("evm_snapshot", [])

        if args.verbose:
            print(f"running original target {tx_hash}", flush=True)
        original_run = send_impersonated(anvil, historical_tx, block, top_up_sender=args.top_up_senders)
        original_local_receipt = original_run["receipt"]
        # Capture observable behaviour of the ORIGINAL run BEFORE reverting it off
        # the node (afterwards it can no longer be traced).
        original_obs = capture_observables(anvil, original_run["local_tx_hash"])

        revert_snapshot_and_clear_pool(anvil, snapshot)
        snapshot_after_revert = anvil.call("evm_snapshot", [])
        anvil.call("anvil_setCode", [entry["address"], entry["transformed_bytecode"]])
        if args.verbose:
            print(f"running transformed target {tx_hash}", flush=True)
        transformed_run = send_impersonated(anvil, historical_tx, block, top_up_sender=args.top_up_senders)
        transformed_local_receipt = transformed_run["receipt"]
        transformed_obs = capture_observables(anvil, transformed_run["local_tx_hash"])
        try:
            revert_snapshot_and_clear_pool(anvil, snapshot_after_revert)
        except Exception:
            pass
    finally:
        stderr_before_stop = collect_stderr(process) if process.poll() is not None else ""
        stop_anvil(process)

    historical_gas = parse_quantity(historical_receipt.get("gasUsed"))
    original_local_gas = parse_quantity(original_local_receipt.get("gasUsed"))
    transformed_local_gas = parse_quantity(transformed_local_receipt.get("gasUsed"))
    validated = historical_gas == original_local_gas
    original_success = original_local_receipt.get("status") == "0x1"
    transformed_success = transformed_local_receipt.get("status") == "0x1"
    comparable_success_delta = validated and original_success and transformed_success

    # Metric 2: observable-behaviour equivalence (return data + storage + logs).
    # Only meaningful when both runs succeed; when they don't, status already
    # tells the story, so leave the observable flags as measured (they simply
    # won't be counted toward the observable-equivalence rate downstream).
    observable = compare_captured(
        original_obs, transformed_obs, original_local_receipt, transformed_local_receipt,
    )

    return {
        "label": entry["label"],
        "address": entry["address"],
        "tx_hash": tx_hash,
        "rpc_url": args.rpc_url,
        "fork_parent_block": parent_block_number,
        "target_block": block_number,
        "target_index_in_block": target_index,
        "prefix_txs_replayed": len(prefix_txs),
        "parent_code_matches_mapping_original": latest_at_parent_matches_mapping,
        "top_up_senders": args.top_up_senders,
        "historical_receipt": {
            "gasUsed": historical_receipt.get("gasUsed"),
            "status": historical_receipt.get("status"),
            "effectiveGasPrice": historical_receipt.get("effectiveGasPrice"),
        },
        "local_original_receipt": {
            "local_tx_hash": original_run["local_tx_hash"],
            "gasUsed": original_local_receipt.get("gasUsed"),
            "status": original_local_receipt.get("status"),
            "effectiveGasPrice": original_local_receipt.get("effectiveGasPrice"),
        },
        "local_transformed_receipt": {
            "local_tx_hash": transformed_run["local_tx_hash"],
            "gasUsed": transformed_local_receipt.get("gasUsed"),
            "status": transformed_local_receipt.get("status"),
            "effectiveGasPrice": transformed_local_receipt.get("effectiveGasPrice"),
        },
        "validated_original_receipt_match": validated,
        "counterfactual_outcome": (
            "both_succeed"
            if original_success and transformed_success
            else "original_succeeds_transformed_fails"
            if original_success and not transformed_success
            else "original_fails_transformed_succeeds"
            if not original_success and transformed_success
            else "both_fail"
        ),
        # --- Metric 1: status/gas equivalence (existing) is above (counterfactual_outcome / gas deltas).
        # --- Metric 2: observable-behaviour equivalence (new) ---
        **observable,
        "gas_delta_if_validated": transformed_local_gas - original_local_gas if comparable_success_delta else None,
        "unvalidated_gas_delta": transformed_local_gas - original_local_gas,
        "gas_delta_note": (
            "Comparable only when the original receipt validates and both local executions succeed. "
            "If transformed status is 0x0 and gasUsed equals the gas limit, treat this as a counterfactual failure/OOG witness."
        ),
        "replayed_prefix": replayed_prefix,
        "notes": [
            "A' has no historical receipt; transformed gasUsed is a local counterfactual.",
            "Use gas_delta_if_validated only when validated_original_receipt_match is true.",
            "If validation fails, inspect block-context differences, skipped prefix txs, and Anvil limitations.",
        ],
        "anvil_stderr_if_failed_early": stderr_before_stop,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-json", required=True, help="JSON mapping with original_bytecode/final_bytecode/address")
    parser.add_argument("--mapping-key", required=True, help="Mapping key, e.g. testmal_0667")
    parser.add_argument("--tx-hash", required=True, help="Historical transaction hash to replay")
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL, help="Archive RPC URL")
    parser.add_argument("--output-dir", default="replay_results/counterfactual_receipts", help="Output directory")
    parser.add_argument("--anvil-bin", default="anvil", help="Path/name of Anvil binary")
    parser.add_argument("--anvil-port", type=int, default=0, help="Fixed Anvil port; default chooses a free port")
    parser.add_argument("--anvil-arg", action="append", default=[], help="Extra argument passed to Anvil")
    parser.add_argument("--chain-id", type=int, default=1, help="Fork chain ID")
    parser.add_argument(
        "--use-storage-cache",
        action="store_true",
        help="Allow Anvil fork storage caching. Default disables it to limit disk usage.",
    )
    parser.add_argument(
        "--max-prefix-txs",
        type=int,
        default=500,
        help="Abort if target has more earlier block txs than this; 0 disables guard",
    )
    parser.add_argument(
        "--top-up-senders",
        action="store_true",
        help="Top up impersonated senders. Avoid by default because BALANCE-sensitive contracts can observe this.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print prefix replay progress")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = run(args)
    except Exception as exc:  # noqa: BLE001 - write structured failure.
        failure = {"ok": False, "error": str(exc)}
        failure_path = output_dir / "counterfactual_receipt_error.json"
        failure_path.write_text(json.dumps(failure, indent=2) + "\n")
        print(f"ERROR: {exc}", file=sys.stderr)
        print(f"Wrote {failure_path}")
        return 1

    label = result["label"]
    tx_hash = result["tx_hash"]
    output_path = output_dir / f"{label}_{tx_hash}_counterfactual_receipt.json"
    output_path.write_text(json.dumps({"ok": True, **result}, indent=2) + "\n")
    print(f"Wrote {output_path}")
    print(
        "validated_original_receipt_match="
        f"{result['validated_original_receipt_match']} "
        f"gas_delta_if_validated={result['gas_delta_if_validated']} "
        f"unvalidated_gas_delta={result['unvalidated_gas_delta']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
