from __future__ import annotations

import argparse
import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from counterfactual_receipt import pin_next_block_env, revert_snapshot_and_clear_pool
from phishing_receipt_batch import (
    Candidate,
    Variant,
    classify_trace_failure,
    decode_revert_data,
    ensure_relaxed_sender_affordability,
    execute_candidate_group_with_retries,
    incomplete_group_keys,
    load_failed_variant_keys,
    maybe_write_trace,
    parse_args as parse_batch_args,
    prune_incomplete_group_rows,
    refresh_compressed_trace_paths,
    run_transformed_with_relaxed_oog,
    trace_transaction,
)
from run import load_mapping, parse_args


def variant() -> Variant:
    return Variant(
        dataset="test",
        classifier="test",
        run="test",
        mapping_id="test",
        mapping_json=Path("mapping.json"),
        label="testmal_0001",
        address="0x0000000000000000000000000000000000000001",
        original_bytecode="0x00",
        transformed_bytecode="0x01",
    )


def candidate() -> Candidate:
    return Candidate(
        label="testmal_0001",
        address="0x0000000000000000000000000000000000000001",
        tx_hash="0x01",
        source_files=(),
        target_index_in_block=0,
        target_block=2,
        parent_block=1,
    )


class RelaxedOogTests(unittest.TestCase):
    def test_missing_address_is_recovered_from_exact_bytecode_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            address = "0x0000000000000000000000000000000000000001"
            address_map = root / "address_map.json"
            mapping = root / "mapping.json"
            address_map.write_text(
                json.dumps(
                    {
                        "reference": {
                            "address": address,
                            "original_bytecode": "0x6000",
                            "final_bytecode": "0x6001",
                        }
                    }
                )
            )
            mapping.write_text(
                json.dumps(
                    {
                        "sample": {
                            "original_bytecode": "0x6000",
                            "final_bytecode": "0x6001",
                        }
                    }
                )
            )

            variants, invalid = load_mapping(mapping, address_map)

            self.assertEqual(invalid, [])
            self.assertEqual(variants["sample"][0].address, address)

    def test_missing_address_falls_back_to_unique_original_bytecode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            address = "0x0000000000000000000000000000000000000002"
            address_map = root / "address_map.json"
            mapping = root / "mapping.json"
            address_map.write_text(
                json.dumps(
                    {
                        "reference": {
                            "address": address,
                            "original_bytecode": "0x6000",
                            "final_bytecode": "0x6001",
                        }
                    }
                )
            )
            mapping.write_text(
                json.dumps(
                    {
                        "sample": {
                            "original_bytecode": "0x6000",
                            "final_bytecode": "0x6002",
                        }
                    }
                )
            )

            variants, invalid = load_mapping(mapping, address_map)

            self.assertEqual(invalid, [])
            self.assertEqual(variants["sample"][0].address, address)

    def test_missing_address_without_bytecode_match_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            address_map = root / "address_map.json"
            mapping = root / "mapping.json"
            address_map.write_text("{}")
            mapping.write_text(
                json.dumps(
                    {
                        "sample": {
                            "original_bytecode": "0x6000",
                            "final_bytecode": "0x6001",
                        }
                    }
                )
            )

            variants, invalid = load_mapping(mapping, address_map)

            self.assertEqual(variants, {})
            self.assertIn("did not uniquely match", invalid[0]["reason"])

    def test_target_block_gas_limit_is_pinned(self) -> None:
        class FakeRpc:
            def __init__(self) -> None:
                self.calls = []

            def try_call(self, method, params):
                self.calls.append((method, params))
                return True, True

        rpc = FakeRpc()
        diagnostics = pin_next_block_env(rpc, {"gasLimit": "0x1c9c380"})
        self.assertIn(
            ("anvil_setBlockGasLimit", ["0x1c9c380"]),
            rpc.calls,
        )
        self.assertTrue(diagnostics["anvil_setBlockGasLimit"]["ok"])

    def test_snapshot_revert_clears_anvil_transaction_pool(self) -> None:
        class FakeRpc:
            def __init__(self) -> None:
                self.calls = []

            def call(self, method, params):
                self.calls.append((method, params))
                return True

            def try_call(self, method, params):
                self.calls.append((method, params))
                return True, True

        rpc = FakeRpc()
        revert_snapshot_and_clear_pool(rpc, "0x7")
        self.assertEqual(
            rpc.calls,
            [
                ("evm_revert", ["0x7"]),
                ("anvil_dropAllTransactions", []),
            ],
        )

    def test_trace_failure_classification(self) -> None:
        self.assertEqual(
            classify_trace_failure(
                {"failed": True, "error": "Some(OutOfGas(Memory))", "structLogs": []}
            ),
            ("out_of_gas", True),
        )
        self.assertEqual(
            classify_trace_failure(
                {"failed": True, "error": "Some(InvalidJump)", "structLogs": []}
            ),
            ("invalid_jump", False),
        )
        self.assertEqual(
            classify_trace_failure(
                {
                    "failed": True,
                    "structLogs": [
                        {"depth": 2, "op": "CALL", "error": "Some(OutOfGas)"},
                        {"depth": 1, "op": "REVERT"},
                    ],
                }
            ),
            ("revert", False),
        )

    def test_trace_failures_implies_relaxed_retry_flag(self) -> None:
        args = parse_args(["mapping.json", "--trace-failures"])
        self.assertTrue(args.relaxed_gas_on_oog)

    def test_batch_parallel_failure_only_flags(self) -> None:
        args = parse_batch_args(
            [
                "--candidate-csv",
                "outcomes.csv",
                "--candidate-failures-only",
                "--workers",
                "8",
                "--trace-failures",
            ]
        )
        self.assertEqual(args.workers, 8)
        self.assertEqual(args.worker_mode, "process")
        self.assertEqual(args.groups_per_worker, 1)
        self.assertEqual(args.auto_resume_rounds, 3)
        self.assertTrue(args.candidate_failures_only)
        self.assertTrue(args.relaxed_gas_on_oog)
        self.assertEqual(args.trace_compression, "gzip")
        self.assertFalse(args.trace_memory)

    def test_trace_request_omits_step_memory_by_default(self) -> None:
        class FakeRpc:
            def __init__(self) -> None:
                self.params = None

            def call(self, _method, params):
                self.params = params
                return {"failed": True, "structLogs": []}

        rpc = FakeRpc()
        trace_transaction(rpc, "0x01")

        config = rpc.params[1]
        self.assertTrue(config["disableMemory"])
        self.assertFalse(config["enableMemory"])
        self.assertFalse(config["disableStack"])

    @patch(
        "phishing_receipt_batch.trace_transaction",
        return_value={
            "failed": True,
            "error": "Some(InvalidJump)",
            "structLogs": [
                {
                    "pc": 7,
                    "op": "JUMP",
                    "gas": 100,
                    "gasCost": 8,
                    "depth": 1,
                    "stack": ["0x1234"],
                }
            ],
        },
    )
    def test_trace_files_are_streamed_as_gzip(self, _trace) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                output_root=tmp,
                trace=True,
                trace_failures=False,
                trace_compression="gzip",
                trace_memory=False,
            )
            result = maybe_write_trace(
                args=args,
                anvil=object(),
                candidate=candidate(),
                variant=variant(),
                role="transformed",
                local_tx_hash="0x02",
                receipt={"status": "0x0"},
            )

            self.assertTrue(result["json"].endswith(".json.gz"))
            self.assertTrue(result["log"].endswith(".log.gz"))
            self.assertEqual(result["failure_reason"], "Some(InvalidJump)")
            with gzip.open(result["json"], "rt") as handle:
                self.assertEqual(json.load(handle)["error"], "Some(InvalidJump)")
            with gzip.open(result["log"], "rt") as handle:
                readable = handle.read()
            self.assertIn("OPCODE: JUMP", readable)
            self.assertIn("'0x1234'", readable)

    def test_solidity_revert_data_is_decoded(self) -> None:
        message = b"not allowed"
        encoded = (
            bytes.fromhex("08c379a0")
            + (32).to_bytes(32, "big")
            + len(message).to_bytes(32, "big")
            + message.ljust(32, b"\0")
        )
        self.assertEqual(
            decode_revert_data(encoded.hex()),
            'Error("not allowed")',
        )

    def test_failed_variant_keys_select_only_failed_mapping_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "label",
                        "tx_hash",
                        "mapping_id",
                        "local_original_status",
                        "local_transformed_status",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "label": "testmal_0001",
                        "tx_hash": "0xABC",
                        "mapping_id": "failed/run",
                        "local_original_status": "0x1",
                        "local_transformed_status": "0x0",
                    }
                )
                writer.writerow(
                    {
                        "label": "testmal_0001",
                        "tx_hash": "0xABC",
                        "mapping_id": "success/run",
                        "local_original_status": "0x1",
                        "local_transformed_status": "0x1",
                    }
                )

            self.assertEqual(
                load_failed_variant_keys([path]),
                {("testmal_0001", "0xabc"): {"failed/run"}},
            )

    def test_resume_prunes_only_incomplete_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "combined.csv"
            jsonl_path = root / "combined.jsonl"
            rows = [
                {"label": "good", "tx_hash": "0x1", "ok": "True"},
                {"label": "bad", "tx_hash": "0x2", "ok": "False"},
            ]
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["label", "tx_hash", "ok"],
                )
                writer.writeheader()
                writer.writerows(rows)
            jsonl_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

            self.assertEqual(
                prune_incomplete_group_rows(
                    csv_path,
                    jsonl_path,
                    root / "diagnostics",
                ),
                (1, 1),
            )
            with csv_path.open(newline="") as handle:
                kept = list(csv.DictReader(handle))
            self.assertEqual([row["label"] for row in kept], ["good"])

    def test_incomplete_group_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combined.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "label",
                        "tx_hash",
                        "ok",
                        "local_transformed_relaxed_outcome",
                    ],
                )
                writer.writeheader()
                writer.writerow({"label": "good", "tx_hash": "0x1", "ok": "True"})
                writer.writerow({"label": "bad", "tx_hash": "0x2", "ok": "False"})
                writer.writerow({"label": "bad", "tx_hash": "0x2", "ok": "True"})
                writer.writerow(
                    {
                        "label": "relaxed",
                        "tx_hash": "0x3",
                        "ok": "True",
                        "local_transformed_relaxed_outcome": "execution_error",
                    }
                )
            self.assertEqual(
                incomplete_group_keys(path),
                {("bad", "0x2"), ("relaxed", "0x3")},
            )

    @patch("phishing_receipt_batch.run_candidate_group")
    def test_replacement_underpriced_retries_in_fresh_group_run(self, run_group) -> None:
        run_group.side_effect = [
            [{"error": "replacement transaction underpriced"}],
            [{"error": "", "ok": True}],
        ]
        args = argparse.Namespace(
            group_retries=3,
            group_retry_backoff_seconds=0,
            rpc_url="http://rpc.invalid",
        )

        _candidate, rows = execute_candidate_group_with_retries(
            args=args,
            candidate=candidate(),
            variants=[variant()],
        )

        self.assertEqual(run_group.call_count, 2)
        self.assertTrue(rows[0]["ok"])

    def test_resume_refreshes_paths_after_external_trace_compression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "combined.csv"
            jsonl_path = root / "combined.jsonl"
            old_trace = root / "trace.log"
            compressed_trace = root / "trace.log.gz"
            compressed_trace.write_bytes(b"compressed")
            row = {
                "label": "good",
                "tx_hash": "0x1",
                "local_transformed_trace_log": str(old_trace),
            }
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            jsonl_path.write_text(json.dumps(row) + "\n")

            self.assertEqual(
                refresh_compressed_trace_paths(csv_path, jsonl_path),
                1,
            )
            with csv_path.open(newline="") as handle:
                refreshed = next(csv.DictReader(handle))
            self.assertEqual(
                refreshed["local_transformed_trace_log"],
                str(compressed_trace),
            )

    def test_relaxed_sender_balance_is_raised_only_to_required_cap(self) -> None:
        class FakeRpc:
            def __init__(self) -> None:
                self.calls = []

            def call(self, method, params):
                self.calls.append((method, params))
                if method == "eth_getBalance":
                    return "0x64"
                return True

        rpc = FakeRpc()
        adjusted, before, after = ensure_relaxed_sender_affordability(
            rpc,
            {
                "from": "0x0000000000000000000000000000000000000001",
                "value": "0xa",
                "gasPrice": "0x2",
            },
            100,
        )

        self.assertTrue(adjusted)
        self.assertEqual((before, after), (100, 210))
        self.assertEqual(rpc.calls[-1], ("anvil_setBalance", [rpc.calls[0][1][0], "0xd2"]))

    @patch(
        "phishing_receipt_batch.ensure_relaxed_sender_affordability",
        return_value=(False, 1_000_000, 1_000_000),
    )
    @patch("phishing_receipt_batch.run_transformed_once")
    def test_oog_retries_from_same_runner_with_block_gas_limit(
        self,
        run_once,
        _ensure_affordability,
    ) -> None:
        run_once.side_effect = [
            (
                {"status": "0x0", "gasUsed": "0x186a0"},
                None,
                {"failure_kind": "out_of_gas", "out_of_gas": True},
            ),
            (
                {"status": "0x1", "gasUsed": "0x1d4c0"},
                None,
                None,
            ),
        ]
        result = run_transformed_with_relaxed_oog(
            args=argparse.Namespace(relaxed_gas_on_oog=True),
            anvil=object(),
            candidate=candidate(),
            variant=variant(),
            block={"gasLimit": "0x1c9c380"},
            tx={
                "from": "0x0000000000000000000000000000000000000002",
                "gas": "0x186a0",
            },
            code="0x01",
            address="0x0000000000000000000000000000000000000001",
            top_up_senders=False,
        )

        self.assertTrue(result.relaxed_attempted)
        self.assertEqual(result.relaxed_gas_limit, 30_000_000)
        self.assertEqual(result.relaxed_receipt["status"], "0x1")
        self.assertEqual(run_once.call_count, 2)
        self.assertEqual(run_once.call_args_list[1].kwargs["gas_limit"], 30_000_000)
        self.assertEqual(run_once.call_args_list[1].kwargs["role"], "transformed_relaxed")
        self.assertFalse(run_once.call_args_list[1].kwargs["write_trace"])

    @patch(
        "phishing_receipt_batch.ensure_relaxed_sender_affordability",
        return_value=(False, 1_000_000, 1_000_000),
    )
    @patch("phishing_receipt_batch.run_transformed_once")
    def test_relaxed_failure_is_replayed_with_tracing(
        self,
        run_once,
        _ensure_affordability,
    ) -> None:
        strict_trace = {"failure_kind": "out_of_gas", "out_of_gas": True}
        relaxed_trace = {
            "failure_kind": "invalid_jump",
            "out_of_gas": False,
            "json": "trace.json",
            "log": "trace.log",
            "error": "",
        }
        run_once.side_effect = [
            ({"status": "0x0", "gasUsed": "0x100"}, None, strict_trace),
            ({"status": "0x0", "gasUsed": "0x200"}, None, None),
            ({"status": "0x0", "gasUsed": "0x200"}, None, relaxed_trace),
        ]

        class FakeRpc:
            def call(self, method, _params):
                if method == "evm_snapshot":
                    return "0x1"
                return True

            def try_call(self, _method, _params):
                return True, True

        result = run_transformed_with_relaxed_oog(
            args=argparse.Namespace(
                relaxed_gas_on_oog=True,
                trace_failures=True,
            ),
            anvil=FakeRpc(),
            candidate=candidate(),
            variant=variant(),
            block={"gasLimit": "0x1c9c380"},
            tx={
                "from": "0x0000000000000000000000000000000000000002",
                "gas": "0x100",
            },
            code="0x01",
            address="0x0000000000000000000000000000000000000001",
            top_up_senders=False,
        )

        self.assertEqual(run_once.call_count, 3)
        self.assertEqual(result.relaxed_trace, relaxed_trace)
        self.assertTrue(run_once.call_args_list[2].kwargs["write_trace"])
        self.assertEqual(
            run_once.call_args_list[2].kwargs["role"],
            "transformed_relaxed",
        )

    @patch("phishing_receipt_batch.run_transformed_once")
    def test_non_oog_failure_is_not_retried(self, run_once) -> None:
        run_once.return_value = (
            {"status": "0x0", "gasUsed": "0x186a0"},
            None,
            {"failure_kind": "invalid_jump", "out_of_gas": False},
        )
        result = run_transformed_with_relaxed_oog(
            args=argparse.Namespace(relaxed_gas_on_oog=True),
            anvil=object(),
            candidate=candidate(),
            variant=variant(),
            block={"gasLimit": "0x1c9c380"},
            tx={"gas": "0x186a0"},
            code="0x01",
            address="0x0000000000000000000000000000000000000001",
            top_up_senders=False,
        )

        self.assertFalse(result.relaxed_attempted)
        self.assertEqual(run_once.call_count, 1)


if __name__ == "__main__":
    unittest.main()
