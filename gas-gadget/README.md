# Counterfactual Gas CSV Tool

Generate a receipt-based CSV comparing historical contract bytecode A with counterfactual bytecode A'.

```bash
export ETHERSCAN_API_KEY="<YOUR-KEY-HERE>"
./setup.sh
python3 run.py bytecode_mapping.json
```

- `address` in the JSON is optional: when absent, the gadget recovers it by matching the bytecode against the mapping given with `--address-map` (`datasets/<dataset>/replay_mapping/address_map.json`).
- `--trace-failures` classifies failed strict A' traces. If the trace reports OOG, the tool reconstructs the same pre-transaction state on a separate untraced node and retries A' with the target block's full gas limit.
  - **Strict failures** are summarized in `local_transformed_failure_kind` and `local_transformed_failure_reason`.
  - A **relaxed failure** is similarly reported in `local_transformed_relaxed_failure_kind` and `local_transformed_relaxed_failure_reason`.
  - A **relaxed success** has `local_transformed_relaxed_outcome=succeeds` and a `relaxed_gas_delta_if_validated` value.

The default archive RPC is `https://eth-mainnet.public.blastapi.io`; it can be overridden with `ETH_RPC_URL` or `--rpc-url`. Etherscan discovery uses the key in `data/defaults.json`, unless `ETHERSCAN_API_KEY` or `--etherscan-api-key` overrides it.

## Run the included example

```bash
python3 run.py example/selected_pairs.json \
  --candidate-csv example/selected_transactions.csv \
  --trace-failures \
  --max-txs-per-contract 1
```

This replays one historical transaction for each of the 20 included `A`/`A'` pairs. `--trace-failures` records failure reasons and performs the relaxed-gas diagnostic for trace-confirmed OOG cases.
