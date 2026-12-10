# On-chain replay (RQ2, App. J)

Behavior preservation and runtime gas are measured by replaying historical
transactions of each malicious contract on a fork of Ethereum mainnet, once with
the original bytecode $A$ and once with the evasive bytecode $A'$ at the same
address, and comparing the receipts (status, return data, logs, gas used).

## Inputs

1. **Attack outputs.** For every run directory of the grid, derive the
   per-sample mapping `{name: {original_bytecode, final_bytecode, evasive}}`:

   ```bash
   python scripts/replay/build_bytecode_mapping.py results   # writes bytecode_mapping.json next to results.json
   ```

2. **Bytecode → address mapping.** Which mainnet address hosts each malicious
   bytecode: `datasets/<dataset>/replay_mapping/address_map.json`.

## Replay

The replay tool is `gas-gadget/run.py` (setup and options in
[gas-gadget/README.md](../gas-gadget/README.md)). It needs an archive RPC
endpoint (`--rpc-url` or `ETH_RPC_URL`) and, to discover transactions, an
Etherscan API key (`ETHERSCAN_API_KEY`). Per run directory:

```bash
python gas-gadget/run.py results/<dataset>/<classifier>/<run>/bytecode_mapping.json \
    --address-map datasets/<dataset>/replay_mapping/address_map.json \
    --trace-failures --max-txs-per-contract 5 --rpc-url <archive RPC> --resume
```

`--max-txs-per-contract 5` matches the paper (up to five transactions per
bytecode when available). For a transaction in block $b$, the tool rebuilds the
state at block $b-1$, re-executes the transactions that precede it in block $b$
(up to `--max-prefix-txs`, default 25),
then replays it. `--trace-failures` classifies a failed $A'$ replay: when the
trace reports out-of-gas, the same state is rebuilt on a separate node and $A'$
is retried with the block's full gas limit, which separates a gas-limit failure
from a change in behavior.

## Results and tables

The replay outcomes of the seed-42 grid are shipped in `results-summaries/replay/<dataset>/<classifier>__<setting>.csv`:
one row per (variant, transaction), the columns of `run.py`'s `combined_receipt_outcomes.csv` that
the tables use, with the duplicates of re-run cells already resolved. `tx_gas_limit.json` caches each
transaction's gas limit.

```bash
python scripts/replay/aggregate.py       # per-cell equivalence classes (oog, nested_oog, gas_check, break, ...)
python scripts/replay/paper_metrics.py   # tab:equivalence-grid, tab:attack-cost, tab:gas-cost, gas-limit headroom
```

Both accept another directory of `run.py` outputs as their first argument.

`gas-gadget/example/` holds 20 $A$/$A'$ pairs with one transaction each, to check
the setup:

```bash
python gas-gadget/run.py gas-gadget/example/selected_pairs.json \
    --address-map datasets/phishing1_PhishingHook/replay_mapping/address_map.json \
    --candidate-csv gas-gadget/example/selected_transactions.csv \
    --trace-failures --max-txs-per-contract 1
```
