# On-chain replay

Behavior preservation and runtime gas are measured by replaying historical
transactions of each malicious contract on a fork of Ethereum mainnet, once with
the original bytecode $A$ and once with the evasive bytecode $A'$ at the same
address, and comparing the receipts (status, return data, logs, gas used).

## Inputs

1. **Attack outputs.** For every run directory, derive the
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

`--max-txs-per-contract 5` replays up to five transactions per bytecode when
available. For a transaction in block $b$, the tool rebuilds the
state at block $b-1$, re-executes the transactions that precede it in block $b$
(up to `--max-prefix-txs`, default 25),
then replays it. `--trace-failures` classifies a failed $A'$ replay: when the
trace reports out-of-gas, the same state is rebuilt on a separate node and $A'$
is retried with the block's full gas limit, which separates a gas-limit failure
from a change in behavior.

## Results and tables

`run.py` writes its outputs to `replay_results/` (or `--output-root`). The two
scripts below read the CSVs `run.py` writes under that folder; if a
cell was replayed twice, they keep the better-resolved row for each transaction.

```bash
python scripts/replay/aggregate.py   # per-cell equivalence classes (oog, nested_oog, gas_check, break, ...)
python scripts/replay/metrics.py     # equivalence, attack cost, gas cost, gas-limit headroom
```

Both take another folder as their first argument. `metrics.py` fetches each
transaction's gas limit once from public RPC endpoints and caches it in
`<replay_dir>/tx_gas_limit.json`.

`gas-gadget/example/` holds 20 $A$/$A'$ pairs with one transaction each, to check
the setup:

```bash
python gas-gadget/run.py gas-gadget/example/selected_pairs.json \
    --address-map datasets/phishing1/replay_mapping/address_map.json \
    --candidate-csv gas-gadget/example/selected_transactions.csv \
    --trace-failures --max-txs-per-contract 1
```
