# Recompilation baseline (RQ1)

How many attack-set contracts evade a classifier when their verified source is recompiled with
another compiler version and/or the optimizer switched, without editing the source.

`jobs.jsonl.gz`: one job per attack-set contract with verified source on Etherscan (728). Each job
holds the standard-JSON compiler input that reproduces Etherscan's verified settings, the compiler
version Etherscan lists, and the deployed bytecode.

Needs node (tested with 20.18.0) and the solc-js wrapper. The soljson compilers are downloaded from
binaries.soliditylang.org into `soljson/` on first use.

```bash
cd recompile
npm ci                                   # solc-js wrapper 0.8.30
gunzip -k jobs.jsonl.gz
# every solc release each contract's pragmas allow, optimizer as deployed and switched
python recompile_versions.py jobs.jsonl out --workers 32      # out/variants.jsonl, out/runtimes.jsonl
# classify each distinct runtime with the six models of its task
python classify_unique.py .. out/runtimes.jsonl out/classified.jsonl
python summarize.py out out/classified.jsonl summary.csv
```

`summary.csv` is shipped as `results-summaries/recompile/summary.csv`. A contract counts as evaded if
at least one configuration other than the deployed one (deployed build, optimizer as deployed) is
classified benign. Runtime code is `deployedBytecode` with immutable values copied from the deployed
bytecode. A compile that fails (pragma or compiler incompatibility) gives no variant.
