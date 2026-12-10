"""Stored features row, bytecode and block of every LookAhead attack contract (ETH and BSC).

usage: python lookahead/build_attacks.py <LookAhead checkout> <out attacks.json>
"""
import json
import sqlite3
import sys

L, out = sys.argv[1], sys.argv[2]
feat = sqlite3.connect(f"{L}/dataset/features.db")
res = {}
for chain, table, db in [("eth", "attack_ether_table", "evm_attack_data.db"), ("bsc", "attack_bsc_table", "bsc_attack_data.db")]:
    cols = [c[1] for c in feat.execute(f"PRAGMA table_info({table})")]
    con = sqlite3.connect(f"{L}/LookAhead_Dataset/{db}")
    bc = dict(con.execute("SELECT contract_address, bytecode FROM bytecode_table"))
    blk = dict(con.execute("SELECT contract_address, blockNumber FROM tx_info_table"))
    for r in feat.execute(f"SELECT * FROM {table}"):
        row = dict(zip(cols, r))
        a = row["contract_address"]
        res[a] = {"address": a, "chain": chain, "row": row, "bytecode": bc.get(a),
                  "block": int(blk[a], 16) if a in blk else None}
json.dump(res, open(out, "w"))
print(len(res), "contracts;", sum(v["bytecode"] is None for v in res.values()), "without bytecode;",
      sum(v["block"] is None for v in res.values()), "without block")
