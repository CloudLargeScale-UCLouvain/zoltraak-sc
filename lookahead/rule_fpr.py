"""False positives of LookAhead on its benign test contracts, without and with the zero-public-function
rule (a contract over 1 KB in which Gigahorse finds no public function is labelled malicious).
Reads the stored Gigahorse features of the benign contracts (features.db) and the model's test scores.

usage: python lookahead/rule_fpr.py <LookAhead checkout> <model_dir>
"""
import sqlite3
import sys

import pandas as pd

L, model_dir = sys.argv[1], sys.argv[2]
scores = pd.read_csv(f"{model_dir}/test_scores.csv")
feats = pd.read_sql("SELECT contract_address, PublicFuncNum, contract_bytecodeLen FROM benign_table",
                    sqlite3.connect(f"{L}/dataset/features.db"))
ben = scores[scores.tag == 0].merge(feats, on="contract_address", how="left")
n_bytes = (ben.contract_bytecodeLen.astype(float) - 2) / 2          # stored as len("0x" + hex)
rule = (ben.PublicFuncNum.astype(float) == 0) & (n_bytes > 1000)
fp, fp_rule = int((ben["KNN Classifier"] == 1).sum()), int(((ben["KNN Classifier"] == 1) | rule).sum())
print(f"benign test contracts {len(ben)}: false positives {fp} ({100 * fp / len(ben):.2f}%), "
      f"with the rule {fp_rule} ({100 * fp_rule / len(ben):.2f}%)")
