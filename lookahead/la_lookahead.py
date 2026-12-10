"""LookAhead's hybrid detector as a zoltraak-sc classifier.

One query = LookAhead's feature pipeline on the candidate bytecode, as its Gigahorse server
runs it (gigahorse.py features client with -T 60, then codetext.py), then the hybrid model
trained by train_save.py: XGBoost and transformer scores, KNN meta classifier decides.

The row scored is the original contract's stored features.db row with the 34 Gigahorse
features, contract_bytecodeLen and txDataLen replaced by the candidate's. The decompiled text is
labelled with the original's address labels (taken from the stored text), so no Etherscan
call is made; an address the original does not have gets "UnknownTarget", the label
ContractLabelHandler gives an unverified address.

An extraction that fails, or takes longer than the 70 s timeout of LookAhead's client
(contract_feature_handler.py), gives no score; the query then counts as detected.

zero_public_check=True adds a defender check on top of the model: a contract over
ZERO_PUBLIC_MIN_BYTES whose decompilation has 0 public functions counts as detected
(1.35% of LookAhead's benign contracts, 0% of its attack contracts).
"""
import json
import os
import pickle
import re
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["LA_ROOT"])   # LookAhead checkout: decompiler/ (Gigahorse built), model_eval/
DECOMPILER = ROOT / "decompiler"
CLIENT_TIMEOUT = 70
ZERO_PUBLIC_MIN_BYTES = 1000
ADDRESS = re.compile(r"(?i)(?:0x)?[0-9a-f]{40}")   # ContractLabelHandler's pattern

sys.path.insert(0, str(ROOT / "model_eval"))
_la = runpy.run_path(str(ROOT / "model_eval/evaluate_all.py"), run_name="la_eval")
ALL_FEATURE_NAME = _la["ALL_FEATURE_NAME"]
GH_FEATURES = ALL_FEATURE_NAME[8:42]
assert GH_FEATURES[0] == "PublicFuncNum" and GH_FEATURES[-1] == "swapCallCount"
_prep = object.__new__(_la["HybridModelEvaluator"])   # for its featurePreprocess

from classifiers.base import BaseClassifier
from evm.disassembler import normalize_hex


def extract(hexcode, address, block, work, chain="eth"):
    """Gigahorse features client + codetext.py on one bytecode.
    Returns (34 feature strings or None, raw decompiled text or None, seconds).
    BSC contracts use codetext_bsc.py: codetext.py with its storage reads sent to BSC
    (the released script passes "eth" for every contract) through Alchemy's BNB endpoint."""
    work = Path(work).resolve()   # the tools below run in decompiler/
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    f = work / f"{address}.hex"
    f.write_text("0x" + hexcode)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{DECOMPILER}/lib:{DECOMPILER}/gigahorse-toolchain/souffle-addon")
    t0 = time.time()
    subprocess.run(["python3", "gigahorse-toolchain/gigahorse.py", "-C",
                    "gigahorse-toolchain/clients/features_client.dl", str(f), "-w", str(work / "w"),
                    "--restart", "-T", "60", "-r", str(work / "gh_results.json")], cwd=DECOMPILER, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    subprocess.run([os.environ.get("LA_GH_PYTHON", "python3"), "codetext_bsc.py" if chain == "bsc" else "codetext.py", address, str(block), str(work / "w")],
                   cwd=DECOMPILER, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    secs = time.time() - t0
    out = work / "w" / address / "out"
    feats = (out / "AllFeature.csv").read_text().strip().split("\t") if (out / "AllFeature.csv").exists() else None
    text = (out / "codetext.tac").read_text() if (out / "codetext.tac").exists() else None
    if feats is not None and len(feats) != len(GH_FEATURES):
        feats = None
    return feats, text, secs


def gh_info(work):
    """Gigahorse's own record of the last extraction in work: decompiler config ("default", or
    "scalable" when the default decompilation ran out of time), its timings, timeouts and errors."""
    try:
        _, _, meta, a = json.load(open(Path(work) / "gh_results.json"))[0]
    except (OSError, ValueError, IndexError):
        return {"gh_config": None}
    return {"gh_config": a.get("decompiler_config"), "gh_decomp_time": a.get("decomp_time"),
            "gh_client_timeouts": a.get("client_timeouts"), "gh_meta": meta}


def label_map(raw, replaced):
    """{lowercased address match: label} if replaced is raw with each match swapped, else None."""
    parts, matches, rest, mapping = ADDRESS.split(raw), ADDRESS.findall(raw), replaced, {}
    if not rest.startswith(parts[0]):
        return None
    rest = rest[len(parts[0]):]
    for m, nxt in zip(matches, parts[1:]):
        i = rest.find(nxt) if nxt else len(rest)
        if i < 0:
            return None
        if mapping.setdefault(m.lower(), rest[:i]) != rest[:i]:
            return None
        rest = rest[i + len(nxt):]
    return mapping if rest == "" else None


def apply_labels(raw, labels):
    return ADDRESS.sub(lambda m: labels.get(m.group(0).lower(), "UnknownTarget"), raw)


class LookAheadModel:
    """The saved hybrid model: score(row) -> (xgboost, transformer, knn proba, knn prediction)."""

    def __init__(self, model_dir):
        d = Path(model_dir)
        self.xgb = pickle.load(open(d / "xgboost.pkl", "rb"))
        self.knn = pickle.load(open(d / "meta.pkl", "rb"))["KNN Classifier"]
        self.scaler = pickle.load(open(d / "scaler.pkl", "rb"))
        self.transformer = _la["TransformerModel"](
            saved_model_path=str(d / "transformer.keras"),
            saved_vectorize_layer_path=str(d / "transformer_vectorize_layer.keras"))

    def score(self, row):
        df = pd.DataFrame([row])[ALL_FEATURE_NAME]
        text = df["output_text_replaced"].to_numpy()
        x = _prep.featurePreprocess(df)
        x = pd.DataFrame(self.scaler.transform(x), columns=x.columns)
        xgb = float(self.xgb.predict_proba(x)[0][1])
        tr = float(self.transformer.evaluate2(text)[0])
        meta = pd.DataFrame({"xgboost_score": [xgb], "transformer_score": [tr]})
        return xgb, tr, float(self.knn.predict_proba(meta)[0][1]), int(self.knn.predict(meta)[0])


class LookAheadClassifier(BaseClassifier):
    name = "lookahead"

    def __init__(self, model, work, zero_public_check=False):
        self.model, self.work, self.zero_public_check = model, Path(work), zero_public_check
        self.sample, self.cache, self.log = None, {}, []

    def set_sample(self, sample):
        """sample: dict with address, block, row (stored features), labels."""
        self.sample, self.cache, self.log = sample, {}, []

    def row_for(self, hexcode, feats, text):
        row = dict(self.sample["row"])
        row.update(zip(GH_FEATURES, feats))
        row["contract_bytecodeLen"] = str(len(hexcode) + 2)   # stored as len("0x" + hex)
        # deployment input length grows by the hex characters the variant adds
        row["txDataLen"] = str(int(row["txDataLen"]) + len(hexcode) - len(self.sample["bytecode"]))
        row["output_text_replaced"] = apply_labels(text, self.sample["labels"])
        return row

    def predict(self, bytecode):
        h = normalize_hex(bytecode)
        if h in self.cache:
            return self.cache[h]
        s = self.sample
        feats, text, secs = extract(h, s["address"], s["block"], self.work, s["chain"])
        entry = {"bytes": len(h) // 2, "extract_secs": round(secs, 2), **gh_info(self.work)}
        if feats is None or text is None or secs > CLIENT_TIMEOUT:
            entry["status"] = "no_features" if feats is None or text is None else "over_client_timeout"
            result = (True, 1.0)
        elif self.zero_public_check and float(feats[0]) == 0 and len(h) // 2 > ZERO_PUBLIC_MIN_BYTES:
            entry["status"] = "zero_public_check"
            result = (True, 1.0)
        else:
            xgb, tr, p, pred = self.model.score(self.row_for(h, feats, text))
            entry.update(status="ok", xgboost=xgb, transformer=tr, knn_proba=p, knn_pred=pred)
            result = (pred == 1, p)
        self.log.append(entry)
        self.cache[h] = result
        return result
