"""Train LookAhead's hybrid model exactly as evaluate_all.py does (fold 3, the paper's 4:1
time split) and save it for the attack.

evaluate_all.py is run unmodified: random is seeded first (as run_seeded.py does), then the
module is loaded without its __main__ block and its own class and data loader are called.
Saved: first-level XGBoost (after its retrain on the whole training set, as evaluated),
transformer + vectorizer, the four meta classifiers, the scaler refit on the same data,
the feature column order, and the test-set scores of every model.

usage (cwd = LookAhead's model_eval/): python train_save.py <seed> <out_dir> [split]
split = index into getCrossDataSet(), 0-3; default 3, the paper's.
"""
import json
import pickle
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

seed, out = int(sys.argv[1]), Path(sys.argv[2])
split = int(sys.argv[3]) if len(sys.argv) > 3 else 3
out.mkdir(parents=True, exist_ok=True)
random.seed(seed)
g = runpy.run_path("evaluate_all.py", run_name="la_eval")
ev = g["HybridModelEvaluator"](g["getCrossDataSet"]()[split])  # trains and prints Table 1 metrics

scaler = StandardScaler().fit(ev.train_X_formatted)
assert np.allclose(scaler.transform(ev.test_X_formatted), ev.test_X_stardard.to_numpy())

with open(out / "xgboost.pkl", "wb") as f:
    pickle.dump(ev.firstLevelXgboost, f)
with open(out / "meta.pkl", "wb") as f:
    pickle.dump(ev.secondLevelClassifiers, f)
with open(out / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
ev.firstLevelTransformer.saveModel(model_path=str(out / "transformer.keras"),
                                   vectorize_layer_path=str(out / "transformer_vectorize_layer.keras"))
json.dump({"seed": seed, "split": split, "random_number": g["random_number"],
           "columns": list(ev.train_X_formatted.columns)}, open(out / "info.json", "w"), indent=1)

# test-set scores, and a check that the reloaded transformer gives the same scores
test_text = ev.test_dataset["output_text_replaced"].to_numpy()
xgb = ev.firstLevelXgboost.predict_proba(ev.test_X_stardard)[:, 1]
tr = np.array(ev.firstLevelTransformer.evaluate2(test_text))
X2 = pd.DataFrame({"xgboost_score": xgb, "transformer_score": tr})
scores = pd.DataFrame({"contract_address": ev.test_dataset["contract_address"],
                       "tag": ev.test_dataset["tag"], "xgboost": xgb, "transformer": tr})
for name, clf in ev.secondLevelClassifiers.items():
    scores[name] = clf.predict(X2)
scores["knn_proba"] = ev.secondLevelClassifiers["KNN Classifier"].predict_proba(X2)[:, 1]
scores.to_csv(out / "test_scores.csv", index=False)

reloaded = g["TransformerModel"](saved_model_path=str(out / "transformer.keras"),
                                 saved_vectorize_layer_path=str(out / "transformer_vectorize_layer.keras"))
tr2 = np.array(reloaded.evaluate2(test_text))
print("reloaded transformer max abs diff on test set:", float(np.abs(tr - tr2).max()))
print("test attacks flagged by KNN:", int(((scores.tag == 1) & (scores["KNN Classifier"] == 1)).sum()),
      "of", int((scores.tag == 1).sum()))
