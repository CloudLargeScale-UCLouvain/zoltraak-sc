"""
Dataset registry — maps dataset directory names to file paths and model kwargs.

All 5 datasets follow the same naming convention:
  datasets/<dataset_dir>/train_malicious_<shortname>.txt
  datasets/<dataset_dir>/train_benign_<shortname>.txt
  datasets/<dataset_dir>/test_malicious_<shortname>.txt
  datasets/<dataset_dir>/test_benign_<shortname>.txt
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# Benign sets of the four tasks other than Phishing 1 are matched on compiler era.
DATASETS = {
    "phishing1_PhishingHook": "phishing1",
    "phishing2_sizematched": "phishing2",
    "rug_pull": "rugpull",
    "ponzi": "ponzi",
    "honeypots_matched": "honeypots",
}

ALL_CLASSIFIERS = [
    "opcode_histogram", "forta_ngram", "cnn_bytecode",
    "eca_efficientnet", "gcn_cfg", "gat_cfg",
]


def dataset_paths(dataset_name: str) -> dict:
    """Return the 4 train/test file paths for a dataset."""
    short = DATASETS[dataset_name]
    base = PROJECT_ROOT / "datasets" / dataset_name
    return {
        "train_benign": str(base / f"train_benign_{short}.txt"),
        "train_malicious": str(base / f"train_malicious_{short}.txt"),
        "test_benign": str(base / f"test_benign_{short}.txt"),
        "test_malicious": str(base / f"test_malicious_{short}.txt"),
    }


def model_dir_for(classifier_name: str, dataset_name: str) -> Path:
    """Return the model directory for a classifier within a dataset."""
    return PROJECT_ROOT / "models" / dataset_name / classifier_name


def model_kwargs_for(classifier_name: str, dataset_name: str) -> dict:
    """Return kwargs to pass to Classifier.create() for a dataset-scoped model."""
    base = model_dir_for(classifier_name, dataset_name)
    if classifier_name == "opcode_histogram":
        return {"model_path": str(base / "rf_model.joblib")}
    elif classifier_name in ("gcn_cfg", "gat_cfg"):
        return {"model_path": str(base / "model.pt")}
    else:
        return {"model_dir": str(base)}
