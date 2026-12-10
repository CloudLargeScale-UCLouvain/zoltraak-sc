"""
Classifier factory.
"""

from pathlib import Path

from classifiers.base import BaseClassifier


class Classifier:
    """Factory for creating classifier instances."""

    @staticmethod
    def create(name: str, **kwargs) -> BaseClassifier:
        """
        Create a classifier by name.

        Args:
            name: One of 'opcode_histogram', 'cnn_bytecode', 'eca_efficientnet', 'forta_ngram', 'gcn_cfg', 'gat_cfg'.

        Returns:
            BaseClassifier instance.
        """
        if name == "opcode_histogram":
            from classifiers.opcode_histogram.model import OpcodeHistogramClassifier
            return OpcodeHistogramClassifier(**kwargs)

        elif name == "cnn_bytecode":
            from classifiers.cnn_bytecode.model import BytecodeCNNClassifier
            return BytecodeCNNClassifier(**kwargs)

        elif name == "eca_efficientnet":
            from classifiers.eca_efficientnet.model import ECAEfficientNetClassifier
            return ECAEfficientNetClassifier(**kwargs)

        elif name == "forta_ngram":
            from classifiers.forta_ngram.model import FortaNgramClassifier
            return FortaNgramClassifier(**kwargs)

        elif name == "gcn_cfg":
            from classifiers.cfg_gnn.model import CfgGnnClassifier
            return CfgGnnClassifier(model_type="gcn", **kwargs)

        elif name == "gat_cfg":
            from classifiers.cfg_gnn.model import CfgGnnClassifier
            return CfgGnnClassifier(model_type="gat", **kwargs)

        else:
            raise ValueError(
                f"Unknown classifier: {name}. "
                f"Available: opcode_histogram, cnn_bytecode, eca_efficientnet, "
                f"forta_ngram, gcn_cfg, gat_cfg"
            )

    @staticmethod
    def create_from_dir(name: str, model_dir: str) -> BaseClassifier:
        """
        Create a classifier loaded from a specific directory.

        Used for adversarially-retrained models (C_adv) stored under
        a non-default path. Each classifier family has its own file-layout
        convention; this helper hides that detail from callers.

        Args:
            name: Classifier name (see ``create``).
            model_dir: Directory containing this classifier's saved files.

        Returns:
            BaseClassifier instance loaded from ``model_dir``.
        """
        model_dir = str(Path(model_dir))

        if name == "opcode_histogram":
            return Classifier.create(name, model_path=f"{model_dir}/rf_model.joblib")

        elif name in ("cnn_bytecode", "eca_efficientnet", "forta_ngram"):
            return Classifier.create(name, model_dir=model_dir)

        elif name in ("gcn_cfg", "gat_cfg"):
            return Classifier.create(name, model_path=f"{model_dir}/model.pt")

        else:
            raise ValueError(
                f"Unknown classifier: {name}. "
                f"Available: opcode_histogram, cnn_bytecode, eca_efficientnet, "
                f"forta_ngram, gcn_cfg, gat_cfg"
            )
