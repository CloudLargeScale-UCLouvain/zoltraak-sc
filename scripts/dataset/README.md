# Dataset audits (App. G)

Read-only checks on the shipped splits in `datasets/`. Run from the repository root.

| Script | Output |
|--------|--------|
| `analyze_metadata_distribution.py [--latex]` | Solidity metadata-format distribution per task and class (`tab:metadata-distribution`) |
| `analyze_size_distribution.py [--latex]` | bytecode size distribution per task and class (`tab:size-distribution`) |
| `size_ruler.py [--latex]`, `era_ruler.py` | how well bytecode length or compiler era alone separates the classes (`tab:size-ruler`) |
| `check_duplicates.py` | duplicates within files, train/test leakage, cross-task overlap, benign profile vs splits |
