# -*- coding: utf-8 -*-
"""Configuration and dataset metadata for the PMC-xLSTM paper pipeline."""
from dataclasses import dataclass

PAPER_DATASETS = [
    "Production_Data", "BPIC2012", "BPIC2015_1", "BPIC2015_2",
    "BPIC2015_3", "BPIC2015_4", "BPIC2015_5", "SC",
]

# 1-based indices of categorical attributes (after the three id/time columns)
DEFAULT_ATTRIBUTES = {
    "Production_Data": list(range(3, 13)),
    "BPIC2012": [3, 5],
    "BPIC2015_1": list(range(3, 19)),
    "BPIC2015_2": list(range(3, 19)),
    "BPIC2015_3": list(range(3, 19)),
    "BPIC2015_4": list(range(3, 19)),
    "BPIC2015_5": list(range(3, 19)),
    "SC": list(range(3, 32)),
}


@dataclass
class PaperConfig:
    """Configuration of one PMC-xLSTM run (defaults = paper values, Section 4.1)."""

    dataset: str
    seed: int = 42
    epochs: int = 200

    # optimisation (Section 4.1)
    batch_size: int = 64
    hidden_size: int = 128
    num_layers: int = 1
    lr: float = 0.001
    patience: int = 25

    # structure of OT-xLSTM
    use_ode_gate: bool = True
    use_topology_memory: bool = True
    embed_dim: int = 0            # 0 = automatic (16 for Production/BPIC2012, 32 otherwise)

    # Purify layer (Section 3.2 / 4.1)
    feature_selection: str = "cfs"   # cfs | boruta_xgb | boruta_rf | boruta_rf_orig | none
    alpha: float = 0.001
    max_iter: int = 15
    lam: float = 0.5
    selection_strength: float = 1.0

    # Map layer (Section 3.3 / 4.1)
    encoding: str = "graph"          # graph | word2vec
    walk_method: str = "wse_arw"
    walk_length: int = 20
    beta: float = 0.3
    tau_low: float = 0.2
    tau_high: float = 2.0
    theta: float = 0.1

    # evaluation protocol (Section 4.3)
    split_protocol: str = "paper712"   # paper712 | legacy
    attribute_indices: object = None

    # I/O
    data_dir: str = None
    output_dir: str = "./outputs"
    model_dir: str = "./models"
    save_model: bool = True
    device: str = "auto"
