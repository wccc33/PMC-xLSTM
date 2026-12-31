# PMC-xLSTM

Reference implementation of the paper

> **PMC-xLSTM: A Time-Structure Coupled Framework for Remaining Time Prediction in Business Processes**

The method has three cascaded layers:

1. **Purify (CSFP)** - constrained-permutation shadow feature purification. A Boruta-XGBoost selector ranks real features against shadow features with a fused importance `lambda * Gain + (1 - lambda) * SHAP interaction` (Eq. 2) and retains the confirmed features.
2. **Map** - a bidirectional weighted heterogeneous graph over activities and selected features; adaptive-temperature random walks driven by neighbourhood structural entropy (`wse_arw`) produce activity graph embeddings.
3. **Coupling (OT-xLSTM)** - ODE-sLSTM models the inter-event interval `Delta t` (days) as a closed-form linear-ODE decay; Topo-mLSTM injects a topology gate into the mLSTM matrix-memory update; a Transformer encoder and regression head produce the remaining time in days.

## Repository layout

```
PMC/
├── main.py                      # entry point: full paper model
├── mains/                       # entry points for ablations / alternative settings
│   ├── main_word2vec.py
│   ├── main_simple_walk.py
│   ├── main_boruta_xgb.py
│   ├── main_boruta_rf.py
│   ├── main_boruta_rf_orig.py
│   ├── main_no_selection.py
│   ├── main_word2vec_boruta_xgb.py
│   ├── main_ode_only.py
│   ├── main_topo_only.py
│   └── main_no_coupling.py
├── pmc/
│   ├── __init__.py
│   ├── cli.py                   # shared command-line interface
│   ├── config.py                # PaperConfig and dataset metadata
│   ├── records.py               # DataRecord container
│   ├── log_convert.py           # event-log parsing and feature construction
│   ├── split.py                 # 7:1:2 chronological split (+ legacy split)
│   ├── batching.py              # prefix construction and batch collation
│   ├── purification.py          # Boruta-XGBoost, Boruta-RF, fused importance
│   ├── feature_selection.py     # strategy registry (cfs / boruta_xgb / ...)
│   ├── graph_embedding.py       # Map layer: heterogeneous graph + walks
│   ├── word2vec_encoding.py     # CBOW activity encoder (encoding ablation)
│   ├── model.py                 # Coupling layer: OT-xLSTM
│   └── pipeline.py              # end-to-end training and evaluation
├── scripts/
│   └── run_sensitivity.py       # Table 5 hyperparameter sensitivity analysis
├── tests/
│   ├── test_split.py            # unit tests for the 70/10/20 split
│   └── test_config.py           # unit tests for configuration / CLI defaults
├── docs/
│   ├── ABLATIONS.md             # ablation entry points and flags
│   └── PROTOCOL.md              # split, training and layer details
├── datasets/                    # eight public event logs (CSV)
├── requirements.txt
├── outputs/                     # created on first run
└── models/                      # created on first run
```

## Installation

```bash
pip install -r requirements.txt
# install PyTorch for your CUDA version, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu118
```

Tested with Python 3.8 and PyTorch on a single GPU; it also runs on CPU.

## Data

`datasets/` contains the eight event logs used in the paper (public 4TU.ResearchData logs):

`Production_Data`, `BPIC2012`, `BPIC2015_1`, `BPIC2015_2`, `BPIC2015_3`, `BPIC2015_4`, `BPIC2015_5`, and `SC` (Sepsis Cases).

Each CSV has the three leading columns (case id, start timestamp, complete timestamp) followed by the activity/attribute columns used by the paper.

## Usage

Full paper model:

```bash
python main.py --dataset Production_Data --seed 42
python main.py --dataset Production_Data --seed 42 7 2024 11 2025
python main.py --dataset Production_Data BPIC2012 BPIC2015_1 BPIC2015_2 \
               BPIC2015_3 BPIC2015_4 BPIC2015_5 SC --seed 42
```

Ablation variants (see `docs/ABLATIONS.md` for the complete list):

```bash
python mains/main_word2vec.py --dataset Production_Data
python mains/main_simple_walk.py --dataset Production_Data
python mains/main_boruta_xgb.py --dataset Production_Data
python mains/main_no_selection.py --dataset Production_Data
python mains/main_ode_only.py --dataset Production_Data
```

Hyperparameter sensitivity (Table 5):

```bash
python scripts/run_sensitivity.py --dataset Production_Data --seed 42 --epochs 100
```

Unit tests:

```bash
python -m unittest discover -s tests -v
```

### Evaluation protocol

* **Split** (Section 4.3): cases are sorted by the timestamp of their first event and split 70%/10%/20% into training, validation and test sets at case level; all prefixes of a case stay in one split.
* **Selection**: up to 200 training epochs for the main comparison (Tables 2 and 6); the ablation and sensitivity analyses in Tables 3-5 use 100 epochs. The epoch with the lowest validation MAE is kept (early-stopping patience 25).
* **Test**: every prefix of every test case is evaluated; MAE is reported in days with no truncation.
* **Seeds**: Table 2 of the paper reports the mean +/- standard deviation over five independent random seeds (the runs in this repository use 42, 7, 2024, 11 and 2025).

> Note: `--split-protocol legacy` reproduces the earlier internal 5-block split used during development and is not used for any number in the paper.

### Default hyperparameters (Section 4.1)

| Group | Setting |
|---|---|
| Optimisation | AdamW, lr 0.001 (OneCycleLR, max lr 3x), weight decay 1e-4, batch 64, hidden 128, max 200 epochs (100 for ablations and sensitivity), patience 25 |
| OT-xLSTM | layers `s -> m`, Transformer encoder 1 layer, ODE gate on, topology memory on |
| Purify | CSFP; lambda = 0.5, alpha = 0.001, max_iter = 15, selection strength 1.0 (no truncation); alternatives: standard Boruta-XGBoost, Boruta-RF, no selection |
| Map | `wse_arw`, walk length k = 20, beta = 0.3, tau_low = 0.2, tau_high = 2.0, theta = 0.1; alternatives: simple walk, Word2Vec encoding |

All values can be changed from the command line (`python main.py --help`).

### Outputs

* `outputs/<dataset>_predictions_s<seed>.csv` - prefix-level predictions (`CaseID, Prefix_Length, True_Time, Pred_Time`)
* `outputs/summary.csv` - one row per run: dataset, seed, test MAE (days), MSE, best epoch, training time, hyperparameters
* `outputs/<dataset>_s<seed>.json` - run metadata
* `models/<dataset>_pmc_xlstm_s<seed>.pth` - best validation model weights
