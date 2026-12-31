# Evaluation protocol and implementation notes

## Split (Section 4.3)

Cases are sorted by the timestamp of their first event and divided into
training / validation / test sets with a 70% / 10% / 20% case-level split. All
prefixes of a case belong to a single split (no prefix leakage). The paper
protocol is the default (`--split-protocol paper712`); `legacy` is kept only
for internal reproducibility.

## Training and selection

* Optimiser: AdamW, initial learning rate 0.001, OneCycleLR (max lr 3x),
  weight decay 1e-4.
* Batch size 64, hidden dimension 128, one Transformer layer, xLSTM layers
  `s -> m`.
* Maximum 200 training epochs for the main comparison (Tables 2 and 6);
  100 epochs for the ablations (Tables 3 and 4) and sensitivity analysis
  (Table 5).
* The validation MAE is monitored every epoch; early-stopping patience is 25
  epochs and the best validation epoch is retained.

## Evaluation

Every prefix of every test case is evaluated; remaining time is measured in
days as the time between the last event of the prefix and the end of the case.
MAE is the arithmetic mean over all prefix samples.

## Layers

* **Purify** (`pmc/purification.py`, `pmc/feature_selection.py`): constrained
  permutation (`CSFP`), fused gain/SHAP-interaction importance with
  lambda = 0.5, Boruta significance alpha = 0.001, selection strength 1.0 (no
  ranked truncation).
* **Map** (`pmc/graph_embedding.py`, `pmc/word2vec_encoding.py`): heterogeneous
  weighted graph, `wse_arw` adaptive walk, k = 20, beta = 0.3,
  tau_low/tau_high = 0.2/2.0, theta = 0.1; embedding dimension 16 for
  Production and BPIC2012, 32 otherwise.
* **Coupling** (`pmc/model.py`): ODE-sLSTM and Topo-mLSTM (`OT-xLSTM`) with
  ODE gate and topology memory enabled by default.
