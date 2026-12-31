# Ablation entry points

All entry points share the same CLI (`pmc/cli.py`) and the paper configuration
(`pmc/config.py`). Unless stated otherwise they run with 100 epochs (the ablation
budget used in Tables 3 and 4 of the paper), while the main comparison `main.py`
runs with 200 epochs.

## Map / Purify ablations (Table 3)

| Entry point | Encoding | Feature selection | Corresponds to |
|---|---|---|---|
| `mains/main_word2vec.py` | Word2Vec (CBOW) | CSFP | Model 3 / encoding ablation |
| `mains/main_word2vec_boruta_xgb.py` | Word2Vec (CBOW) | standard Boruta-XGBoost | Model 2 |
| `mains/main_boruta_xgb.py` | graph embedding | standard Boruta-XGBoost | Purify ablation |
| `mains/main_boruta_rf.py` | graph embedding | Boruta + RandomForest | Purify alternative |
| `mains/main_boruta_rf_orig.py` | graph embedding | Original BorutaPy (RF) | Purify alternative |
| `mains/main_no_selection.py` | graph embedding | no selection (all features) | Model 1 reference |
| `mains/main_simple_walk.py` | graph embedding | CSFP; simple weighted walk | Map-walk ablation |

## Coupling ablations (Table 4)

| Entry point | ODE-sLSTM | Topo-mLSTM | Corresponds to |
|---|---|---|---|
| `mains/main_ode_only.py` | on | off | ODE-sLSTM |
| `mains/main_topo_only.py` | off | on | Topo-mLSTM |
| `mains/main_no_coupling.py` | off | off | plain Transformer + xLSTM |

## Hyperparameter sensitivity (Table 5)

```bash
python scripts/run_sensitivity.py --dataset Production_Data --seed 42 --epochs 100
```

Each configuration varies one parameter at a time from the default setting
(lambda = 0.5, alpha = 0.001, beta = 0.3, k = 20, tau = 0.2/2.0, theta = 0.1,
selection strength 1.0).
