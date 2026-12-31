# -*- coding: utf-8 -*-
"""Shared command-line interface for the main and ablation entry points."""
import argparse
import os

from .config import PaperConfig, PAPER_DATASETS
from .pipeline import run_experiment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _field_default(name, defaults):
    if defaults and name in defaults:
        return defaults[name]
    return PaperConfig.__dataclass_fields__[name].default


def build_parser(defaults=None, description=None):
    d = defaults or {}
    p = argparse.ArgumentParser(
        description=description or "PMC-xLSTM: time-structure coupled framework for remaining-time prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", nargs="+", default=d.get("dataset", ["Production_Data"]),
                   choices=PAPER_DATASETS, help="event log(s) to run")
    p.add_argument("--seed", "--seeds", dest="seeds", nargs="+", type=int,
                   default=d.get("seeds", [d.get("seed", 42)]), help="random seed(s)")
    p.add_argument("--data-dir", default=d.get("data_dir") or os.path.join(ROOT, "datasets"),
                   help="directory containing <dataset>.csv")
    p.add_argument("--output-dir", default=d.get("output_dir") or os.path.join(ROOT, "outputs"),
                   help="directory for prediction CSV files and summary.csv")
    p.add_argument("--model-dir", default=d.get("model_dir") or os.path.join(ROOT, "models"),
                   help="directory for saved model weights")
    p.add_argument("--device", default=d.get("device", "auto"), help="auto | cpu | cuda:0")
    p.add_argument("--no-save-model", action="store_true", default=d.get("save_model") is False,
                   help="do not save model weights")

    p.add_argument("--epochs", type=int, default=_field_default("epochs", d))
    p.add_argument("--batch-size", type=int, default=_field_default("batch_size", d))
    p.add_argument("--hidden-size", type=int, default=_field_default("hidden_size", d))
    p.add_argument("--lr", type=float, default=_field_default("lr", d))
    p.add_argument("--patience", type=int, default=_field_default("patience", d))
    p.add_argument("--embed-dim", type=int, default=_field_default("embed_dim", d),
                   help="embedding dimension (0 = automatic: 16 for Production/BPIC2012, 32 otherwise)")

    p.add_argument("--feature-selection", default=_field_default("feature_selection", d),
                   choices=["cfs", "boruta_xgb", "boruta_rf", "boruta_rf_orig", "none"],
                   help="Purify layer strategy")
    p.add_argument("--encoding", default=_field_default("encoding", d),
                   choices=["graph", "word2vec"], help="activity encoding method")
    p.add_argument("--alpha", type=float, default=_field_default("alpha", d),
                   help="Boruta significance level")
    p.add_argument("--max-iter", type=int, default=_field_default("max_iter", d),
                   help="maximum Boruta iterations")
    p.add_argument("--lam", type=float, default=_field_default("lam", d),
                   help="fusion weight of Eq. (2)")
    p.add_argument("--selection-strength", type=float, default=_field_default("selection_strength", d),
                   help="ranked truncation ratio; 1.0 keeps all confirmed features")
    p.add_argument("--beta", type=float, default=_field_default("beta", d),
                   help="reverse edge weight ratio")
    p.add_argument("--theta", type=float, default=_field_default("theta", d),
                   help="feature-feature edge threshold")
    p.add_argument("--tau-low", type=float, default=_field_default("tau_low", d))
    p.add_argument("--tau-high", type=float, default=_field_default("tau_high", d))
    p.add_argument("--walk-length", type=int, default=_field_default("walk_length", d))
    p.add_argument("--walk-method", default=_field_default("walk_method", d),
                   choices=["wse_arw", "simple"], help="random-walk strategy")

    p.add_argument("--ode-gate", dest="use_ode_gate", action="store_true",
                   default=_field_default("use_ode_gate", d), help="enable ODE-sLSTM")
    p.add_argument("--no-ode-gate", dest="use_ode_gate", action="store_false",
                   help="disable ODE-sLSTM")
    p.add_argument("--topology-memory", dest="use_topology_memory", action="store_true",
                   default=_field_default("use_topology_memory", d), help="enable Topo-mLSTM")
    p.add_argument("--no-topology-memory", dest="use_topology_memory", action="store_false",
                   help="disable Topo-mLSTM")
    p.add_argument("--split-protocol", default=_field_default("split_protocol", d),
                   choices=["paper712", "legacy"],
                   help="paper712: chronological case-level 70/10/20; legacy: original 5-block split")
    return p


def main(defaults=None, description=None, argv=None):
    args = build_parser(defaults=defaults, description=description).parse_args(argv)
    configs = []
    for ds in args.dataset:
        for seed in args.seeds:
            configs.append(PaperConfig(
                dataset=ds,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                hidden_size=args.hidden_size,
                lr=args.lr,
                patience=args.patience,
                embed_dim=args.embed_dim,
                feature_selection=args.feature_selection,
                encoding=args.encoding,
                alpha=args.alpha,
                max_iter=args.max_iter,
                lam=args.lam,
                selection_strength=args.selection_strength,
                beta=args.beta,
                theta=args.theta,
                tau_low=args.tau_low,
                tau_high=args.tau_high,
                walk_length=args.walk_length,
                walk_method=args.walk_method,
                use_ode_gate=args.use_ode_gate,
                use_topology_memory=args.use_topology_memory,
                split_protocol=args.split_protocol,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                model_dir=args.model_dir,
                save_model=not args.no_save_model,
                device=args.device,
            ))

    results = []
    for cfg in configs:
        print("=" * 80)
        print(f"Run: dataset={cfg.dataset} seed={cfg.seed} "
              f"fs={cfg.feature_selection} enc={cfg.encoding} walk={cfg.walk_method} "
              f"ode={cfg.use_ode_gate} topo={cfg.use_topology_memory}")
        print("=" * 80)
        try:
            results.append(run_experiment(cfg))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[FAILED] {cfg.dataset} seed={cfg.seed}: {e}", flush=True)

    print("\n===== Summary =====")
    for r in results:
        print(f"{r['dataset']:<15} seed={r['seed']:<5} test MAE = {r['test_mae']:.4f} days "
              f"(best epoch {r['best_epoch']})")
    return 0
