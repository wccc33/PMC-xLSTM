# -*- coding: utf-8 -*-
"""End-to-end training and evaluation pipeline for PMC-xLSTM."""
import csv
import json
import os
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .config import PaperConfig, DEFAULT_ATTRIBUTES
from .records import DataRecord
from .log_convert import LogC
from .split import DiviData, split_cases_chronological
from .batching import cutPrefixBy, changeLen, NoFill
from .feature_selection import select_features
from .graph_embedding import generate_activity_embeddings
from .word2vec_encoding import word2vec as word2vec_encode
from .model import LSTMNewTwo


def set_seed(seed: int):
    import random as _random
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    _random.seed(seed)


def _apply_runtime_env(cfg: PaperConfig):
    """Set the values read by helper modules (early stopping, checkpointing, graph thresholds)."""
    os.environ["EARLY_STOP_PATIENCE"] = str(cfg.patience)
    os.environ["NO_SELECT"] = "0"
    os.environ.pop("CKPT_PATH", None)
    os.environ.pop("STOP_FILE", None)
    os.environ["AE_BACKWARD_RATIO"] = str(cfg.beta)
    os.environ["AE_THETA"] = str(cfg.theta)
    os.environ["AE_TAU_LOW"] = str(cfg.tau_low)
    os.environ["AE_TAU_HIGH"] = str(cfg.tau_high)


def _prepare_data(cfg: PaperConfig):
    """Steps 1-4: log conversion, case split, CSFP feature selection."""
    attribute = list(cfg.attribute_indices) if cfg.attribute_indices is not None \
        else list(DEFAULT_ATTRIBUTES[cfg.dataset])

    DR = DataRecord()

    print("1. Converting event log attributes...")
    DR.Convert, DR.header, DR.ConvertReflact, maxA, maxR = LogC(
        cfg.dataset, attribute, data_dir=cfg.data_dir)

    print("2. Assigning feature categories and splitting cases...")
    DR.State = [0]
    for i in range(4, len(DR.Convert[0]) - 9):
        DR.State.append(1 if i in attribute else 3)
    for _ in range(6):
        DR.State.append(3)

    if cfg.split_protocol == "paper712":
        DR.Train, DR.Val, DR.Test, DR.AllData = split_cases_chronological(DR.Convert, DR.State)
        DR.TrainT = DR.Train
        print(f"   - 7:1:2 chronological case split: "
              f"{len(DR.Train)}/{len(DR.Val)}/{len(DR.Test)} traces")
    elif cfg.split_protocol == "legacy":
        DR.Train, DR.Test, DR.AllData = DiviData(DR.Convert, DR.State)
        DR.TrainT, DR.Val = train_test_split(DR.Train, test_size=0.2, random_state=20)
        print(f"   - legacy 5-block split: "
              f"{len(DR.TrainT)}/{len(DR.Val)}/{len(DR.Test)} traces")
    else:
        raise ValueError("split_protocol must be 'paper712' or 'legacy'")

    original = {k: getattr(DR, k).copy() for k in ("Train", "Test", "AllData", "TrainT", "Val")}

    print(f"3. Performing feature selection (method={cfg.feature_selection})...")
    FR = select_features(cfg.feature_selection, DR, cfg, attribute)
    if len(FR) < 3 or len(FR[2]) == 0:
        raise RuntimeError(f"CSFP selected no features for {cfg.dataset}: {FR}")
    print(f"   - selected {len(FR[2])} of {len(DR.header) - 3} candidate features: {FR[1]}")

    for k, v in original.items():
        setattr(DR, k, v)
    return DR, FR, attribute


def _build_graph_embedding(DR, FR, cfg: PaperConfig, device):
    """Step 5: activity sequences -> heterogeneous graph -> wse_arw walks -> EmbA."""
    DR.Train_XA, DR.Train_YA = cutPrefixBy(DR.Train, [0], label=-3, batchSize=20, LEN=3)

    if cfg.embed_dim and cfg.embed_dim > 0:
        ed = int(cfg.embed_dim)
    else:
        ed = 16 if cfg.dataset in ("Production_Data", "BPIC2012", "hd") else 32

    vocab = DR.ConvertReflact[0]
    activity_sequences = []
    for batch in DR.Train_XA:
        for trace in batch:
            seq = []
            for item in trace:
                aid = item[0]
                if isinstance(aid, torch.Tensor):
                    aid = aid.item()
                seq.append(aid)
            activity_sequences.append(seq)

    # activity -> mean value of each selected feature over its events
    feature_data = {}
    items = vocab.items() if isinstance(vocab, dict) else enumerate(vocab)
    for activity_id, activity_name in items:
        fv = []
        for feat_idx in FR[2]:
            vals = [record[feat_idx] for record in DR.Convert if record[0] == activity_id]
            fv.append(float(np.mean(vals)) if vals else 0.0)
        if not fv:
            fv = [0.0] * len(FR[2])
        feature_data[activity_name] = np.asarray(fv)

    EmbA = generate_activity_embeddings(
        activity_sequences,
        vocab,
        embed_dim=ed,
        method="graph",
        device=device,
        feature_data=feature_data,
        feature_names=FR[1],
        feature_indices=FR[2],
        walk_method=cfg.walk_method,
        walk_length=cfg.walk_length,
    )
    return EmbA


def _inject_graph_embedding(DR, EmbA):
    """Append the graph embedding of the current activity to each event row.

    Input x becomes [selected attribute columns | activity graph embedding].
    Returns (n_attr_all, emb_dim).
    """
    n_attr_all = len(DR.header) - 3
    E = EmbA.detach().cpu().numpy() if hasattr(EmbA, "detach") else np.asarray(EmbA)
    emb_dim = int(E.shape[1])
    n_voc = int(E.shape[0])

    def aug(records):
        out = []
        for trace in records:
            nt = []
            for ev in trace:
                aid = int(round(float(ev[0])))
                row = [float(v) for v in E[aid]] if 0 <= aid < n_voc else [0.0] * emb_dim
                nt.append(list(ev[:n_attr_all]) + row + list(ev[n_attr_all:]))
            out.append(nt)
        return out

    for att in ("Train", "TrainT", "Val", "Test", "AllData"):
        recs = getattr(DR, att, None)
        if recs:
            setattr(DR, att, aug(recs))
    return n_attr_all, emb_dim


def _build_embeddings(DR, FR, cfg: PaperConfig, device):
    """Build activity embeddings with the selected encoding method."""
    method = (cfg.encoding or "graph").lower()
    if method == "graph":
        return _build_graph_embedding(DR, FR, cfg, device)
    if method == "word2vec":
        DR.Train_XA, DR.Train_YA = cutPrefixBy(DR.Train, [0], label=-3, batchSize=20, LEN=3)
        if cfg.embed_dim and cfg.embed_dim > 0:
            ed = int(cfg.embed_dim)
        else:
            ed = 16 if cfg.dataset in ("Production_Data", "BPIC2012", "hd") else 32
        EmbA, _acc = word2vec_encode(
            DR.Train_XA, DR.Train_YA, DR.ConvertReflact, ed,
            device=device, walk_method=cfg.walk_method,
        )
        return EmbA
    raise ValueError(f"Unknown encoding method: {method}")


def _train_and_evaluate(DR, FR, cfg: PaperConfig, device):
    """Steps 6-11: graph embedding, batching, OT-xLSTM training and all-prefix test evaluation."""
    EmbA = _build_embeddings(DR, FR, cfg, device)

    selected = [int(i) for i in FR[2]]
    n_attr_all, emb_dim = _inject_graph_embedding(DR, EmbA)
    graph_cols = list(range(n_attr_all, n_attr_all + emb_dim))
    feature = selected + graph_cols
    attr_dim = len(selected)

    # Inter-event interval in days: column "duration" of DR.header.
    # Rows are indexed by DR.header (the three id/time columns were removed by the split).
    time_index = list(DR.header).index("duration")
    print(f"[prep] input_size={len(feature)} = attributes {attr_dim} + graph embedding {emb_dim}; "
          f"duration column index={time_index}")

    DR.Test_X, DR.Test_Y, DR.Test_DT = changeLen(DR.Test, feature, -1, 1, time_index=time_index)
    DR.Val_X, DR.Val_Y, DR.Val_DT = changeLen(DR.Val, feature, -1, 1, time_index=time_index)
    DR.TrainT_batch = NoFill(DR.TrainT, feature, -1, cfg.batch_size, time_index=time_index)

    def _to_dev(seq):
        return [torch.tensor(a, dtype=torch.float).to(device) for a in seq]

    DR.Test_X, DR.Test_Y, DR.Test_DT = _to_dev(DR.Test_X), _to_dev(DR.Test_Y), _to_dev(DR.Test_DT)
    DR.Val_X, DR.Val_Y, DR.Val_DT = _to_dev(DR.Val_X), _to_dev(DR.Val_Y), _to_dev(DR.Val_DT)

    print(f"[train] epochs={cfg.epochs}, batch={cfg.batch_size}, hidden={cfg.hidden_size}, "
          f"lr={cfg.lr}, patience={cfg.patience}")
    t0 = time.time()
    MR = LSTMNewTwo(
        DR.TrainT_batch,
        DR.Test_X,
        DR.Test_Y,
        cfg.epochs,
        type=2,
        input_size=len(feature),
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        xlstm_layers=["s", "m"],
        method="pmc_xlstm",
        data=None,
        display=1,
        device=device,
        lr=cfg.lr,
        use_ode_gate=cfg.use_ode_gate,
        use_topology_memory=cfg.use_topology_memory,
        Val_X=DR.Val_X,
        Val_Y=DR.Val_Y,
        Val_DT=DR.Val_DT,
        Test_DT=DR.Test_DT,
        attr_dim=attr_dim,
    )
    train_sec = time.time() - t0
    return {
        "test_mae": float(MR[0][0]),
        "test_mse": float(MR[0][1]) if len(MR[0]) > 1 else float("nan"),
        "best_epoch": int(MR[2]) if len(MR) > 2 else -1,
        "train_sec": train_sec,
        "predictions": MR[6] if len(MR) > 6 else [],
        "model": MR[1],
    }


def _write_outputs(cfg: PaperConfig, freq, result):
    os.makedirs(cfg.output_dir, exist_ok=True)
    out_csv = os.path.join(cfg.output_dir, f"{cfg.dataset}_predictions_s{cfg.seed}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["CaseID", "Prefix_Length", "True_Time", "Pred_Time"])
        writer.writeheader()
        for i, p in enumerate(result["predictions"]):
            writer.writerow({
                "CaseID": i,
                "Prefix_Length": p.get("prefix_length", 0),
                "True_Time": p.get("true_time", 0.0),
                "Pred_Time": p.get("pred_time", 0.0),
            })

    summary_path = os.path.join(cfg.output_dir, "summary.csv")
    new_file = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["Dataset", "Seed", "Test_MAE_Days", "Test_MSE", "BestEpoch",
                             "TrainSec", "Epochs", "HiddenSize", "BatchSize", "LR",
                             "Alpha", "Lambda", "Strength", "Beta", "WalkLength", "TauLow",
                             "TauHigh", "Theta", "SplitProtocol"])
        writer.writerow([
            cfg.dataset, cfg.seed, f"{result['test_mae']:.6f}", f"{result['test_mse']:.6f}",
            result["best_epoch"], f"{result['train_sec']:.1f}", cfg.epochs,
            cfg.hidden_size, cfg.batch_size, cfg.lr, cfg.alpha, cfg.lam,
            cfg.selection_strength, cfg.beta, cfg.walk_length, cfg.tau_low,
            cfg.tau_high, cfg.theta, cfg.split_protocol,
        ])

    meta = {
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "test_mae_days": result["test_mae"],
        "best_epoch": result["best_epoch"],
        "train_sec": result["train_sec"],
        "features": list(map(int, freq.get("selected", []))) if isinstance(freq, dict) else [],
        "split_protocol": cfg.split_protocol,
    }
    with open(os.path.join(cfg.output_dir, f"{cfg.dataset}_s{cfg.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if cfg.save_model and result.get("model") is not None:
        os.makedirs(cfg.model_dir, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in result["model"].state_dict().items()}
        torch.save(state, os.path.join(cfg.model_dir, f"{cfg.dataset}_pmc_xlstm_s{cfg.seed}.pth"))
    return out_csv


def run_experiment(cfg: PaperConfig, verbose: bool = True):
    """Run one PMC-xLSTM training/evaluation experiment and return a result record."""
    set_seed(cfg.seed)
    _apply_runtime_env(cfg)

    if cfg.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    if verbose:
        print(f"Dataset={cfg.dataset} seed={cfg.seed} device={device}")

    DR, FR, attribute = _prepare_data(cfg)
    result = _train_and_evaluate(DR, FR, cfg, device)
    out_csv = _write_outputs(cfg, {"selected": FR[2]}, result)
    if verbose:
        print(f"[done] {cfg.dataset} seed={cfg.seed} TEST MAE = {result['test_mae']:.4f} days, "
              f"best epoch = {result['best_epoch']}, time = {result['train_sec']:.1f}s")
        print(f"[done] predictions -> {out_csv}")
    return {
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "test_mae": result["test_mae"],
        "test_mse": result["test_mse"],
        "best_epoch": result["best_epoch"],
        "train_sec": result["train_sec"],
        "predictions_csv": out_csv,
    }
