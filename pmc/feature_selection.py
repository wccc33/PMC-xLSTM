# -*- coding: utf-8 -*-
"""Registry of feature-selection strategies (Paper ablation variants).

Methods
-------
cfs           : CSFP (Boruta-XGBoost with the fused gain/SHAP-interaction score)
boruta_xgb    : standard Boruta-XGBoost without the SHAP fusion (lam=None)
boruta_rf     : Boruta with a Random Forest base model
boruta_rf_orig: original BorutaPy implementation (random forest)
none          : keep all candidate features
"""
from .purification import (
    BorutaWithXGBoost,
    BorutaWithRF,
    borutawithrf,
    NoFeatureSelection,
)

SELECTION_METHODS = ["cfs", "boruta_xgb", "boruta_rf", "boruta_rf_orig", "none"]


def select_features(method, DR, cfg, attribute):
    """Run the requested feature-selection strategy and return FR = [score, names, indices]."""
    cat_ids = [attribute[i] - 3 for i in range(len(attribute))]
    if cfg.dataset in ("BPIC2012", "hd"):
        data_args = (DR.TrainT, DR.Val, DR.Train, DR.Test)
    else:
        data_args = (DR.Train, DR.Train, DR.Train, DR.Test)

    method = (method or "cfs").lower()
    if method == "cfs":
        return BorutaWithXGBoost(
            *data_args, DR.header, cat_ids,
            alpha=cfg.alpha, max_iter=cfg.max_iter,
            feature_selection_strength=cfg.selection_strength, lam=cfg.lam,
        )
    if method == "boruta_xgb":
        # standard Boruta-XGBoost: one importance measure (no SHAP fusion)
        return BorutaWithXGBoost(
            *data_args, DR.header, cat_ids,
            alpha=cfg.alpha, max_iter=cfg.max_iter,
            feature_selection_strength=1.0, lam=None,
        )
    if method == "boruta_rf":
        return BorutaWithRF(*data_args, DR.header, cat_ids)
    if method == "boruta_rf_orig":
        return borutawithrf(
            *data_args, DR.header, cat_ids,
            alpha=cfg.alpha, max_iter=cfg.max_iter,
            feature_selection_strength=cfg.selection_strength,
        )
    if method == "none":
        return NoFeatureSelection(*data_args, DR.header, cat_ids)
    raise ValueError(f"Unknown feature selection method: {method}")
