from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mas_stock_agents.ml.config import TrainingConfig


def build_supervised_scores(
    train: pd.DataFrame,
    apply_frame: pd.DataFrame,
    feature_cols: list[str],
    cfg: TrainingConfig,
    enabled_methods: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    x_train = train[feature_cols]
    x_apply = apply_frame[feature_cols]
    out: dict[str, pd.DataFrame] = {}
    base = apply_frame[["date", "symbol"]].copy()
    horizon_models = []
    for horizon in [1, 5, 21]:
        horizon_models.append(
            (f"mh_ridge_{horizon}d", Ridge(alpha=cfg.ridge_alpha, random_state=cfg.random_state), f"target_return_{horizon}d")
        )
        horizon_models.append(
            (
                f"mh_elastic_net_{horizon}d",
                ElasticNet(
                    alpha=cfg.elastic_net_alpha,
                    l1_ratio=cfg.elastic_net_l1_ratio,
                    random_state=cfg.random_state,
                    max_iter=5000,
                ),
                f"target_return_{horizon}d",
            )
        )
    horizon_models.extend(
        [
            ("supervised_ridge", Ridge(alpha=cfg.ridge_alpha, random_state=cfg.random_state), "target_return_21d"),
            (
                "supervised_elastic_net",
                ElasticNet(
                    alpha=cfg.elastic_net_alpha,
                    l1_ratio=cfg.elastic_net_l1_ratio,
                    random_state=cfg.random_state,
                    max_iter=5000,
                ),
                "target_return_21d",
            ),
            (
                "hist_gradient_boosting",
                HistGradientBoostingRegressor(max_iter=cfg.tree_n_estimators, learning_rate=0.05, random_state=cfg.random_state),
                "target_return_21d",
            ),
            (
                "random_forest",
                RandomForestRegressor(
                    n_estimators=cfg.tree_n_estimators, max_depth=6, min_samples_leaf=8, random_state=cfg.random_state, n_jobs=1
                ),
                "target_return_21d",
            ),
            (
                "extra_trees",
                ExtraTreesRegressor(
                    n_estimators=cfg.tree_n_estimators, max_depth=6, min_samples_leaf=8, random_state=cfg.random_state, n_jobs=1
                ),
                "target_return_21d",
            ),
            (
                "supervised_mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    alpha=0.0001,
                    learning_rate_init=0.001,
                    max_iter=cfg.mlp_max_iter,
                    random_state=cfg.random_state,
                    early_stopping=True,
                ),
                "target_return_21d",
            ),
        ]
    )
    enabled = set(enabled_methods) if enabled_methods is not None else None
    for name, model, target_col in horizon_models:
        if enabled is not None and name not in enabled:
            continue
        if target_col not in train:
            continue
        y_train = train[target_col].to_numpy(dtype=float)
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        pipe.fit(x_train, y_train)
        pred = np.asarray(pipe.predict(x_apply), dtype=float)
        scored = base.copy()
        scored["score"] = pred
        out[name] = scored
    return out
