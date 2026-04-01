from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from run_experiments import (
    _adult_income,
    _bank_marketing,
    _compas_two_year,
    _german_credit,
    demographic_parity_gap,
    equal_opportunity_gap,
)


DATASET_LOADERS = {
    "adult_income": _adult_income,
    "german_credit": _german_credit,
    "compas_two_year": _compas_two_year,
    "bank_marketing": _bank_marketing,
}


def _make_run_dir(base: Path, run_id: str) -> Path:
    out = base / "outputs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    return out


@dataclass(frozen=True)
class Config:
    run_id: str
    datasets: list[str]
    seeds: list[int]
    n_train_cap: int
    n_test_cap: int
    max_features: int
    eps_grid: list[float]
    fairness_metric: str


def _constraint(metric: str, eps: float):
    if metric == "dp":
        return DemographicParity(difference_bound=float(eps))
    if metric == "eo":
        return EqualizedOdds(difference_bound=float(eps))
    raise ValueError(metric)


def _threshold_constraint(metric: str) -> str:
    if metric == "dp":
        return "demographic_parity"
    if metric == "eo":
        return "equalized_odds"
    raise ValueError(metric)


def _split_data(
    X: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    *,
    seed: int,
    n_train_cap: int,
    n_test_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(X.shape[0])
    tr, te = train_test_split(idx, train_size=0.7, random_state=seed, stratify=y)
    rng = np.random.default_rng(seed)
    if tr.size > int(n_train_cap):
        tr = rng.choice(tr, size=int(n_train_cap), replace=False)
    if te.size > int(n_test_cap):
        te = rng.choice(te, size=int(n_test_cap), replace=False)
    return X[tr], y[tr], s[tr], X[te], y[te], s[te]


def _record_metrics(
    *,
    y_train: np.ndarray,
    y_test: np.ndarray,
    s_train: np.ndarray,
    s_test: np.ndarray,
    y_pred_train: np.ndarray,
    y_pred_test: np.ndarray,
    runtime_s: float,
) -> dict:
    train_acc = float(np.mean(y_pred_train == y_train))
    test_acc = float(np.mean(y_pred_test == y_test))
    train_dp = float(demographic_parity_gap(y_pred_train, s_train))
    test_dp = float(demographic_parity_gap(y_pred_test, s_test))
    train_eo = float(equal_opportunity_gap(y_train, y_pred_train, s_train))
    test_eo = float(equal_opportunity_gap(y_test, y_pred_test, s_test))
    return {
        "runtime_s": float(runtime_s),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_dp_gap": train_dp,
        "test_dp_gap": test_dp,
        "train_eo_gap": train_eo,
        "test_eo_gap": test_eo,
        "dp_generalization_gap": float(test_dp - train_dp),
        "eo_generalization_gap": float(test_eo - train_eo),
    }


def _fit_lr(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    clf = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
    clf.fit(X_train, y_train)
    y_pred_train = clf.predict(X_train).astype(int)
    y_pred_test = clf.predict(X_test).astype(int)
    return y_pred_train, y_pred_test, float(time.perf_counter() - t0)


def _fit_expgrad(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    s_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    fairness_metric: str,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    base = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
    model = ExponentiatedGradient(
        estimator=base,
        constraints=_constraint(fairness_metric, eps),
    )
    model.fit(X_train, y_train, sensitive_features=s_train)
    y_pred_train = model.predict(X_train).astype(int)
    y_pred_test = model.predict(X_test).astype(int)
    return y_pred_train, y_pred_test, float(time.perf_counter() - t0)


def _fit_threshold(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    s_train: np.ndarray,
    X_test: np.ndarray,
    s_test: np.ndarray,
    seed: int,
    fairness_metric: str,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    t0 = time.perf_counter()
    base = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
    base.fit(X_train, y_train)
    try:
        post = ThresholdOptimizer(
            estimator=base,
            constraints=_threshold_constraint(fairness_metric),
            predict_method="predict_proba",
            prefit=True,
        )
        post.fit(X_train, y_train, sensitive_features=s_train)
        y_pred_train = post.predict(X_train, sensitive_features=s_train).astype(int)
        y_pred_test = post.predict(X_test, sensitive_features=s_test).astype(int)
        status = 1
    except ValueError:
        y_pred_train = base.predict(X_train).astype(int)
        y_pred_test = base.predict(X_test).astype(int)
        status = 0
    return y_pred_train, y_pred_test, float(time.perf_counter() - t0), int(status)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", type=str, required=True)
    p.add_argument("--fairness-metric", type=str, choices=["dp", "eo"], default="dp")
    p.add_argument("--datasets", type=str, default="adult_income,german_credit,compas_two_year,bank_marketing")
    p.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--eps-grid", type=str, default="0.05,0.1,0.2,0.3")
    p.add_argument("--n-train-cap", type=int, default=300)
    p.add_argument("--n-test-cap", type=int, default=2000)
    p.add_argument("--max-features", type=int, default=20)
    args = p.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    for ds in datasets:
        if ds not in DATASET_LOADERS:
            raise ValueError(f"Unknown dataset: {ds}")

    cfg = Config(
        run_id=str(args.run_id),
        datasets=datasets,
        seeds=[int(x) for x in str(args.seeds).split(",") if x.strip()],
        n_train_cap=int(args.n_train_cap),
        n_test_cap=int(args.n_test_cap),
        max_features=int(args.max_features),
        eps_grid=[float(x) for x in str(args.eps_grid).split(",") if x.strip()],
        fairness_metric=str(args.fairness_metric),
    )

    base = Path(__file__).resolve().parent
    out_dir = _make_run_dir(base, cfg.run_id)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    records: list[dict] = []
    for dataset in cfg.datasets:
        loader = DATASET_LOADERS[dataset]
        for seed in cfg.seeds:
            X, y, s = loader(seed=seed, max_features=cfg.max_features)
            X_train, y_train, s_train, X_test, y_test, s_test = _split_data(
                X,
                y,
                s,
                seed=seed,
                n_train_cap=cfg.n_train_cap,
                n_test_cap=cfg.n_test_cap,
            )

            ytr, yte, rt = _fit_lr(X_train=X_train, y_train=y_train, X_test=X_test, seed=seed)
            records.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "method": "lr",
                    "epsilon": None,
                    "fit_status": 1,
                    **_record_metrics(
                        y_train=y_train,
                        y_test=y_test,
                        s_train=s_train,
                        s_test=s_test,
                        y_pred_train=ytr,
                        y_pred_test=yte,
                        runtime_s=rt,
                    ),
                }
            )

            ytr, yte, rt, threshold_status = _fit_threshold(
                X_train=X_train,
                y_train=y_train,
                s_train=s_train,
                X_test=X_test,
                s_test=s_test,
                seed=seed,
                fairness_metric=cfg.fairness_metric,
            )
            records.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "method": "fairlearn_threshold",
                    "epsilon": None,
                    "fit_status": int(threshold_status),
                    **_record_metrics(
                        y_train=y_train,
                        y_test=y_test,
                        s_train=s_train,
                        s_test=s_test,
                        y_pred_train=ytr,
                        y_pred_test=yte,
                        runtime_s=rt,
                    ),
                }
            )

            for eps in cfg.eps_grid:
                ytr, yte, rt = _fit_expgrad(
                    X_train=X_train,
                    y_train=y_train,
                    s_train=s_train,
                    X_test=X_test,
                    seed=seed,
                    fairness_metric=cfg.fairness_metric,
                    eps=float(eps),
                )
                records.append(
                    {
                        "dataset": dataset,
                        "seed": int(seed),
                        "method": "fairlearn_expgrad",
                        "epsilon": float(eps),
                        "fit_status": 1,
                        **_record_metrics(
                            y_train=y_train,
                            y_test=y_test,
                            s_train=s_train,
                            s_test=s_test,
                            y_pred_train=ytr,
                            y_pred_test=yte,
                            runtime_s=rt,
                        ),
                    }
                )

    df = pd.DataFrame.from_records(records)
    df.to_csv(out_dir / "results.csv", index=False)

    summary = (
        df.groupby(["dataset", "method", "epsilon"], dropna=False)[
            [
                "train_accuracy",
                "test_accuracy",
                "train_dp_gap",
                "test_dp_gap",
                "train_eo_gap",
                "test_eo_gap",
                "dp_generalization_gap",
                "eo_generalization_gap",
                "runtime_s",
            ]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"Saved fairlearn baselines to: {out_dir}")


if __name__ == "__main__":
    main()
