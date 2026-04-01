"""
Run EO scalability experiments for TCYB revision.
- 4 real datasets, n={300,600,1200}, D={2,3}, 3 seeds, eps=0.05
- EO-constrained (complementing existing DP scaling results)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from run_experiments import (
    _adult_income,
    _bank_marketing,
    _compas_two_year,
    _german_credit,
    demographic_parity_gap,
    equal_opportunity_gap,
)
from solver import OptimalTreeSolver

DATASETS = {
    "adult_income": _adult_income,
    "german_credit": _german_credit,
    "compas_two_year": _compas_two_year,
    "bank_marketing": _bank_marketing,
}


def run_one(
    *,
    method: str,
    depth: int,
    epsilon: float | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    s_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    s_test: np.ndarray,
    seed: int,
    time_limit_s: float,
) -> dict:
    t0 = time.perf_counter()
    fit_status = 0

    if method == "exact":
        solver = OptimalTreeSolver(
            max_depth=depth,
            time_limit_s=time_limit_s,
            fairness_epsilon=None,
            fairness_mode="leaf_global",
            fairness_metric="eo",
        )
        fr = solver.fit(X_train, y_train)
        fit_status = int(fr.status)
        y_pred_tr = solver.predict(X_train)
        y_pred_te = solver.predict(X_test)
    elif method == "exact_fair":
        solver = OptimalTreeSolver(
            max_depth=depth,
            time_limit_s=time_limit_s,
            fairness_epsilon=epsilon,
            fairness_mode="leaf_global",
            fairness_metric="eo",
        )
        fr = solver.fit(X_train, y_train, s=s_train)
        fit_status = int(fr.status)
        if fit_status in (0, 3):  # UNKNOWN or INFEASIBLE
            y_pred_tr = np.zeros_like(y_train)
            y_pred_te = np.zeros_like(y_test)
        else:
            y_pred_tr = solver.predict(X_train)
            y_pred_te = solver.predict(X_test)
    else:
        raise ValueError(method)

    runtime = time.perf_counter() - t0
    return {
        "method": method,
        "depth": depth,
        "n_train": X_train.shape[0],
        "epsilon": epsilon,
        "fit_status": fit_status,
        "runtime_s": float(runtime),
        "train_accuracy": float(accuracy_score(y_train, y_pred_tr)),
        "test_accuracy": float(accuracy_score(y_test, y_pred_te)),
        "train_dp_gap": float(demographic_parity_gap(y_pred_tr, s_train)),
        "test_dp_gap": float(demographic_parity_gap(y_pred_te, s_test)),
        "train_eo_gap": float(equal_opportunity_gap(y_train, y_pred_tr, s_train)),
        "test_eo_gap": float(equal_opportunity_gap(y_test, y_pred_te, s_test)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", type=str, required=True)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--n-caps", type=str, default="300,600,1200")
    p.add_argument("--depths", type=str, default="2,3")
    p.add_argument("--max-features", type=int, default=20)
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--time-limit-small", type=float, default=60.0,
                    help="Time limit for n<=600")
    p.add_argument("--time-limit-large", type=float, default=60.0,
                    help="Time limit for n>600")
    args = p.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    n_caps = [int(x) for x in args.n_caps.split(",")]
    depths = [int(x) for x in args.depths.split(",")]

    base = Path(__file__).resolve().parent
    out_dir = base / "outputs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for ds_name, loader in DATASETS.items():
        for n_cap in n_caps:
            for depth in depths:
                for seed in seeds:
                    X_bin, y, s = loader(seed=seed, max_features=args.max_features)
                    X = np.column_stack([X_bin, s.astype(int)])

                    idx = np.arange(X.shape[0])
                    tr, te = train_test_split(idx, train_size=0.7, random_state=seed, stratify=y)
                    rng = np.random.default_rng(seed)
                    if tr.size > n_cap:
                        tr = rng.choice(tr, size=n_cap, replace=False)
                    if te.size > 2000:
                        te = rng.choice(te, size=2000, replace=False)

                    X_train, y_train, s_train = X[tr], y[tr], s[tr]
                    X_test, y_test, s_test = X[te], y[te], s[te]

                    tl = args.time_limit_small if n_cap <= 600 else args.time_limit_large

                    for method in ["exact", "exact_fair"]:
                        eps = args.epsilon if method == "exact_fair" else None
                        print(f"[{ds_name}] n={n_cap} D={depth} seed={seed} {method} eps={eps}")
                        try:
                            rec = run_one(
                                method=method,
                                depth=depth,
                                epsilon=eps,
                                X_train=X_train,
                                y_train=y_train,
                                s_train=s_train,
                                X_test=X_test,
                                y_test=y_test,
                                s_test=s_test,
                                seed=seed,
                                time_limit_s=tl,
                            )
                            rec["dataset"] = ds_name
                            rec["seed"] = seed
                            records.append(rec)
                        except Exception as e:
                            print(f"  ERROR: {e}")
                            records.append({
                                "dataset": ds_name,
                                "seed": seed,
                                "method": method,
                                "depth": depth,
                                "n_train": n_cap,
                                "epsilon": eps,
                                "fit_status": -1,
                                "error": str(e),
                            })

    df = pd.DataFrame.from_records(records)
    df.to_csv(out_dir / "results.csv", index=False)

    num_cols = ["runtime_s", "train_accuracy", "test_accuracy",
                "train_dp_gap", "test_dp_gap", "train_eo_gap", "test_eo_gap"]
    existing = [c for c in num_cols if c in df.columns]
    summary = df.groupby(["dataset", "method", "depth", "n_train"])[existing].agg(["mean", "std"]).reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)

    print(f"\nResults saved to {out_dir}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
