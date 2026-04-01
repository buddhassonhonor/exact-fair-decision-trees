from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.tree import DecisionTreeClassifier

from solver import OptimalTreeSolver

DATASET_CHOICES = [
    "synthetic_bias",
    "synthetic_confounded",
    "real_proxy_breast_cancer",
    "real_proxy_iris_binary",
    "real_proxy_wine_binary",
    "adult_income",
    "german_credit",
    "compas_two_year",
    "bank_marketing",
]

METHOD_CHOICES = ["cart", "cart_drop_s", "exact", "exact_fair"]


def _env_info() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _make_run_dir(base: Path, run_id: str | None) -> Path:
    rid = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out = base / "outputs" / rid
    out.mkdir(parents=True, exist_ok=True)
    return out


def _binarize(X: np.ndarray) -> np.ndarray:
    est = KBinsDiscretizer(n_bins=2, encode="ordinal", strategy="quantile", quantile_method="linear")
    return est.fit_transform(X).astype(int)


def _synthetic_bias(*, n: int, d_noise: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n, endpoint=False)
    x1 = rng.normal(0.4 + 0.2 * s, 0.12, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=(n, d_noise))
    y = (x1 + 0.05 * x2 > 0.5).astype(int)
    X = np.column_stack([x1, x2, noise])
    return X, y, s.astype(int)


def _synthetic_confounded(*, n: int, d_noise: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n, endpoint=False)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    logits = 1.3 * x1 + 0.9 * (s - 0.5) + 0.3 * x2
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(size=n) < p).astype(int)
    noise = rng.normal(0.0, 1.0, size=(n, d_noise))
    X = np.column_stack([x1, x2, noise])
    return X, y, s.astype(int)


def _real_proxy(*, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = load_breast_cancer()
    X = ds.data.astype(float)
    y = ds.target.astype(int)
    rng = np.random.default_rng(seed)
    j = int(rng.integers(0, X.shape[1]))
    med = float(np.median(X[:, j]))
    s = (X[:, j] > med).astype(int)
    return X, y, s


def _real_proxy_binary(*, X: np.ndarray, y_raw: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_raw = np.asarray(y_raw).astype(int)
    y = (y_raw == int(np.min(y_raw))).astype(int)
    rng = np.random.default_rng(seed)
    j = int(rng.integers(0, X.shape[1]))
    med = float(np.median(X[:, j]))
    s = (X[:, j] > med).astype(int)
    return X.astype(float), y.astype(int), s.astype(int)


def _select_top_features_binary(X_bin: np.ndarray, *, max_features: int) -> np.ndarray:
    if max_features <= 0 or X_bin.shape[1] <= max_features:
        return X_bin
    v = X_bin.mean(axis=0) * (1.0 - X_bin.mean(axis=0))
    keep = np.argsort(-v)[:max_features]
    keep = np.sort(keep)
    return X_bin[:, keep]


def _adult_income(*, seed: int, max_features: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = Path("D:/data/adult/adult.data")
    df = pd.read_csv(p, header=None, skipinitialspace=True, na_values=["?"])
    df = df.dropna().reset_index(drop=True)

    y = (df.iloc[:, 14].astype(str).str.strip() == ">50K").astype(int).to_numpy()
    s = (df.iloc[:, 9].astype(str).str.strip() == "Male").astype(int).to_numpy()

    X_num = df.iloc[:, [0, 2, 4, 10, 11, 12]].astype(float)
    X_cat = df.iloc[:, [1, 3, 5, 6, 7, 8, 13]].astype(str)
    X_cat_oh = pd.get_dummies(X_cat, drop_first=False)
    X_num_bin = (X_num.gt(X_num.median(axis=0))).astype(int)
    X_bin = np.concatenate([X_num_bin.to_numpy(), X_cat_oh.to_numpy().astype(int)], axis=1)
    X_bin = _select_top_features_binary(X_bin, max_features=max_features)
    return X_bin.astype(int), y.astype(int), s.astype(int)


def _german_credit(*, seed: int, max_features: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = Path("D:/data/german/german.data")
    df = pd.read_csv(p, sep=r"\s+", header=None)
    y = (df.iloc[:, 20].astype(int) == 1).astype(int).to_numpy()
    ps = df.iloc[:, 8].astype(str).str.strip()
    s = ps.isin(["A91", "A93", "A94"]).astype(int).to_numpy()

    X = df.iloc[:, :20]
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    X_num = X[num_cols].astype(float)
    X_cat = X[cat_cols].astype(str)
    X_cat_oh = pd.get_dummies(X_cat, drop_first=False)
    X_num_bin = (X_num.gt(X_num.median(axis=0))).astype(int)
    X_bin = np.concatenate([X_num_bin.to_numpy().astype(int), X_cat_oh.to_numpy().astype(int)], axis=1)
    X_bin = _select_top_features_binary(X_bin, max_features=max_features)
    return X_bin.astype(int), y.astype(int), s.astype(int)


def _compas_two_year(*, seed: int, max_features: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = Path("D:/data/compas/compas-scores-two-years.csv")
    df = pd.read_csv(p)
    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()
    df = df.dropna(
        subset=[
            "two_year_recid",
            "race",
            "sex",
            "age",
            "age_cat",
            "priors_count",
            "juv_fel_count",
            "juv_misd_count",
            "juv_other_count",
            "c_charge_degree",
        ]
    ).reset_index(drop=True)

    y = df["two_year_recid"].astype(int).to_numpy()
    s = (df["race"].astype(str).str.strip() == "Caucasian").astype(int).to_numpy()

    X_num = df[["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]].astype(float)
    X_cat = df[["sex", "age_cat", "c_charge_degree"]].astype(str)
    X_num_bin = (X_num.gt(X_num.median(axis=0))).astype(int)
    X_cat_oh = pd.get_dummies(X_cat, drop_first=False)
    X_bin = np.concatenate([X_num_bin.to_numpy().astype(int), X_cat_oh.to_numpy().astype(int)], axis=1)
    X_bin = _select_top_features_binary(X_bin, max_features=max_features)
    return X_bin.astype(int), y.astype(int), s.astype(int)


def _bank_marketing(*, seed: int, max_features: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = Path("D:/data/bank/bank-full.csv")
    df = pd.read_csv(p, sep=";")
    df = df.dropna().reset_index(drop=True)

    y = (df["y"].astype(str).str.strip() == "yes").astype(int).to_numpy()
    s = (df["age"].astype(float) >= 25.0).astype(int).to_numpy()

    X = df.drop(columns=["y"]).copy()
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    X_num = X[num_cols].astype(float)
    X_cat = X[cat_cols].astype(str)
    if "age" in X_num.columns:
        X_num = X_num.drop(columns=["age"])
    X_num_bin = (X_num.gt(X_num.median(axis=0))).astype(int)
    X_cat_oh = pd.get_dummies(X_cat, drop_first=False)
    X_bin = np.concatenate([X_num_bin.to_numpy().astype(int), X_cat_oh.to_numpy().astype(int)], axis=1)
    X_bin = _select_top_features_binary(X_bin, max_features=max_features)
    return X_bin.astype(int), y.astype(int), s.astype(int)


def demographic_parity_gap(y_pred: np.ndarray, s: np.ndarray) -> float:
    s0 = y_pred[s == 0]
    s1 = y_pred[s == 1]
    if s0.size == 0 or s1.size == 0:
        return 0.0
    return float(abs(np.mean(s0) - np.mean(s1)))


def equal_opportunity_gap(y_true: np.ndarray, y_pred: np.ndarray, s: np.ndarray) -> float:
    def tpr(mask: np.ndarray) -> float:
        yt = y_true[mask]
        yp = y_pred[mask]
        pos = yt == 1
        if np.sum(pos) == 0:
            return 0.0
        return float(np.mean(yp[pos] == 1))

    m0 = s == 0
    m1 = s == 1
    return float(abs(tpr(m0) - tpr(m1)))


def leaf_disparities_cart(clf: DecisionTreeClassifier, X: np.ndarray, s: np.ndarray) -> dict:
    leaf_id = clf.apply(X)
    out: dict[int, float] = {}
    for lid in np.unique(leaf_id):
        idx = leaf_id == lid
        s0 = idx & (s == 0)
        s1 = idx & (s == 1)
        if np.sum(s0) == 0 or np.sum(s1) == 0:
            out[int(lid)] = 0.0
            continue
        p0 = float(np.mean(clf.predict(X[s0]) == 1))
        p1 = float(np.mean(clf.predict(X[s1]) == 1))
        out[int(lid)] = float(abs(p0 - p1))
    return out


def leaf_disparities_exact(tree: dict, X: np.ndarray, s: np.ndarray) -> dict:
    splits = {int(k): int(v) for k, v in tree["splits"].items()}
    leaf_preds = {int(k): int(v) for k, v in tree["leaf_predictions"].items()}
    max_depth = int(tree["max_depth"])
    internal = set(range(2**max_depth - 1))

    def apply_one(x: np.ndarray) -> int:
        node = 0
        while node in internal:
            feat = splits[node]
            node = 2 * node + 1 if int(x[feat]) == 0 else 2 * node + 2
        return node

    leaf_id = np.array([apply_one(X[i]) for i in range(X.shape[0])], dtype=int)
    out: dict[int, float] = {}
    for lid in np.unique(leaf_id):
        idx = leaf_id == lid
        s0 = idx & (s == 0)
        s1 = idx & (s == 1)
        if np.sum(s0) == 0 or np.sum(s1) == 0:
            out[int(lid)] = 0.0
            continue
        pred = np.vectorize(lambda nid: leaf_preds[int(nid)])(leaf_id[idx])
        p0 = float(np.mean(pred[(s[idx] == 0)] == 1))
        p1 = float(np.mean(pred[(s[idx] == 1)] == 1))
        out[int(lid)] = float(abs(p0 - p1))
    return out


@dataclass(frozen=True)
class ExpConfig:
    seeds: list[int]
    depths: list[int]
    eps_grid: list[float]
    n_train_cap: int
    n_test_cap: int
    time_limit_s: float
    d_noise: int
    max_features: int
    fairness_mode: str
    fairness_metric: str


def _run_one_method(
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
) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    if method == "cart":
        clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
        clf.fit(X_train, y_train)
        y_pred_train = clf.predict(X_train)
        y_pred_test = clf.predict(X_test)
        tree_info = {"type": "cart", "depth": int(depth)}
        leaf_disp = leaf_disparities_cart(clf, X_test, s_test)
    elif method == "cart_drop_s":
        clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
        clf.fit(X_train[:, :-1], y_train)
        y_pred_train = clf.predict(X_train[:, :-1])
        y_pred_test = clf.predict(X_test[:, :-1])
        tree_info = {"type": "cart_drop_s", "depth": int(depth)}
        leaf_disp = leaf_disparities_cart(clf, X_test[:, :-1], s_test)
    elif method in ("exact", "exact_fair"):
        fair_eps = epsilon if method == "exact_fair" else None
        solver = OptimalTreeSolver(
            max_depth=depth,
            time_limit_s=time_limit_s,
            fairness_epsilon=fair_eps,
            fairness_mode=os.environ.get("FAIRNESS_MODE", "leaf_global"),
            fairness_metric=os.environ.get("FAIRNESS_METRIC", "dp"),
        )
        try:
            fr = solver.fit(X_train, y_train, s=s_train if fair_eps is not None else None)
            y_pred_train = solver.predict(X_train)
            y_pred_test = solver.predict(X_test)
            tree_info = solver.export_tree() | {"type": method, "fit_status": int(fr.status)}
            leaf_disp = leaf_disparities_exact(tree_info, X_test, s_test)
        except Exception as e:
            y_pred_train = np.zeros_like(y_train)
            y_pred_test = np.zeros_like(y_test)
            tree_info = {"type": method, "fit_status": -1, "error": repr(e)}
            leaf_disp = {}
    else:
        raise ValueError(method)
    runtime_s = float(time.perf_counter() - t0)

    train_acc = float(accuracy_score(y_train, y_pred_train))
    test_acc = float(accuracy_score(y_test, y_pred_test))
    train_dp = demographic_parity_gap(y_pred_train, s_train)
    test_dp = demographic_parity_gap(y_pred_test, s_test)
    train_eo = equal_opportunity_gap(y_train, y_pred_train, s_train)
    test_eo = equal_opportunity_gap(y_test, y_pred_test, s_test)
    leaf_vals = np.array(list(leaf_disp.values()), dtype=float) if leaf_disp else np.array([0.0])
    fit_status = int(tree_info.get("fit_status", 0))
    fit = tree_info.get("fit") if isinstance(tree_info, dict) else None
    solve_time_s = None
    objective_value = None
    if isinstance(fit, dict):
        solve_time_s = fit.get("solve_time_s")
        objective_value = fit.get("objective_value")

    metrics = {
        "runtime_s": runtime_s,
        "fit_status": fit_status,
        "solve_time_s": None if solve_time_s is None else float(solve_time_s),
        "objective_value": None if objective_value is None else float(objective_value),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "accuracy": test_acc,
        "train_dp_gap": float(train_dp),
        "test_dp_gap": float(test_dp),
        "dp_gap": float(test_dp),
        "train_eo_gap": float(train_eo),
        "test_eo_gap": float(test_eo),
        "eo_gap": float(test_eo),
        "dp_generalization_gap": float(test_dp - train_dp),
        "eo_generalization_gap": float(test_eo - train_eo),
        "leaf_disp_mean": float(np.mean(leaf_vals)),
        "leaf_disp_max": float(np.max(leaf_vals)),
    }
    return metrics, tree_info


def _parse_csv_choices(raw: str, *, valid: list[str], allow_all: bool = True) -> list[str]:
    out = [x.strip() for x in str(raw).split(",") if x.strip()]
    if allow_all and any(x.lower() == "all" for x in out):
        return list(valid)
    bad = [x for x in out if x not in valid]
    if bad:
        raise ValueError(f"Unknown choices: {bad}; valid: {valid}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--time-limit-s", type=float, default=30.0)
    p.add_argument("--n-train-cap", type=int, default=300)
    p.add_argument("--n-test-cap", type=int, default=2000)
    p.add_argument("--d-noise", type=int, default=10)
    p.add_argument("--fairness-mode", type=str, default="leaf_global")
    p.add_argument("--fairness-metric", type=str, default="dp")
    p.add_argument("--max-features", type=int, default=40)
    p.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--depths", type=str, default="1,2,3")
    p.add_argument("--eps-grid", type=str, default="0.05,0.1,0.2,0.3")
    p.add_argument("--datasets", type=str, default="all")
    p.add_argument("--methods", type=str, default="cart,cart_drop_s,exact,exact_fair")
    args = p.parse_args()

    selected_datasets = _parse_csv_choices(str(args.datasets), valid=DATASET_CHOICES, allow_all=True)
    selected_methods = _parse_csv_choices(str(args.methods), valid=METHOD_CHOICES, allow_all=False)

    os.environ["FAIRNESS_MODE"] = str(args.fairness_mode)
    os.environ["FAIRNESS_METRIC"] = str(args.fairness_metric)

    cfg = ExpConfig(
        seeds=[int(x) for x in args.seeds.split(",") if x.strip()],
        depths=[int(x) for x in args.depths.split(",") if x.strip()],
        eps_grid=[float(x) for x in args.eps_grid.split(",") if x.strip()],
        n_train_cap=int(args.n_train_cap),
        n_test_cap=int(args.n_test_cap),
        time_limit_s=float(args.time_limit_s),
        d_noise=int(args.d_noise),
        max_features=int(args.max_features),
        fairness_mode=str(args.fairness_mode),
        fairness_metric=str(args.fairness_metric),
    )

    base = Path(__file__).resolve().parent
    out_dir = _make_run_dir(base, args.run_id)
    fig_dir = base.parent / "figures" / out_dir.name
    fig_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "env.json").write_text(json.dumps(_env_info(), indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    records: list[dict] = []
    case_study: list[dict] = []

    dataset_registry = [
        ("synthetic_bias", lambda seed: _synthetic_bias(n=800, d_noise=cfg.d_noise, seed=seed)),
        ("synthetic_confounded", lambda seed: _synthetic_confounded(n=800, d_noise=cfg.d_noise, seed=seed)),
        ("real_proxy_breast_cancer", lambda seed: _real_proxy(seed=seed)),
        (
            "real_proxy_iris_binary",
            lambda seed: _real_proxy_binary(X=load_iris().data, y_raw=load_iris().target, seed=seed),
        ),
        (
            "real_proxy_wine_binary",
            lambda seed: _real_proxy_binary(X=load_wine().data, y_raw=load_wine().target, seed=seed),
        ),
        ("adult_income", lambda seed: _adult_income(seed=seed, max_features=int(args.max_features))),
        ("german_credit", lambda seed: _german_credit(seed=seed, max_features=int(args.max_features))),
        ("compas_two_year", lambda seed: _compas_two_year(seed=seed, max_features=int(args.max_features))),
        ("bank_marketing", lambda seed: _bank_marketing(seed=seed, max_features=int(args.max_features))),
    ]
    datasets = [(name, fn) for name, fn in dataset_registry if name in selected_datasets]

    for ds_name, ds_fn in datasets:
        for seed in cfg.seeds:
            seed_records: list[dict] = []
            X_raw, y, s = ds_fn(seed)
            if np.array_equal(X_raw, X_raw.astype(int)) and set(np.unique(X_raw)).issubset({0, 1}):
                X_bin = X_raw.astype(int)
            else:
                X_bin = _binarize(X_raw)
                X_bin = _select_top_features_binary(X_bin, max_features=int(args.max_features))
            X = np.column_stack([X_bin, s.astype(int)])

            idx = np.arange(X.shape[0])
            tr, te = train_test_split(idx, train_size=0.7, random_state=seed, stratify=y)
            rng = np.random.default_rng(seed)
            if tr.size > cfg.n_train_cap:
                tr = rng.choice(tr, size=cfg.n_train_cap, replace=False)
            if te.size > int(args.n_test_cap):
                te = rng.choice(te, size=int(args.n_test_cap), replace=False)

            X_train, y_train, s_train = X[tr], y[tr], s[tr]
            X_test, y_test, s_test = X[te], y[te], s[te]

            for depth in cfg.depths:
                for method in [m for m in selected_methods if m != "exact_fair"]:
                    metrics, tree_info = _run_one_method(
                        method=method,
                        depth=depth,
                        epsilon=None,
                        X_train=X_train,
                        y_train=y_train,
                        s_train=s_train,
                        X_test=X_test,
                        y_test=y_test,
                        s_test=s_test,
                        seed=seed,
                        time_limit_s=cfg.time_limit_s,
                    )
                    seed_records.append(
                        {
                            "dataset": ds_name,
                            "seed": int(seed),
                            "depth": int(depth),
                            "method": method,
                            "epsilon": None,
                            **metrics,
                        }
                    )

                if "exact_fair" in selected_methods:
                    for eps in cfg.eps_grid:
                        metrics, tree_info = _run_one_method(
                            method="exact_fair",
                            depth=depth,
                            epsilon=float(eps),
                            X_train=X_train,
                            y_train=y_train,
                            s_train=s_train,
                            X_test=X_test,
                            y_test=y_test,
                            s_test=s_test,
                            seed=seed,
                            time_limit_s=cfg.time_limit_s,
                        )
                        seed_records.append(
                            {
                                "dataset": ds_name,
                                "seed": int(seed),
                                "depth": int(depth),
                                "method": "exact_fair",
                                "epsilon": float(eps),
                                **metrics,
                            }
                        )
                        if seed == cfg.seeds[0] and depth == cfg.depths[-1]:
                            case_study.append(
                                {
                                    "dataset": ds_name,
                                    "seed": int(seed),
                                    "depth": int(depth),
                                    "method": "exact_fair",
                                    "epsilon": float(eps),
                                    "tree": tree_info,
                                }
                            )

            records.extend(seed_records)
            df_seed = pd.DataFrame.from_records(seed_records)
            res_csv = out_dir / "results.csv"
            df_seed.to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False)

    df = pd.DataFrame.from_records(records)
    df.to_csv(out_dir / "results.csv", index=False)

    summary = (
        df.groupby(["dataset", "depth", "method", "epsilon"], dropna=False)[
            [
                "train_accuracy",
                "test_accuracy",
                "accuracy",
                "train_dp_gap",
                "test_dp_gap",
                "dp_gap",
                "train_eo_gap",
                "test_eo_gap",
                "eo_gap",
                "dp_generalization_gap",
                "eo_generalization_gap",
                "runtime_s",
                "leaf_disp_mean",
                "leaf_disp_max",
            ]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out_dir / "summary.csv", index=False)

    (out_dir / "case_study.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in case_study) + ("\n" if case_study else ""),
        encoding="utf-8",
    )

    import matplotlib.pyplot as plt

    for ds_name in df["dataset"].unique():
        sub = df[(df["dataset"] == ds_name) & (df["depth"] == max(cfg.depths))]
        plt.figure(figsize=(6, 4))
        for method in sorted(sub["method"].unique()):
            ms = sub[sub["method"] == method]
            x = ms["dp_gap"].to_numpy()
            yv = ms["accuracy"].to_numpy()
            plt.scatter(x, yv, s=18, alpha=0.75, label=str(method))
        plt.xlabel("Demographic Parity Gap (test)")
        plt.ylabel("Accuracy (test)")
        plt.title(f"{ds_name}: Accuracy–Fairness Trade-off (depth={max(cfg.depths)})")
        plt.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        plt.savefig(fig_dir / f"tradeoff_{ds_name}.png", dpi=160)
        plt.close()

    sub = df[(df["dataset"] == "synthetic_bias") & (df["method"].isin(["exact", "exact_fair"]))]
    plt.figure(figsize=(6, 4))
    for method in ("exact", "exact_fair"):
        ms = sub[sub["method"] == method]
        x = ms["depth"].to_numpy()
        yv = ms["runtime_s"].to_numpy()
        plt.scatter(x + (0.02 if method == "exact_fair" else -0.02), yv, s=18, alpha=0.6, label=method)
    plt.xlabel("Depth")
    plt.ylabel("Runtime (s)")
    plt.title("Runtime vs Depth (synthetic_bias, exact vs exact_fair)")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "runtime_vs_depth.png", dpi=160)
    plt.close()

    print(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
