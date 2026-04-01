"""
Cross-method statistical tests and fairness violation analysis for TCYB revision.
Computes:
1. Paired t-tests: Exact-Fair vs Fairlearn-Threshold and vs Fairlearn-ExpGrad
2. Effect size (Cohen's d)
3. Win/Tie/Loss counts across seeds
4. Holm-Bonferroni correction
5. Fairness violation rate (P(test gap > epsilon))
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * np.std(x, ddof=1)**2 + (ny - 1) * np.std(y, ddof=1)**2) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled_std)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni correction. Returns adjusted p-values."""
    n = len(pvals)
    indices = list(range(n))
    sorted_indices = sorted(indices, key=lambda i: pvals[i])
    adjusted = [0.0] * n
    for rank, idx in enumerate(sorted_indices):
        adjusted[idx] = min(1.0, pvals[idx] * (n - rank))
    # Enforce monotonicity
    prev = 0.0
    for idx in sorted_indices:
        adjusted[idx] = max(adjusted[idx], prev)
        prev = adjusted[idx]
    return adjusted


def win_tie_loss(x: np.ndarray, y: np.ndarray, tol: float = 1e-6) -> tuple[int, int, int]:
    """x = Exact-Fair gap, y = baseline gap. Win = x < y."""
    wins = int(np.sum(x < y - tol))
    ties = int(np.sum(np.abs(x - y) <= tol))
    losses = int(np.sum(x > y + tol))
    return wins, ties, losses


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exact-dp-dir", type=str, required=True, help="Dir with Exact/Exact-Fair DP results")
    p.add_argument("--exact-eo-dir", type=str, required=True, help="Dir with Exact/Exact-Fair EO results")
    p.add_argument("--fairlearn-dp-dir", type=str, required=True, help="Dir with Fairlearn DP results")
    p.add_argument("--fairlearn-eo-dir", type=str, required=True, help="Dir with Fairlearn EO results")
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = ["adult_income", "german_credit", "compas_two_year", "bank_marketing"]

    # Load data
    exact_dp = pd.read_csv(Path(args.exact_dp_dir) / "results.csv")
    exact_eo = pd.read_csv(Path(args.exact_eo_dir) / "results.csv")
    fair_dp = pd.read_csv(Path(args.fairlearn_dp_dir) / "results.csv")
    fair_eo = pd.read_csv(Path(args.fairlearn_eo_dir) / "results.csv")

    # ======== Cross-method significance tests ========
    cross_results = []

    for run_name, exact_df, fair_df, gap_col in [
        ("DP", exact_dp, fair_dp, "test_dp_gap"),
        ("EO", exact_eo, fair_eo, "test_eo_gap"),
    ]:
        # Get Exact-Fair results
        if "epsilon" in exact_df.columns:
            ef = exact_df[(exact_df["method"] == "exact_fair") & (exact_df["epsilon"] == args.epsilon)]
        else:
            ef = exact_df[exact_df["method"] == "exact_fair"]

        for ds in datasets:
            ef_ds = ef[ef["dataset"] == ds].sort_values("seed")
            if ef_ds.empty or gap_col not in ef_ds.columns:
                continue
            ef_gaps = ef_ds[gap_col].to_numpy()

            for baseline_method, baseline_label in [
                ("fairlearn_threshold", "Fairlearn-Threshold"),
                ("fairlearn_expgrad", "Fairlearn-ExpGrad"),
            ]:
                bl = fair_df[fair_df["method"] == baseline_method]
                bl_ds = bl[bl["dataset"] == ds].sort_values("seed")
                if bl_ds.empty or gap_col not in bl_ds.columns:
                    continue
                bl_gaps = bl_ds[gap_col].to_numpy()

                # Align by number of seeds
                min_n = min(len(ef_gaps), len(bl_gaps))
                ef_g = ef_gaps[:min_n]
                bl_g = bl_gaps[:min_n]

                # Paired t-test
                t_stat, p_val = stats.ttest_rel(ef_g, bl_g)

                # Cohen's d
                d = cohens_d(ef_g, bl_g)

                # Win/Tie/Loss
                w, t, l = win_tie_loss(ef_g, bl_g)

                cross_results.append({
                    "run": run_name,
                    "dataset": ds,
                    "comparison": f"Exact-Fair vs {baseline_label}",
                    "ef_mean_gap": float(np.mean(ef_g)),
                    "bl_mean_gap": float(np.mean(bl_g)),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                    "cohens_d": float(d),
                    "wins": w,
                    "ties": t,
                    "losses": l,
                    "n_seeds": min_n,
                })

    cross_df = pd.DataFrame(cross_results)

    # Apply Holm-Bonferroni correction
    if not cross_df.empty and "p_value" in cross_df.columns:
        raw_pvals = cross_df["p_value"].tolist()
        adjusted = holm_bonferroni(raw_pvals)
        cross_df["p_adjusted"] = adjusted

    cross_df.to_csv(out_dir / "cross_method_tests.csv", index=False)
    print("Cross-method tests:")
    print(cross_df.to_string(index=False))

    # ======== Fairness violation rate ========
    violation_results = []

    for run_name, exact_df, gap_col in [
        ("DP", exact_dp, "test_dp_gap"),
        ("EO", exact_eo, "test_eo_gap"),
    ]:
        for ds in datasets:
            for method_name in ["exact", "exact_fair"]:
                if "epsilon" in exact_df.columns:
                    if method_name == "exact_fair":
                        sub = exact_df[(exact_df["dataset"] == ds) &
                                       (exact_df["method"] == method_name) &
                                       (exact_df["epsilon"] == args.epsilon)]
                    else:
                        sub = exact_df[(exact_df["dataset"] == ds) &
                                       (exact_df["method"] == method_name)]
                else:
                    sub = exact_df[(exact_df["dataset"] == ds) &
                                   (exact_df["method"] == method_name)]

                if sub.empty or gap_col not in sub.columns:
                    continue

                gaps = sub[gap_col].to_numpy()
                n_total = len(gaps)
                n_violating = int(np.sum(gaps > args.epsilon))
                rate = float(n_violating / n_total) if n_total > 0 else 0.0

                violation_results.append({
                    "run": run_name,
                    "dataset": ds,
                    "method": method_name,
                    "n_seeds": n_total,
                    "n_violating": n_violating,
                    "violation_rate": rate,
                    "mean_test_gap": float(np.mean(gaps)),
                    "max_test_gap": float(np.max(gaps)),
                })

    violation_df = pd.DataFrame(violation_results)
    violation_df.to_csv(out_dir / "fairness_violation_rates.csv", index=False)
    print("\nFairness violation rates:")
    print(violation_df.to_string(index=False))

    # Save summary as JSON
    summary = {
        "cross_method_tests": cross_results,
        "violation_rates": violation_results,
    }
    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nAll results saved to {out_dir}")


if __name__ == "__main__":
    main()
