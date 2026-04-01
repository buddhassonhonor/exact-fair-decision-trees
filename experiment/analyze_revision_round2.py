from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats


REAL_DATASETS = ["adult_income", "german_credit", "compas_two_year", "bank_marketing"]
DATASET_LABELS = {
    "adult_income": "Adult",
    "german_credit": "German",
    "compas_two_year": "COMPAS",
    "bank_marketing": "Bank",
}


def _summary_rows(df: pd.DataFrame, methods: list[str], eps: float | None = None) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        for method in methods:
            sub = df[(df["dataset"] == ds) & (df["method"] == method)]
            if eps is not None and "epsilon" in sub.columns and sub["epsilon"].notna().any():
                sub = sub[sub["epsilon"] == eps]
            if sub.empty:
                continue
            rows.append(
                {
                    "dataset": DATASET_LABELS[ds],
                    "method": method,
                    "n": int(len(sub)),
                    "acc_mean": float(sub["test_accuracy"].mean()),
                    "acc_std": float(sub["test_accuracy"].std(ddof=1)),
                    "dp_mean": float(sub["test_dp_gap"].mean()),
                    "dp_std": float(sub["test_dp_gap"].std(ddof=1)),
                    "eo_mean": float(sub["test_eo_gap"].mean()),
                    "eo_std": float(sub["test_eo_gap"].std(ddof=1)),
                    "runtime_mean": float(sub["runtime_s"].mean()),
                    "runtime_std": float(sub["runtime_s"].std(ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def _status_rows(df: pd.DataFrame, run: str) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        ex = df[(df["dataset"] == ds) & (df["method"] == "exact")]
        fair = df[(df["dataset"] == ds) & (df["method"] == "exact_fair")]
        rows.append(
            {
                "run": run,
                "dataset": DATASET_LABELS[ds],
                "exact_opt": float((ex["fit_status"] == 4).mean()),
                "exact_feas": float((ex["fit_status"] == 2).mean()),
                "fair_opt": float((fair["fit_status"] == 4).mean()),
                "fair_feas": float((fair["fit_status"] == 2).mean()),
                "fair_infeas": float(((fair["fit_status"] == 3) | (fair["fit_status"] == -1)).mean()),
            }
        )
    return pd.DataFrame(rows)


def _sig_rows(df: pd.DataFrame, run: str, gap_col: str) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        ex = df[(df["dataset"] == ds) & (df["method"] == "exact")][["seed", "test_accuracy", gap_col]]
        fair = df[(df["dataset"] == ds) & (df["method"] == "exact_fair") & (df["epsilon"] == 0.05)][
            ["seed", "test_accuracy", gap_col]
        ]
        m = ex.merge(fair, on="seed", suffixes=("_exact", "_fair"))
        if m.empty:
            continue
        acc_t = stats.ttest_rel(m["test_accuracy_exact"], m["test_accuracy_fair"])
        gap_t = stats.ttest_rel(m[f"{gap_col}_exact"], m[f"{gap_col}_fair"])
        rows.append(
            {
                "run": run,
                "dataset": DATASET_LABELS[ds],
                "n_pairs": int(len(m)),
                "acc_exact_mean": float(m["test_accuracy_exact"].mean()),
                "acc_fair_mean": float(m["test_accuracy_fair"].mean()),
                "acc_delta": float(m["test_accuracy_fair"].mean() - m["test_accuracy_exact"].mean()),
                "acc_ttest_p": float(acc_t.pvalue),
                "gap_exact_mean": float(m[f"{gap_col}_exact"].mean()),
                "gap_fair_mean": float(m[f"{gap_col}_fair"].mean()),
                "gap_delta": float(m[f"{gap_col}_fair"].mean() - m[f"{gap_col}_exact"].mean()),
                "gap_ttest_p": float(gap_t.pvalue),
            }
        )
    return pd.DataFrame(rows)


def _fairlearn_success(df: pd.DataFrame, run: str) -> pd.DataFrame:
    sub = df[df["method"] == "fairlearn_threshold"]
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        grp = sub[sub["dataset"] == ds]
        rows.append(
            {
                "run": run,
                "dataset": DATASET_LABELS[ds],
                "threshold_success_rate": float((grp["fit_status"] == 1).mean()),
                "threshold_fallback_rate": float((grp["fit_status"] == 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parent
    dp_exact = pd.read_csv(root / "outputs" / "run_revision_dp_real4_s10_eps005" / "results.csv")
    eo_exact = pd.read_csv(root / "outputs" / "run_revision_eo_real4_s10_eps005" / "results.csv")
    dp_fair = pd.read_csv(root / "outputs" / "run_revision_fairlearn_dp_real4_s10_v2" / "results.csv")
    eo_fair = pd.read_csv(root / "outputs" / "run_revision_fairlearn_eo_real4_s10_v2" / "results.csv")

    out_dir = root / "outputs" / "revision_round2_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    _summary_rows(dp_exact, methods=["cart", "exact", "exact_fair"], eps=0.05).to_csv(
        out_dir / "dp_exact_main.csv",
        index=False,
    )
    _summary_rows(eo_exact, methods=["cart", "exact", "exact_fair"], eps=0.05).to_csv(
        out_dir / "eo_exact_main.csv",
        index=False,
    )

    _summary_rows(dp_fair, methods=["lr", "fairlearn_threshold", "fairlearn_expgrad"], eps=0.05).to_csv(
        out_dir / "dp_fairlearn_main.csv",
        index=False,
    )
    _summary_rows(eo_fair, methods=["lr", "fairlearn_threshold", "fairlearn_expgrad"], eps=0.05).to_csv(
        out_dir / "eo_fairlearn_main.csv",
        index=False,
    )

    pd.concat([_status_rows(dp_exact, "dp"), _status_rows(eo_exact, "eo")], ignore_index=True).to_csv(
        out_dir / "status_rates.csv",
        index=False,
    )
    pd.concat(
        [_sig_rows(dp_exact, "dp", "test_dp_gap"), _sig_rows(eo_exact, "eo", "test_eo_gap")],
        ignore_index=True,
    ).to_csv(out_dir / "significance_exact_vs_fair.csv", index=False)

    pd.concat([_fairlearn_success(dp_fair, "dp"), _fairlearn_success(eo_fair, "eo")], ignore_index=True).to_csv(
        out_dir / "fairlearn_threshold_status.csv",
        index=False,
    )
    print(f"Saved round2 analysis to: {out_dir}")


if __name__ == "__main__":
    main()
