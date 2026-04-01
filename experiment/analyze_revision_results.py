from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


REAL_DATASETS = ["adult_income", "german_credit", "compas_two_year", "bank_marketing"]
DATASET_LABELS = {
    "adult_income": "Adult",
    "german_credit": "German",
    "compas_two_year": "COMPAS",
    "bank_marketing": "Bank",
}


def _mean_std_rows(df: pd.DataFrame, eps: float | None = None) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        for method in ["cart", "exact", "exact_fair"]:
            sub = df[(df["dataset"] == ds) & (df["method"] == method)]
            if method == "exact_fair":
                sub = sub[sub["epsilon"] == eps]
            if sub.empty:
                continue
            rows.append(
                {
                    "dataset": DATASET_LABELS[ds],
                    "method": method,
                    "n": int(len(sub)),
                    "accuracy_mean": float(sub["test_accuracy"].mean()),
                    "accuracy_std": float(sub["test_accuracy"].std(ddof=1)),
                    "dp_gap_mean": float(sub["test_dp_gap"].mean()),
                    "dp_gap_std": float(sub["test_dp_gap"].std(ddof=1)),
                    "eo_gap_mean": float(sub["test_eo_gap"].mean()),
                    "eo_gap_std": float(sub["test_eo_gap"].std(ddof=1)),
                    "runtime_mean": float(sub["runtime_s"].mean()),
                    "runtime_std": float(sub["runtime_s"].std(ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def _status_rows(df: pd.DataFrame, run_name: str) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        for method in ["exact", "exact_fair"]:
            sub = df[(df["dataset"] == ds) & (df["method"] == method)]
            if sub.empty:
                continue
            n = len(sub)
            rows.append(
                {
                    "run": run_name,
                    "dataset": DATASET_LABELS[ds],
                    "method": method,
                    "n": int(n),
                    "optimal_rate": float((sub["fit_status"] == 4).mean()),
                    "feasible_rate": float((sub["fit_status"] == 2).mean()),
                    "infeasible_rate": float(((sub["fit_status"] == 3) | (sub["fit_status"] == -1)).mean()),
                    "unknown_rate": float((sub["fit_status"] == 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def _paired_significance(df: pd.DataFrame, run_name: str, target_gap_col: str) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in REAL_DATASETS:
        exact = df[(df["dataset"] == ds) & (df["method"] == "exact")][["seed", "test_accuracy", target_gap_col]]
        fair = df[(df["dataset"] == ds) & (df["method"] == "exact_fair") & (df["epsilon"] == 0.05)][
            ["seed", "test_accuracy", target_gap_col]
        ]
        merged = exact.merge(fair, on="seed", suffixes=("_exact", "_fair"))
        if merged.empty:
            continue

        acc_exact = merged["test_accuracy_exact"].to_numpy()
        acc_fair = merged["test_accuracy_fair"].to_numpy()
        gap_exact = merged[f"{target_gap_col}_exact"].to_numpy()
        gap_fair = merged[f"{target_gap_col}_fair"].to_numpy()

        acc_t = stats.ttest_rel(acc_exact, acc_fair)
        gap_t = stats.ttest_rel(gap_exact, gap_fair)
        try:
            acc_w = stats.wilcoxon(acc_exact, acc_fair, zero_method="wilcox")
            acc_wp = float(acc_w.pvalue)
        except ValueError:
            acc_wp = 1.0
        try:
            gap_w = stats.wilcoxon(gap_exact, gap_fair, zero_method="wilcox")
            gap_wp = float(gap_w.pvalue)
        except ValueError:
            gap_wp = 1.0

        rows.append(
            {
                "run": run_name,
                "dataset": DATASET_LABELS[ds],
                "n_pairs": int(len(merged)),
                "acc_exact_mean": float(acc_exact.mean()),
                "acc_fair_mean": float(acc_fair.mean()),
                "acc_delta_fair_minus_exact": float(acc_fair.mean() - acc_exact.mean()),
                "acc_ttest_p": float(acc_t.pvalue),
                "acc_wilcoxon_p": acc_wp,
                "gap_exact_mean": float(gap_exact.mean()),
                "gap_fair_mean": float(gap_fair.mean()),
                "gap_delta_fair_minus_exact": float(gap_fair.mean() - gap_exact.mean()),
                "gap_ttest_p": float(gap_t.pvalue),
                "gap_wilcoxon_p": gap_wp,
            }
        )
    return pd.DataFrame(rows)


def _generalization_rows(df: pd.DataFrame, run_name: str, train_col: str, test_col: str, gen_col: str) -> pd.DataFrame:
    sub = df[(df["method"] == "exact_fair") & (df["dataset"].isin(REAL_DATASETS))]
    rows: list[dict] = []
    for (ds, eps), grp in sub.groupby(["dataset", "epsilon"], dropna=False):
        rows.append(
            {
                "run": run_name,
                "dataset": DATASET_LABELS[str(ds)],
                "epsilon": float(eps),
                "train_gap_mean": float(grp[train_col].mean()),
                "train_gap_std": float(grp[train_col].std(ddof=1)),
                "test_gap_mean": float(grp[test_col].mean()),
                "test_gap_std": float(grp[test_col].std(ddof=1)),
                "gen_gap_mean": float(grp[gen_col].mean()),
                "gen_gap_std": float(grp[gen_col].std(ddof=1)),
                "test_acc_mean": float(grp["test_accuracy"].mean()),
                "test_acc_std": float(grp["test_accuracy"].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "epsilon"])


def _plot_sweep(
    gen_df: pd.DataFrame,
    *,
    dataset: str,
    run_name: str,
    out_path: Path,
) -> None:
    sub = gen_df[gen_df["dataset"] == DATASET_LABELS[dataset]].sort_values("epsilon")
    if sub.empty:
        return
    eps = sub["epsilon"].to_numpy()

    plt.figure(figsize=(10, 4))
    ax1 = plt.subplot(1, 2, 1)
    ax1.errorbar(eps, sub["train_gap_mean"], yerr=sub["train_gap_std"], marker="o", label="Train gap")
    ax1.errorbar(eps, sub["test_gap_mean"], yerr=sub["test_gap_std"], marker="s", label="Test gap")
    ax1.errorbar(eps, sub["test_acc_mean"], yerr=sub["test_acc_std"], marker="^", label="Test acc")
    ax1.set_xlabel("epsilon")
    ax1.set_title(f"{DATASET_LABELS[dataset]} ({run_name.upper()}): train/test/acc")
    ax1.grid(alpha=0.2)
    ax1.legend(frameon=False, fontsize=8)

    ax2 = plt.subplot(1, 2, 2)
    ax2.errorbar(eps, sub["gen_gap_mean"], yerr=sub["gen_gap_std"], marker="o", color="tab:red")
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xlabel("epsilon")
    ax2.set_ylabel("test - train")
    ax2.set_title(f"{DATASET_LABELS[dataset]} ({run_name.upper()}): generalization gap")
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    root = Path(__file__).resolve().parent
    dp_path = root / "outputs" / "run_revision_dp_real4_t10" / "results.csv"
    eo_path = root / "outputs" / "run_revision_eo_real4_t10_retry" / "results.csv"

    dp_df = pd.read_csv(dp_path)
    eo_df = pd.read_csv(eo_path)

    out_dir = root / "outputs" / "revision_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    dp_main = _mean_std_rows(dp_df, eps=0.05)
    eo_main = _mean_std_rows(eo_df, eps=0.05)
    dp_main.to_csv(out_dir / "dp_main_table.csv", index=False)
    eo_main.to_csv(out_dir / "eo_main_table.csv", index=False)

    status_df = pd.concat([_status_rows(dp_df, "dp"), _status_rows(eo_df, "eo")], ignore_index=True)
    status_df.to_csv(out_dir / "status_rates.csv", index=False)

    sig_df = pd.concat(
        [
            _paired_significance(dp_df, "dp", "test_dp_gap"),
            _paired_significance(eo_df, "eo", "test_eo_gap"),
        ],
        ignore_index=True,
    )
    sig_df.to_csv(out_dir / "significance.csv", index=False)

    dp_gen = _generalization_rows(
        dp_df,
        "dp",
        train_col="train_dp_gap",
        test_col="test_dp_gap",
        gen_col="dp_generalization_gap",
    )
    eo_gen = _generalization_rows(
        eo_df,
        "eo",
        train_col="train_eo_gap",
        test_col="test_eo_gap",
        gen_col="eo_generalization_gap",
    )
    dp_gen.to_csv(out_dir / "dp_generalization.csv", index=False)
    eo_gen.to_csv(out_dir / "eo_generalization.csv", index=False)

    fig_dir = root.parent / "figures" / "revision_analysis"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ds in ["adult_income", "german_credit"]:
        _plot_sweep(
            dp_gen,
            dataset=ds,
            run_name="dp",
            out_path=fig_dir / f"eps_sweep_dp_{ds}.png",
        )
        _plot_sweep(
            eo_gen,
            dataset=ds,
            run_name="eo",
            out_path=fig_dir / f"eps_sweep_eo_{ds}.png",
        )

    print(f"Saved analysis tables to: {out_dir}")
    print(f"Saved sweep figures to: {fig_dir}")


if __name__ == "__main__":
    main()
