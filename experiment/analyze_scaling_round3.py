from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RUN_CANDIDATES = {
    300: ["run_scaling_dp_n300_d23_s3"],
    600: ["run_scaling_dp_n600_d23_s3"],
    1200: ["run_scaling_dp_n1200_d23_s3_t60", "run_scaling_dp_n1200_d23_s3"],
}

REAL_DATASETS = ["adult_income", "german_credit", "compas_two_year", "bank_marketing"]
DATASET_LABELS = {
    "adult_income": "Adult",
    "german_credit": "German",
    "compas_two_year": "COMPAS",
    "bank_marketing": "Bank",
}
METHOD_LABELS = {"exact": "Exact", "exact_fair": "Exact-Fair"}


def _load_all(root: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for n_train, candidates in RUN_CANDIDATES.items():
        chosen = None
        for run_name in candidates:
            csv_path = root / "outputs" / run_name / "results.csv"
            if csv_path.exists():
                chosen = csv_path
                break
        if chosen is None:
            continue
        df = pd.read_csv(chosen)
        df["n_train_cap"] = int(n_train)
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _runtime_summary(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["method"].isin(["exact", "exact_fair"]) & (df["depth"].isin([2, 3])) & (df["dataset"].isin(REAL_DATASETS))]
    out = (
        sub.groupby(["dataset", "depth", "method", "n_train_cap"], dropna=False)[
            ["runtime_s", "test_accuracy", "test_dp_gap"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    out.columns = [
        "dataset",
        "depth",
        "method",
        "n_train_cap",
        "runtime_mean",
        "runtime_std",
        "acc_mean",
        "acc_std",
        "dp_mean",
        "dp_std",
    ]
    out["dataset_label"] = out["dataset"].map(DATASET_LABELS)
    out["method_label"] = out["method"].map(METHOD_LABELS)
    return out


def _status_summary(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[
        (df["method"] == "exact_fair")
        & (df["depth"].isin([2, 3]))
        & (df["dataset"].isin(REAL_DATASETS))
        & (df["epsilon"] == 0.05)
    ].copy()
    if sub.empty:
        return sub
    out = (
        sub.groupby(["dataset", "depth", "n_train_cap"], dropna=False)["fit_status"]
        .value_counts(normalize=True)
        .rename("rate")
        .reset_index()
    )
    pivot = (
        out.pivot_table(
            index=["dataset", "depth", "n_train_cap"],
            columns="fit_status",
            values="rate",
            fill_value=0.0,
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    for col, name in [(4, "opt_rate"), (2, "feas_rate"), (3, "infeas_rate"), (-1, "error_rate")]:
        if col not in pivot.columns:
            pivot[col] = 0.0
        pivot[name] = pivot[col]
    keep = ["dataset", "depth", "n_train_cap", "opt_rate", "feas_rate", "infeas_rate", "error_rate"]
    return pivot[keep]


def _plot_runtime_scaling(runtime_df: pd.DataFrame, out_dir: Path) -> None:
    if runtime_df.empty:
        return
    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
        }
    )
    for depth in [2, 3]:
        sub = runtime_df[runtime_df["depth"] == depth]
        if sub.empty:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=False)
        axes = axes.flatten()
        for i, ds in enumerate(REAL_DATASETS):
            ax = axes[i]
            dsub = sub[sub["dataset"] == ds]
            for method in ["exact", "exact_fair"]:
                msub = dsub[dsub["method"] == method].sort_values("n_train_cap")
                if msub.empty:
                    continue
                ax.errorbar(
                    msub["n_train_cap"],
                    msub["runtime_mean"],
                    yerr=msub["runtime_std"].fillna(0.0),
                    marker="o",
                    linewidth=2.0,
                    capsize=4,
                    label=METHOD_LABELS[method],
                )
            ax.set_title(DATASET_LABELS[ds])
            ax.set_xlabel("Train sample cap (n)")
            ax.set_ylabel("Runtime (s)")
            ax.grid(alpha=0.25, linestyle="--")
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=2,
                frameon=False,
            )
        plt.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_dir / f"runtime_scaling_depth{depth}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


def _plot_fair_status(status_df: pd.DataFrame, out_dir: Path) -> None:
    if status_df.empty:
        return
    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
        }
    )
    for depth in [2, 3]:
        sub = status_df[status_df["depth"] == depth]
        if sub.empty:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
        axes = axes.flatten()
        for i, ds in enumerate(REAL_DATASETS):
            ax = axes[i]
            dsub = sub[sub["dataset"] == ds].sort_values("n_train_cap")
            if dsub.empty:
                continue
            ax.plot(dsub["n_train_cap"], dsub["opt_rate"], marker="o", linewidth=2.0, label="Optimal")
            ax.plot(dsub["n_train_cap"], dsub["feas_rate"], marker="s", linewidth=2.0, label="Feasible")
            ax.plot(dsub["n_train_cap"], dsub["infeas_rate"], marker="^", linewidth=2.0, label="Infeasible")
            ax.set_title(DATASET_LABELS[ds])
            ax.set_xlabel("Train sample cap (n)")
            ax.set_ylabel("Rate")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.25, linestyle="--")
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=3,
                frameon=False,
            )
        plt.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_dir / f"status_scaling_depth{depth}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs" / "revision_round3_scaling"
    fig_dir = root.parent / "figures" / "revision_round3_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = _load_all(root)
    if df.empty:
        print("No scaling runs found. Nothing to analyze.")
        return

    runtime_df = _runtime_summary(df)
    status_df = _status_summary(df)

    runtime_df.to_csv(out_dir / "runtime_scaling_summary.csv", index=False)
    status_df.to_csv(out_dir / "status_scaling_summary.csv", index=False)

    _plot_runtime_scaling(runtime_df, fig_dir)
    _plot_fair_status(status_df, fig_dir)
    print(f"Saved scaling analysis to: {out_dir}")
    print(f"Saved scaling figures to: {fig_dir}")


if __name__ == "__main__":
    main()
