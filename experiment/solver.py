from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model


@dataclass(frozen=True)
class FitResult:
    status: int
    objective_value: float | None
    solve_time_s: float


def _epsilon_to_rational(epsilon: float, denom: int = 1000) -> tuple[int, int]:
    eps = float(epsilon)
    if not math.isfinite(eps):
        raise ValueError("epsilon must be finite")
    eps = max(0.0, min(1.0, eps))
    num = int(round(eps * denom))
    return num, denom


class OptimalTreeSolver:
    def __init__(
        self,
        *,
        max_depth: int,
        time_limit_s: float = 30.0,
        fairness_epsilon: float | None = None,
        fairness_mode: str = "leaf_global",
        fairness_metric: str = "dp",
        positive_class: int = 1,
    ) -> None:
        self.max_depth = int(max_depth)
        self.time_limit_s = float(time_limit_s)
        self.fairness_epsilon = fairness_epsilon
        self.fairness_mode = str(fairness_mode)
        self.fairness_metric = str(fairness_metric)
        self.positive_class = int(positive_class)

        self.num_nodes = 2 ** (self.max_depth + 1) - 1
        self.internal_nodes = list(range(2**self.max_depth - 1))
        self.leaf_nodes = list(range(2**self.max_depth - 1, self.num_nodes))

        self.tree_structure_: dict[int, int] = {}
        self.leaf_predictions_: dict[int, int] = {}
        self.fit_result_: FitResult | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, *, s: np.ndarray | None = None) -> FitResult:
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be 2D")
        if y.ndim != 1:
            raise ValueError("y must be 1D")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same number of rows")
        if not np.array_equal(X, X.astype(int)):
            raise ValueError("X must be binary int array")

        n_samples, n_features = X.shape
        classes = np.unique(y).astype(int)
        if classes.size != 2:
            raise ValueError("This solver currently supports binary classification only")
        if self.positive_class not in classes:
            raise ValueError("positive_class must be one of the labels in y")

        if self.fairness_epsilon is not None:
            if s is None:
                raise ValueError("s (sensitive attribute) is required when fairness_epsilon is set")
            s = np.asarray(s).astype(int)
            if s.shape != (n_samples,):
                raise ValueError("s must have shape (n_samples,)")
            if not set(np.unique(s)).issubset({0, 1}):
                raise ValueError("s must be binary in {0,1}")

        model = cp_model.CpModel()

        a: dict[tuple[int, int], cp_model.IntVar] = {}
        for i in self.internal_nodes:
            for j in range(n_features):
                a[i, j] = model.NewBoolVar(f"a_{i}_{j}")
            model.Add(sum(a[i, j] for j in range(n_features)) == 1)

        c: dict[tuple[int, int], cp_model.IntVar] = {}
        for i in self.leaf_nodes:
            for k in classes:
                c[i, int(k)] = model.NewBoolVar(f"c_{i}_{int(k)}")
            model.Add(sum(c[i, int(k)] for k in classes) == 1)

        z: dict[tuple[int, int], cp_model.IntVar] = {}
        for sample in range(n_samples):
            z[sample, 0] = model.NewConstant(1)
            for i in self.internal_nodes:
                left = 2 * i + 1
                right = 2 * i + 2

                goes_left = model.NewBoolVar(f"go_left_{sample}_{i}")
                goes_right = model.NewBoolVar(f"go_right_{sample}_{i}")

                model.Add(goes_left == sum(a[i, j] for j in range(n_features) if int(X[sample, j]) == 0))
                model.Add(goes_right == sum(a[i, j] for j in range(n_features) if int(X[sample, j]) == 1))

                z[sample, left] = model.NewBoolVar(f"z_{sample}_{left}")
                z[sample, right] = model.NewBoolVar(f"z_{sample}_{right}")

                model.AddBoolAnd([z[sample, i], goes_left]).OnlyEnforceIf(z[sample, left])
                model.AddBoolOr([z[sample, i].Not(), goes_left.Not()]).OnlyEnforceIf(z[sample, left].Not())

                model.AddBoolAnd([z[sample, i], goes_right]).OnlyEnforceIf(z[sample, right])
                model.AddBoolOr([z[sample, i].Not(), goes_right.Not()]).OnlyEnforceIf(z[sample, right].Not())

        is_correct: dict[int, cp_model.IntVar] = {}
        for sample in range(n_samples):
            true_class = int(y[sample])
            correct_at_leaf: list[cp_model.IntVar] = []
            for leaf in self.leaf_nodes:
                chk = model.NewBoolVar(f"chk_{sample}_{leaf}")
                model.AddBoolAnd([z[sample, leaf], c[leaf, true_class]]).OnlyEnforceIf(chk)
                model.AddBoolOr([z[sample, leaf].Not(), c[leaf, true_class].Not()]).OnlyEnforceIf(chk.Not())
                correct_at_leaf.append(chk)
            is_correct[sample] = model.NewBoolVar(f"is_correct_{sample}")
            model.Add(sum(correct_at_leaf) == is_correct[sample])

        total_correct = sum(is_correct[sample] for sample in range(n_samples))
        total_error = int(n_samples) - total_correct

        if self.fairness_epsilon is not None:
            eps_num, eps_den = _epsilon_to_rational(self.fairness_epsilon, denom=1000)
            pos_label = int(self.positive_class)

            if self.fairness_metric == "dp":
                group0 = [idx for idx in range(n_samples) if int(s[idx]) == 0]
                group1 = [idx for idx in range(n_samples) if int(s[idx]) == 1]
            elif self.fairness_metric == "eo":
                group0 = [idx for idx in range(n_samples) if int(s[idx]) == 0 and int(y[idx]) == pos_label]
                group1 = [idx for idx in range(n_samples) if int(s[idx]) == 1 and int(y[idx]) == pos_label]
            else:
                raise ValueError(f"Unknown fairness_metric: {self.fairness_metric}")
            n0 = int(len(group0))
            n1 = int(len(group1))
            if n0 == 0 or n1 == 0:
                raise ValueError("Both sensitive groups must be present in training data")

            leaf_deltas: list[cp_model.IntVar] = []
            pos0_by_leaf: list[cp_model.IntVar] = []
            pos1_by_leaf: list[cp_model.IntVar] = []
            for leaf in self.leaf_nodes:
                tot0 = model.NewIntVar(0, len(group0), f"tot0_{leaf}")
                tot1 = model.NewIntVar(0, len(group1), f"tot1_{leaf}")
                pos0 = model.NewIntVar(0, len(group0), f"pos0_{leaf}")
                pos1 = model.NewIntVar(0, len(group1), f"pos1_{leaf}")

                if group0:
                    model.Add(tot0 == sum(z[idx, leaf] for idx in group0))
                else:
                    model.Add(tot0 == 0)
                if group1:
                    model.Add(tot1 == sum(z[idx, leaf] for idx in group1))
                else:
                    model.Add(tot1 == 0)

                pos0_terms: list[cp_model.IntVar] = []
                for idx in group0:
                    pp = model.NewBoolVar(f"pp0_{idx}_{leaf}")
                    model.AddBoolAnd([z[idx, leaf], c[leaf, pos_label]]).OnlyEnforceIf(pp)
                    model.AddBoolOr([z[idx, leaf].Not(), c[leaf, pos_label].Not()]).OnlyEnforceIf(pp.Not())
                    pos0_terms.append(pp)
                pos1_terms: list[cp_model.IntVar] = []
                for idx in group1:
                    pp = model.NewBoolVar(f"pp1_{idx}_{leaf}")
                    model.AddBoolAnd([z[idx, leaf], c[leaf, pos_label]]).OnlyEnforceIf(pp)
                    model.AddBoolOr([z[idx, leaf].Not(), c[leaf, pos_label].Not()]).OnlyEnforceIf(pp.Not())
                    pos1_terms.append(pp)

                model.Add(pos0 == sum(pos0_terms) if pos0_terms else 0)
                model.Add(pos1 == sum(pos1_terms) if pos1_terms else 0)

                if self.fairness_mode == "leaf_conditional":
                    a_prod = model.NewIntVar(0, n_samples * n_samples, f"a_{leaf}")
                    b_prod = model.NewIntVar(0, n_samples * n_samples, f"b_{leaf}")
                    p_prod = model.NewIntVar(0, n_samples * n_samples, f"p_{leaf}")
                    model.AddMultiplicationEquality(a_prod, [pos0, tot1])
                    model.AddMultiplicationEquality(b_prod, [pos1, tot0])
                    model.AddMultiplicationEquality(p_prod, [tot0, tot1])

                    raw_diff = model.NewIntVar(-n_samples * n_samples, n_samples * n_samples, f"rawdiff_{leaf}")
                    model.Add(raw_diff == a_prod - b_prod)
                    diff = model.NewIntVar(0, n_samples * n_samples, f"diff_{leaf}")
                    model.AddAbsEquality(diff, raw_diff)
                    model.Add(diff * eps_den <= p_prod * eps_num)
                elif self.fairness_mode == "leaf_global":
                    raw_delta = model.NewIntVar(-n0 * n1, n0 * n1, f"rawdelta_{leaf}")
                    model.Add(raw_delta == pos0 * n1 - pos1 * n0)
                    delta = model.NewIntVar(0, n0 * n1, f"delta_{leaf}")
                    model.AddAbsEquality(delta, raw_delta)
                    leaf_deltas.append(delta)
                elif self.fairness_mode == "global":
                    pos0_by_leaf.append(pos0)
                    pos1_by_leaf.append(pos1)
                else:
                    raise ValueError(f"Unknown fairness_mode: {self.fairness_mode}")

            if self.fairness_mode == "leaf_global":
                model.Add(sum(leaf_deltas) * eps_den <= (n0 * n1) * eps_num)
            elif self.fairness_mode == "global":
                pos0_total = model.NewIntVar(0, n0, "pos0_total")
                pos1_total = model.NewIntVar(0, n1, "pos1_total")
                model.Add(pos0_total == sum(pos0_by_leaf))
                model.Add(pos1_total == sum(pos1_by_leaf))
                raw_delta = model.NewIntVar(-n0 * n1, n0 * n1, "rawdelta_global")
                model.Add(raw_delta == pos0_total * n1 - pos1_total * n0)
                delta = model.NewIntVar(0, n0 * n1, "delta_global")
                model.AddAbsEquality(delta, raw_delta)
                model.Add(delta * eps_den <= (n0 * n1) * eps_num)

        model.Minimize(total_error)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(self.time_limit_s)
        status = solver.Solve(model)

        objective_value = None
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            objective_value = float(solver.ObjectiveValue())
            self.tree_structure_.clear()
            for i in self.internal_nodes:
                for j in range(n_features):
                    if solver.Value(a[i, j]):
                        self.tree_structure_[i] = int(j)
                        break
            self.leaf_predictions_.clear()
            for leaf in self.leaf_nodes:
                for k in classes:
                    if solver.Value(c[leaf, int(k)]):
                        self.leaf_predictions_[leaf] = int(k)
                        break

        fr = FitResult(status=int(status), objective_value=objective_value, solve_time_s=float(solver.WallTime()))
        self.fit_result_ = fr
        return fr

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X).astype(int)
        n_samples = X.shape[0]
        preds = np.zeros(n_samples, dtype=int)
        internal = set(self.internal_nodes)
        for i in range(n_samples):
            node = 0
            while node in internal:
                feat = self.tree_structure_[node]
                node = 2 * node + 1 if int(X[i, feat]) == 0 else 2 * node + 2
            preds[i] = self.leaf_predictions_[node]
        return preds

    def export_tree(self) -> dict:
        return {
            "max_depth": int(self.max_depth),
            "fairness_epsilon": self.fairness_epsilon,
            "fairness_mode": self.fairness_mode,
            "fairness_metric": self.fairness_metric,
            "internal_nodes": list(self.internal_nodes),
            "leaf_nodes": list(self.leaf_nodes),
            "splits": {str(k): int(v) for k, v in self.tree_structure_.items()},
            "leaf_predictions": {str(k): int(v) for k, v in self.leaf_predictions_.items()},
            "fit": None
            if self.fit_result_ is None
            else {
                "status": int(self.fit_result_.status),
                "objective_value": self.fit_result_.objective_value,
                "solve_time_s": float(self.fit_result_.solve_time_s),
            },
        }
