"""Compare the completed 192 annotations with the remaining 208 of the same 400-item frame."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


VARIABLES = ["evidence_type", "hit", "scope_bucket", "fusion_flag", "score_bin"]


def gammaincc(a, x):
    """Regularized upper incomplete gamma (Numerical Recipes algorithms)."""
    if x < 0 or a <= 0:
        raise ValueError("invalid gamma arguments")
    if x == 0:
        return 1.0
    eps, tiny, max_iter = 3e-14, 1e-300, 10000
    gln = math.lgamma(a)
    if x < a + 1:
        ap, total, term = a, 1.0 / a, 1.0 / a
        for _ in range(max_iter):
            ap += 1; term *= x / ap; total += term
            if abs(term) < abs(total) * eps:
                break
        lower = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - lower))
    b = x + 1 - a; c = 1.0 / tiny; d = 1.0 / b; h = d
    for i in range(1, max_iter + 1):
        an = -i * (i - a); b += 2; d = an * d + b
        if abs(d) < tiny: d = tiny
        c = b + an / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d; delta = d * c; h *= delta
        if abs(delta - 1.0) < eps: break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - gln) * h))


def chi_square_test(table):
    table = np.asarray(table, dtype=float)
    expected = table.sum(axis=1)[:, None] * table.sum(axis=0)[None, :] / table.sum()
    statistic = float(np.sum((table - expected) ** 2 / expected))
    dof = (table.shape[0] - 1) * (table.shape[1] - 1)
    return statistic, gammaincc(dof / 2, statistic / 2)


def fisher_two_sided(table):
    a, b = map(int, table[0]); c, d = map(int, table[1])
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    lo, hi = max(0, c1 - r2), min(r1, c1)
    def prob(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
    observed = prob(a)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= observed + 1e-15))


def mann_whitney_normal_p(x, y):
    values = np.concatenate([x, y])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    tie_sum = 0.0; i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]: j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        t = j - i; tie_sum += t ** 3 - t; i = j
    n1, n2, n = len(x), len(y), len(values)
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    mean = n1 * n2 / 2
    variance = n1 * n2 / 12 * ((n + 1) - tie_sum / (n * (n - 1)))
    z = (abs(u - mean) - 0.5) / math.sqrt(variance) if variance else 0.0
    return math.erfc(max(0.0, z) / math.sqrt(2))


def holm(values):
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    adjusted = [0.0] * n
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (n - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def cramers_v(table):
    chi2, _ = chi_square_test(table)
    n = table.sum()
    denominator = min(table.shape[0] - 1, table.shape[1] - 1)
    return math.sqrt(chi2 / (n * denominator)) if n and denominator else 0.0


def proportion_smd(p_completed, p_remaining):
    pooled_variance = (p_completed * (1 - p_completed) + p_remaining * (1 - p_remaining)) / 2
    return (p_completed - p_remaining) / math.sqrt(pooled_variance) if pooled_variance > 0 else 0.0


def normalize_value(value, variable):
    if pd.isna(value) or str(value).strip() == "":
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        if variable == "hit":
            return "Hit" if value else "Miss"
        if variable == "fusion_flag":
            return "Fusion" if value else "Non-fusion"
        return "True" if value else "False"
    text = str(value).strip()
    if text.lower() in {"true", "1", "yes"}:
        return "Hit" if variable == "hit" else ("Fusion" if variable == "fusion_flag" else "True")
    if text.lower() in {"false", "0", "no"}:
        return "Miss" if variable == "hit" else ("Non-fusion" if variable == "fusion_flag" else "False")
    return text.upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame400", required=True)
    ap.add_argument("--completed192", required=True)
    ap.add_argument("--seed", type=int, default=20251010)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    frame = pd.read_csv(args.frame400, encoding="utf-8-sig")
    completed = pd.read_csv(args.completed192, encoding="utf-8-sig")
    frame["eid"] = frame["eid"].astype(str).str.strip()
    completed["eid"] = completed["eid"].astype(str).str.strip()
    completed_eids = set(completed["eid"])
    frame["completion_status"] = np.where(frame["eid"].isin(completed_eids), "Completed", "Not completed")

    overlap = int(frame["eid"].isin(completed_eids).sum())
    missing = sorted(completed_eids - set(frame["eid"]))
    if overlap != len(completed) or missing:
        raise ValueError(f"Completed cohort is not a subset of frame: overlap={overlap}, missing={missing[:10]}")
    remaining = len(frame) - overlap

    for variable in VARIABLES:
        frame[variable] = frame[variable].map(lambda value: normalize_value(value, variable))

    level_rows = []
    variable_rows = []
    raw_p = []
    for variable in VARIABLES:
        levels = sorted(frame[variable].unique())
        table = pd.crosstab(frame["completion_status"], frame[variable]).reindex(
            index=["Completed", "Not completed"], columns=levels, fill_value=0
        )
        if table.shape == (2, 2):
            p_value = fisher_two_sided(table.to_numpy())
            test = "Fisher exact"
        else:
            _, p_value = chi_square_test(table.to_numpy())
            test = "Pearson chi-square"
        v = cramers_v(table.to_numpy())
        max_abs_smd = 0.0
        for level in levels:
            c = int(table.loc["Completed", level]); u = int(table.loc["Not completed", level])
            pc, pu = c / overlap, u / remaining
            smd = proportion_smd(pc, pu)
            max_abs_smd = max(max_abs_smd, abs(smd))
            level_rows.append({
                "variable": variable, "level": level,
                "completed_n": c, "completed_pct": pc,
                "not_completed_n": u, "not_completed_pct": pu,
                "difference_percentage_points": 100 * (pc - pu),
                "standardized_difference": smd,
            })
        variable_rows.append({
            "variable": variable, "test": test, "p_value": p_value,
            "cramers_v": v, "max_absolute_level_smd": max_abs_smd,
        })
        raw_p.append(p_value)

    for row, adjusted in zip(variable_rows, holm(raw_p)):
        row["p_value_holm"] = adjusted
        row["imbalance_flag_abs_smd_ge_0_10"] = row["max_absolute_level_smd"] >= 0.10

    # score_final is defined only for model-hit rows in the retained frame.
    score = frame[pd.to_numeric(frame["score_final"], errors="coerce").notna()].copy()
    score["score_final"] = pd.to_numeric(score["score_final"])
    x = score.loc[score.completion_status == "Completed", "score_final"].to_numpy()
    y = score.loc[score.completion_status == "Not completed", "score_final"].to_numpy()
    pooled_sd = math.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    score_smd = (np.mean(x) - np.mean(y)) / pooled_sd if pooled_sd else 0.0
    score_p = mann_whitney_normal_p(x, y)
    score_summary = {
        "analysis_population": "Rows with non-missing score_final (model-hit stratum)",
        "completed_n": len(x), "not_completed_n": len(y),
        "completed_mean": float(np.mean(x)), "not_completed_mean": float(np.mean(y)),
        "completed_median": float(np.median(x)), "not_completed_median": float(np.median(y)),
        "standardized_mean_difference": float(score_smd),
        "mann_whitney_p_value": float(score_p),
    }

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(level_rows).to_csv(out / "completion_bias_level_details.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(variable_rows).to_csv(out / "completion_bias_variable_tests.csv", index=False, encoding="utf-8-sig")
    frame[["eid", "completion_status"] + VARIABLES + ["score_final", "window_scope"]].to_csv(
        out / "completion_status_400_eids.csv", index=False, encoding="utf-8-sig"
    )
    payload = {
        "sampling_frame_n": len(frame), "completed_n": overlap,
        "not_completed_n": len(frame) - overlap, "sampling_seed": args.seed,
        "completed_is_exact_subset": not missing and overlap == len(completed),
        "categorical_tests": variable_rows, "score_final": score_summary,
        "interpretation_threshold": "absolute standardized difference >= 0.10 indicates potentially material imbalance",
    }
    (out / "completion_bias_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Annotation-completion bias analysis", "",
        f"The retained 400-item sampling frame was generated with seed {args.seed}. All {overlap} completed annotations are present in that frame; {remaining} remained incomplete at data freeze.", "",
        f"Completion was compared between the {overlap} completed and {remaining} non-completed candidates. Standardized differences are emphasized because p-values depend strongly on sample size. An absolute level-specific standardized difference (SMD) >=0.10 is treated as a potentially material imbalance, not as a formal causal threshold.", "",
        "## Overall categorical-variable tests", "",
        "| Variable | Test | Holm P | Cramer's V | Max abs SMD | Imbalance flag |", "|---|---|---:|---:|---:|---|",
    ]
    for row in variable_rows:
        lines.append(f"| {row['variable']} | {row['test']} | {row['p_value_holm']:.4g} | {row['cramers_v']:.3f} | {row['max_absolute_level_smd']:.3f} | {'Yes' if row['imbalance_flag_abs_smd_ge_0_10'] else 'No'} |")
    lines += ["", "## Level-specific distributions", "", "| Variable | Level | Completed N (%) | Not completed N (%) | Difference, pp | SMD |", "|---|---|---:|---:|---:|---:|"]
    for row in level_rows:
        lines.append(f"| {row['variable']} | {row['level']} | {row['completed_n']} ({row['completed_pct']:.1%}) | {row['not_completed_n']} ({row['not_completed_pct']:.1%}) | {row['difference_percentage_points']:+.1f} | {row['standardized_difference']:+.3f} |")
    lines += [
        "", "## Continuous score diagnostic", "",
        f"Within the {len(score)} candidates with a defined model score, completed versus non-completed mean scores were {score_summary['completed_mean']:.2f} and {score_summary['not_completed_mean']:.2f}; SMD={score_smd:+.3f}, Mann-Whitney P={score_p:.4g}.", "",
        "## Reporting rule", "",
        f"If any prespecified stratum has |SMD| >=0.10, describe the {overlap} records as a completed subset of the randomized 400-item frame and report the imbalance; do not call the {overlap} records an independently random sample. Subgroup findings in sparsely completed strata should remain descriptive.",
    ]
    (out / "Completion_bias_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
