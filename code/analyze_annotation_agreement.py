"""Publication-oriented inter-annotator agreement audit for CIViC annotations."""
import argparse
import json
import math
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def read_annotations(path, sheet=None):
    with pd.ExcelFile(path) as book:
        if sheet is None:
            sheet = "Annotation Data Summary" if "Annotation Data Summary" in book.sheet_names else "标注数据汇总表"
        data = book.parse(sheet)
    return data.rename(columns={
        "No.": "序号", "Evidence Type": "证据类型",
        "Annotator A Score": "标注员A评分", "Annotator B Score": "标注员B评分",
        "Annotator A Evidence Window": "标注员A证据窗口",
        "Annotator B Evidence Window": "标注员B证据窗口",
        "Score Consistency": "评分一致性", "Window Consistency": "窗口一致性",
    })


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def percentile(values, p):
    values = sorted(x for x in values if np.isfinite(x))
    if not values:
        return float("nan")
    pos = (len(values) - 1) * p
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def pearson(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return ranks


def weighted_kappa(x, y, mode="quadratic"):
    categories = sorted(set(x) | set(y))
    if len(categories) < 2:
        return float("nan")
    index = {v: i for i, v in enumerate(categories)}
    k = len(categories)
    observed = np.zeros((k, k), dtype=float)
    for a, b in zip(x, y):
        observed[index[a], index[b]] += 1
    observed /= observed.sum()
    row, col = observed.sum(axis=1), observed.sum(axis=0)
    expected = np.outer(row, col)
    weights = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            distance = abs(i - j) / (k - 1)
            weights[i, j] = distance if mode == "linear" else distance ** 2
    denominator = float((weights * expected).sum())
    return 1 - float((weights * observed).sum()) / denominator if denominator else float("nan")


def unweighted_kappa(x, y):
    categories = sorted(set(x) | set(y))
    po = float(np.mean(x == y))
    pa = Counter(x); pb = Counter(y); n = len(x)
    pe = sum(pa[c] * pb[c] for c in categories) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def icc_two_way(x, y, absolute=True, average=False):
    data = np.column_stack([x, y]).astype(float)
    n, k = data.shape
    if n < 2:
        return float("nan")
    grand = data.mean(); row_means = data.mean(axis=1); col_means = data.mean(axis=0)
    msr = k * np.sum((row_means - grand) ** 2) / (n - 1)
    msc = n * np.sum((col_means - grand) ** 2) / (k - 1)
    residual = data - row_means[:, None] - col_means[None, :] + grand
    mse = np.sum(residual ** 2) / ((n - 1) * (k - 1))
    if absolute:
        if average:
            denominator = msr + (msc - mse) / n
        else:
            denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    else:
        denominator = msr if average else msr + (k - 1) * mse
    return float((msr - mse) / denominator) if denominator else float("nan")


def score_metrics(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    diff = y - x; abs_diff = np.abs(diff)
    return {
        "n_pairs": len(x),
        "exact_agreement": float(np.mean(diff == 0)),
        "within_10_points": float(np.mean(abs_diff <= 10)),
        "within_20_points": float(np.mean(abs_diff <= 20)),
        "mean_absolute_difference": float(np.mean(abs_diff)),
        "median_absolute_difference": float(np.median(abs_diff)),
        "mean_bias_B_minus_A": float(np.mean(diff)),
        "sd_difference": float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan"),
        "loa_lower": float(np.mean(diff) - 1.96 * np.std(diff, ddof=1)) if len(diff) > 1 else float("nan"),
        "loa_upper": float(np.mean(diff) + 1.96 * np.std(diff, ddof=1)) if len(diff) > 1 else float("nan"),
        "pearson_r": pearson(x, y),
        "spearman_rho": pearson(rankdata(x), rankdata(y)),
        "cohen_kappa_unweighted": unweighted_kappa(x, y),
        "cohen_kappa_linear_weighted": weighted_kappa(x, y, "linear"),
        "cohen_kappa_quadratic_weighted": weighted_kappa(x, y, "quadratic"),
        "icc_a1_absolute_single": icc_two_way(x, y, True, False),
        "icc_c1_consistency_single": icc_two_way(x, y, False, False),
        "icc_a2_absolute_mean": icc_two_way(x, y, True, True),
        "icc_c2_consistency_mean": icc_two_way(x, y, False, True),
    }


def bootstrap_score(x, y, samples, seed):
    rng = random.Random(seed); n = len(x)
    keys = ["exact_agreement", "within_10_points", "mean_absolute_difference",
            "cohen_kappa_quadratic_weighted", "icc_a1_absolute_single"]
    distributions = {k: [] for k in keys}
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        m = score_metrics(x[idx], y[idx])
        for key in keys:
            if np.isfinite(m[key]): distributions[key].append(m[key])
    return {key: {"lower": percentile(values, .025), "upper": percentile(values, .975)}
            for key, values in distributions.items()}


def norm_text(value):
    if pd.isna(value): return ""
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return "" if text in {"无", "none", "nan", "n/a", "na"} else text


def tokens(value):
    return re.findall(r"[a-z0-9]+", norm_text(value))


# Bootstrap resampling repeatedly compares the same pairs of texts.
@lru_cache(maxsize=512)
def window_pair(a, b):
    na, nb = norm_text(a), norm_text(b)
    if not na or not nb:
        return None
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    overlap = sum((ca & cb).values()); total_a, total_b = sum(ca.values()), sum(cb.values())
    precision = overlap / total_b if total_b else 0
    recall = overlap / total_a if total_a else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    union = sum((ca | cb).values())
    return {
        "exact": float(na == nb),
        "token_f1": f1,
        "token_jaccard": overlap / union if union else 0,
        "character_similarity": SequenceMatcher(None, na, nb).ratio(),
        "containment": float(na in nb or nb in na),
    }


def window_metrics(frame):
    pairs = [window_pair(a, b) for a, b in zip(frame["标注员A证据窗口"], frame["标注员B证据窗口"])]
    pairs = [p for p in pairs if p is not None]
    if not pairs:
        return {"n_pairs": 0}
    return {
        "n_pairs": len(pairs),
        "exact_text_agreement": float(np.mean([p["exact"] for p in pairs])),
        "mean_token_f1": float(np.mean([p["token_f1"] for p in pairs])),
        "median_token_f1": float(np.median([p["token_f1"] for p in pairs])),
        "token_f1_ge_0_50": float(np.mean([p["token_f1"] >= .5 for p in pairs])),
        "token_f1_ge_0_80": float(np.mean([p["token_f1"] >= .8 for p in pairs])),
        "mean_token_jaccard": float(np.mean([p["token_jaccard"] for p in pairs])),
        "mean_character_similarity": float(np.mean([p["character_similarity"] for p in pairs])),
        "containment_rate": float(np.mean([p["containment"] for p in pairs])),
    }


def bootstrap_window(frame, samples, seed):
    valid = frame[["标注员A证据窗口", "标注员B证据窗口"]].dropna()
    valid = valid[[bool(norm_text(a)) and bool(norm_text(b)) for a, b in zip(valid.iloc[:, 0], valid.iloc[:, 1])]]
    rng = random.Random(seed); n = len(valid)
    keys = ["exact_text_agreement", "mean_token_f1", "token_f1_ge_0_50", "token_f1_ge_0_80"]
    dist = {k: [] for k in keys}
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        m = window_metrics(valid.iloc[idx])
        for key in keys: dist[key].append(m[key])
    return {key: {"lower": percentile(v, .025), "upper": percentile(v, .975)} for key, v in dist.items()}


def analyze_subset(frame, group_dimension, group, samples, seed):
    a, b = numeric(frame["标注员A评分"]), numeric(frame["标注员B评分"])
    mask = a.notna() & b.notna(); x, y = a[mask].to_numpy(), b[mask].to_numpy()
    score = score_metrics(x, y) if len(x) else {"n_pairs": 0}
    score_ci = bootstrap_score(x, y, samples, seed) if len(x) >= 10 and samples > 0 else {}
    window = window_metrics(frame)
    window_ci = bootstrap_window(frame, samples, seed + 1) if window.get("n_pairs", 0) >= 10 and samples > 0 else {}
    output = {"group_dimension": group_dimension, "group": group, "n_records": len(frame)}
    output.update({f"score_{k}": v for k, v in score.items()})
    for key, ci in score_ci.items():
        output[f"score_{key}_ci_lower"] = ci["lower"]; output[f"score_{key}_ci_upper"] = ci["upper"]
    output.update({f"window_{k}": v for k, v in window.items()})
    for key, ci in window_ci.items():
        output[f"window_{key}_ci_lower"] = ci["lower"]; output[f"window_{key}_ci_upper"] = ci["upper"]
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_xlsx", required=True)
    ap.add_argument("--sheet", help="Worksheet name (auto-detect English or Chinese by default)")
    ap.add_argument("--bootstrap_samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    data = read_annotations(args.input_xlsx, args.sheet)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    subsets = [analyze_subset(data, "overall", "All", args.bootstrap_samples, args.seed)]
    review_group = ["审核组"] if "审核组" in data else []
    for dim in [*review_group, "证据类型"]:
        for i, (name, frame) in enumerate(data.groupby(dim, dropna=False)):
            # Subgroup estimates are descriptive; bootstrap CIs are reserved for
            # the prespecified overall analysis to avoid unstable small-stratum
            # inference and excessive repeated computation.
            subsets.append(analyze_subset(frame, dim, str(name), 0, args.seed + 100 + i))
    result = pd.DataFrame(subsets)
    result.to_csv(out / "agreement_metrics_overall_by_group_and_type.csv", index=False, encoding="utf-8-sig")

    # Row-level audit of score/window definitions and recorded flags.
    audit = data[["序号", *review_group, "EID", "证据类型", "标注员A评分", "标注员B评分", "评分一致性",
                  "标注员A证据窗口", "标注员B证据窗口", "窗口一致性"]].copy()
    a, b = numeric(audit["标注员A评分"]), numeric(audit["标注员B评分"])
    audit["numeric_score_pair"] = a.notna() & b.notna()
    audit["score_exact_recomputed"] = np.where(audit["numeric_score_pair"], a == b, np.nan)
    audit["score_abs_difference"] = np.where(audit["numeric_score_pair"], np.abs(a - b), np.nan)
    wpairs = [window_pair(x, y) for x, y in zip(audit["标注员A证据窗口"], audit["标注员B证据窗口"])]
    audit["window_pair_available"] = [p is not None for p in wpairs]
    audit["window_exact_recomputed"] = [p["exact"] if p else np.nan for p in wpairs]
    audit["window_token_f1"] = [p["token_f1"] if p else np.nan for p in wpairs]
    audit.to_csv(out / "agreement_row_level_audit.csv", index=False, encoding="utf-8-sig")

    flags = {"是": True, "否": False, "Yes": True, "No": False}
    recorded_score = data["评分一致性"].map(flags)
    recorded_window = data["窗口一致性"].map(flags)
    score_valid = recorded_score.notna() & a.notna() & b.notna()
    recorded_score_bool = recorded_score.eq(True)
    recorded_window_bool = recorded_window.eq(True)
    exact_window = pd.Series([bool(p["exact"]) if p else np.nan for p in wpairs])
    window_valid = recorded_window.notna() & exact_window.notna()
    qc = {
        "records": len(data), "numeric_score_pairs": int((a.notna() & b.notna()).sum()),
        "window_text_pairs": int(sum(p is not None for p in wpairs)),
        "recorded_score_flag_available": int(recorded_score.notna().sum()),
        "recorded_window_flag_available": int(recorded_window.notna().sum()),
        "recorded_score_yes_but_raw_scores_unequal": int((score_valid & recorded_score_bool & (a != b)).sum()),
        "recorded_score_no_but_raw_scores_equal": int((score_valid & ~recorded_score_bool & (a == b)).sum()),
        "recorded_window_yes_but_raw_text_not_exact": int((window_valid & recorded_window_bool & ~exact_window.astype(bool)).sum()),
        "recorded_window_no_but_raw_text_exact": int((window_valid & ~recorded_window_bool & exact_window.astype(bool)).sum()),
        "note": "Recorded yes/no fields are reviewer/adjudication flags and are not interchangeable with recomputed raw inter-rater agreement.",
    }
    (out / "agreement_qc_summary.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    overall = result.iloc[0].dropna().to_dict()
    payload = {"input": args.input_xlsx, "bootstrap_samples": args.bootstrap_samples, "seed": args.seed,
               "overall": overall, "quality_control": qc,
               "recommended_primary_metrics": ["Exact score agreement", "Quadratic-weighted Cohen kappa", "ICC(A,1)", "Mean absolute score difference", "Window exact agreement", "Mean token F1"],
               "not_applicable": ["Fleiss kappa (only two raters per item)", "Kappa on free-text window identities (sparse unique labels)", "Post-adjudication final-score agreement (not independent)"]}
    (out / "agreement_publication_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
