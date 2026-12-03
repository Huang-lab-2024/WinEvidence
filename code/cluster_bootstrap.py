import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from bootstrap_confidence_intervals import percentile


METRICS = ("hit@1", "hit@5", "mrr")


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("status", "")).startswith("no_gold"):
                continue
            raw_rank = row.get("first_match_rank")
            rank = int(float(raw_rank)) if raw_rank not in (None, "") else 0
            rows.append({
                "eid": str(row["eid"]),
                "pmid": str(row["pmid"]),
                "hit@1": 1.0 if rank == 1 else 0.0,
                "hit@5": 1.0 if 1 <= rank <= 5 else 0.0,
                "mrr": 1.0 / rank if rank else 0.0,
            })
    if not rows:
        raise ValueError(f"No evaluable rows: {path}")
    return rows


def _clusters(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["pmid"]].append(row)
    return groups


def cluster_bootstrap_metrics(rows, samples, confidence, seed):
    groups = _clusters(rows)
    pmids = sorted(groups)
    rng = random.Random(seed)
    point = {metric: sum(row[metric] for row in rows) / len(rows) for metric in METRICS}
    distributions = {metric: [] for metric in METRICS}
    for _ in range(samples):
        sampled = [row for _ in pmids for row in groups[pmids[rng.randrange(len(pmids))]]]
        for metric in METRICS:
            distributions[metric].append(sum(row[metric] for row in sampled) / len(sampled))
    alpha = (1 - confidence) / 2
    return {
        metric: {
            "estimate": point[metric],
            "lower": percentile(sorted(distributions[metric]), alpha),
            "upper": percentile(sorted(distributions[metric]), 1 - alpha),
        }
        for metric in METRICS
    }


def paired_cluster_bootstrap(reference, comparator, samples, confidence, seed):
    if set(reference) != set(comparator):
        raise ValueError("Models must contain identical EIDs")
    rows = []
    for eid in sorted(reference):
        if reference[eid]["pmid"] != comparator[eid]["pmid"]:
            raise ValueError(f"PMID mismatch for {eid}")
        rows.append({
            "eid": eid,
            "pmid": reference[eid]["pmid"],
            **{metric: reference[eid][metric] - comparator[eid][metric] for metric in METRICS},
        })
    groups = _clusters(rows)
    pmids = sorted(groups)
    rng = random.Random(seed)
    point = {metric: sum(row[metric] for row in rows) / len(rows) for metric in METRICS}
    distributions = {metric: [] for metric in METRICS}
    for _ in range(samples):
        sampled = [row for _ in pmids for row in groups[pmids[rng.randrange(len(pmids))]]]
        for metric in METRICS:
            distributions[metric].append(sum(row[metric] for row in sampled) / len(sampled))
    alpha = (1 - confidence) / 2
    output = {}
    for metric in METRICS:
        values = distributions[metric]
        estimate = point[metric]
        if estimate > 0:
            retention = sum(value > 0 for value in values) / samples
        elif estimate < 0:
            retention = sum(value < 0 for value in values) / samples
        else:
            retention = sum(value == 0 for value in values) / samples
        output[metric] = {
            "difference": estimate,
            "ci_lower": percentile(sorted(values), alpha),
            "ci_upper": percentile(sorted(values), 1 - alpha),
            "direction_retention": retention,
            "tie_rate": sum(value == 0 for value in values) / samples,
        }
    return output


def main():
    parser = argparse.ArgumentParser(description="PMID-clustered bootstrap for WinEvidence configurations")
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "EVAL_CSV"), required=True)
    parser.add_argument("--reference", default="full")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()
    loaded = {name: load_rows(path) for name, path in args.model}
    if args.reference not in loaded:
        raise ValueError(f"Reference model not found: {args.reference}")
    absolute = {name: cluster_bootstrap_metrics(rows, args.samples, args.confidence, args.seed) for name, rows in loaded.items()}
    maps = {name: {row["eid"]: row for row in rows} for name, rows in loaded.items()}
    paired = {name: paired_cluster_bootstrap(maps[args.reference], rows, args.samples, args.confidence, args.seed)
              for name, rows in maps.items() if name != args.reference}
    payload = {"unit": "PMID", "reference": args.reference, "samples": args.samples,
               "confidence": args.confidence, "seed": args.seed, "absolute": absolute, "paired": paired}
    rows = []
    for name, metrics in absolute.items():
        for metric, values in metrics.items():
            rows.append({"analysis": "absolute", "model": name, "comparator": "", "metric": metric, **values})
    for name, metrics in paired.items():
        for metric, values in metrics.items():
            rows.append({"analysis": "paired", "model": args.reference, "comparator": name, "metric": metric, **values})
    out = Path(args.out_csv); out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
