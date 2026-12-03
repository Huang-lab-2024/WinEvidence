"""Benchmark warm-cache per-EID WinEvidence ranking latency.

Static aliases and candidate windows are loaded before timing. Each timed call
performs Stage 1 scoring, gated Stage 2 reranking, nested-window deduplication,
and construction of the Top-5 response for one CIViC Evidence Item.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from run_two_stage import remove_redundant_supersets
from winevidence.features import gated_variant_rerank
from winevidence.ranker import alias_map, component_score, drug_alias_map, load_windows, variant_alias_map


def rank_one(row, windows, ga, da, va, drugs, top_k=5, rerank_top_n=20):
    base = []
    for pmid in row["pmids"]:
        for win in windows.get(str(pmid), []):
            scores, reasons = component_score(win, row, ga, da, "full", va, drugs)
            scores = dict(scores); scores["variant"] = 0
            base.append((win, str(pmid), scores, reasons, gated_variant_rerank(win, row.get("Variant"), va)))
    stage1 = []
    for win, pmid, scores, reasons, gated in base:
        score = max(0, min(100, sum(scores.values())))
        stage1.append((score, int(win.get("n_sents") or 3), win["_order"], win["candidate_id"],
                       {"win": win, "pmid": pmid, "reasons": reasons, "gated": gated}, scores))
    stage1.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    reranked = []
    for score, n_sent, order, cid, item, scores in stage1[:rerank_top_n]:
        adj, context, vreason, vgroup, vconfidence = item["gated"]
        reranked.append((score + adj, context, score, n_sent, order, cid, item, scores,
                         adj, vreason, vgroup, vconfidence))
    reranked.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], x[4], x[5]))
    reranked = remove_redundant_supersets(reranked)
    ranked = []
    for rank_no, (final, context, stage1_score, n_sent, _, cid, item, scores, adj,
                  vreason, vgroup, vconfidence) in enumerate(reranked[:top_k], 1):
        win = item["win"]; reasons = dict(item["reasons"]); reasons["variant"] = vreason
        ranked.append({"rank": rank_no, "pmid": item["pmid"], "candidate_id": cid,
                       "window_span": win.get("span") or win.get("window_span"), "n_sents": n_sent,
                       "score_final": round(final, 3), "stage1_score": round(stage1_score, 3),
                       "variant_rerank_adjustment": adj, "variant_context_tiebreak": context,
                       "variant_group": vgroup, "variant_confidence": vconfidence,
                       "score_components": scores, "feature_reasons": reasons,
                       "text_window": win["_text"], "window_scope": win.get("window_scope")})
    return ranked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--windows", required=True)
    p.add_argument("--gene-alias", required=True)
    p.add_argument("--variant-alias", required=True)
    p.add_argument("--disease-alias", required=True)
    p.add_argument("--drug-lexicon", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()

    ga = alias_map(args.gene_alias, "gene", "hgnc_id")
    da = alias_map(args.disease_alias, "name", "id")
    va = variant_alias_map(args.variant_alias)
    drugs = drug_alias_map(args.drug_lexicon)
    windows = load_windows(args.windows, ga, da, va)
    records = []
    with open(args.predictions, encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            records.append({"EID": item["eid"], "Gene": item.get("gene"), "Variant": item.get("variant"),
                            "Disease": item.get("disease"), "Therapy": item.get("therapy"),
                            "Evidence Type": item.get("evidence_type"), "pmids": item.get("pmids", [])})
    assert len(records) == 9031

    for row in records[:100]: rank_one(row, windows, ga, da, va, drugs)
    observations = []
    run_summaries = []
    for run in range(1, args.runs + 1):
        run_values = []; started = time.perf_counter()
        for row in records:
            t0 = time.perf_counter_ns(); ranked = rank_one(row, windows, ga, da, va, drugs); elapsed = (time.perf_counter_ns() - t0) / 1e6
            run_values.append(elapsed); observations.append((run, row["EID"], bool(ranked), elapsed))
        wall = time.perf_counter() - started
        run_summaries.append({"run": run, "wall_seconds": wall, "median_ms": float(np.median(run_values)),
                              "q1_ms": float(np.percentile(run_values, 25)), "q3_ms": float(np.percentile(run_values, 75)),
                              "p95_ms": float(np.percentile(run_values, 95))})

    values = np.array([x[3] for x in observations])
    summary = {"records": len(records), "runs": args.runs, "observations": len(values),
               "timed_scope": "warm-cache Stage 1 scoring, gated Stage 2 reranking, deduplication, and Top-5 response construction",
               "excluded": "resource loading, PubTator retrieval, sentence splitting, candidate generation, file/network I/O",
               "median_ms": float(np.median(values)), "q1_ms": float(np.percentile(values, 25)),
               "q3_ms": float(np.percentile(values, 75)), "p95_ms": float(np.percentile(values, 95)),
               "minimum_ms": float(values.min()), "maximum_ms": float(values.max()),
               "mean_ms": float(values.mean()), "run_summaries": run_summaries}
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "single_record_latency_observations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["run", "eid", "ranked_output_available", "latency_ms"]); w.writerows(observations)
    (out / "single_record_latency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
