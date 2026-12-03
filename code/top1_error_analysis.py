"""Reproducible Top-1 error audit for the frozen WinEvidence release.

The script separates observable diagnostic flags from a mutually exclusive
primary category.  Categories are heuristic audit labels, not independent
human gold labels; the detailed CSV keeps the evidence needed for review.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path):
    output = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                output[str(row["eid"])] = row
    return output


def as_rank(value):
    return int(float(value)) if value not in (None, "") else 0


def sentence_count(text):
    return len([x for x in re.split(r"(?<=[.!?])\s+", text or "") if x.strip()])


def normalize_variant(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def variant_in_text(variant, text):
    target = normalize_variant(variant)
    if len(target) < 3:
        return False
    compact = normalize_variant(text)
    return target in compact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_csv", required=True)
    parser.add_argument("--prediction_jsonl", required=True)
    parser.add_argument("--no_variant_eval_csv", required=True)
    parser.add_argument("--gold_csv", required=True)
    parser.add_argument("--out_detail", required=True)
    parser.add_argument("--out_summary", required=True)
    parser.add_argument("--out_report", required=True)
    args = parser.parse_args()

    eval_rows = {r["eid"]: r for r in load_csv(args.eval_csv)}
    no_variant = {r["eid"]: r for r in load_csv(args.no_variant_eval_csv)}
    gold = {r["eid"]: r for r in load_csv(args.gold_csv)}
    predictions = load_jsonl(args.prediction_jsonl)
    detail = []

    for eid, ev in eval_rows.items():
        if str(ev.get("status", "")).startswith("no_gold"):
            continue
        rank = as_rank(ev.get("first_match_rank"))
        if rank == 1:
            continue
        pred = predictions.get(eid, {})
        top1 = pred.get("top1") or ((pred.get("ranked_windows") or [{}])[0])
        meta = gold.get(eid, {})
        no_variant_rank = as_rank(no_variant.get(eid, {}).get("first_match_rank"))
        variant = pred.get("variant") or meta.get("Variant") or ""
        v_reason = ((top1.get("feature_reasons") or {}).get("variant") or {})
        match_level = str(v_reason.get("match_level", ""))
        confidence = str(top1.get("variant_confidence", ""))
        group = str(top1.get("variant_group", ""))
        adjustment = float(top1.get("variant_rerank_adjustment") or 0)
        top1_text = str(top1.get("text_window") or "")
        gold_text = str(meta.get("gold_text") or "")
        gold_span = ev.get("gold_span") or ""
        try:
            span = json.loads(gold_span) if gold_span else []
        except json.JSONDecodeError:
            span = []
        span_cross = bool(len(span) == 2 and span[0] != span[1])

        over = adjustment > 0 and no_variant_rank and (rank == 0 or no_variant_rank < rank)
        under = (
            (rank and (no_variant_rank == 0 or no_variant_rank > rank))
            or (adjustment == 0 and variant_in_text(variant, gold_text)
                and not variant_in_text(variant, top1_text))
        )
        representation = (
            confidence.lower() in {"low", "none", ""}
            and (group.lower() in {"other", "complex", "generic"}
                 or match_level in {"generic_signal", "no_match", ""})
        )
        cross_sentence = span_cross or (sentence_count(gold_text) >= 2 and int(top1.get("n_sents") or 1) == 1)
        fulltext_noise = str(top1.get("window_scope", "")).upper() == "FULLTEXT"

        # Primary label hierarchy favors direct counterfactual evidence from
        # the no-Variant ablation, then representation/cross-sentence signals.
        if over:
            primary = "Variant overestimation"
        elif under:
            primary = "Variant underestimation"
        elif representation:
            primary = "Variant representation mismatch"
        elif cross_sentence:
            primary = "Cross-sentence evidence"
        elif fulltext_noise:
            primary = "Full-text noise"
        else:
            primary = "Other entity/evidence ranking ambiguity"

        detail.append({
            "eid": eid,
            "pmid": ev.get("pmid", ""),
            "evidence_type": meta.get("evidence_type", pred.get("evidence_type", "")),
            "literature_scope": top1.get("window_scope", ""),
            "variant": variant,
            "full_rank": rank,
            "no_variant_rank": no_variant_rank,
            "top1_score": top1.get("score_final", ""),
            "top1_variant_adjustment": adjustment,
            "variant_group": group,
            "variant_confidence": confidence,
            "variant_match_level": match_level,
            "flag_variant_overestimation": int(over),
            "flag_variant_underestimation": int(under),
            "flag_variant_representation_mismatch": int(representation),
            "flag_cross_sentence_evidence": int(cross_sentence),
            "flag_fulltext_noise": int(fulltext_noise),
            "primary_error_category": primary,
            "gold_span": gold_span,
            "top1_span": json.dumps(top1.get("window_span"), ensure_ascii=False),
            "gold_text": gold_text,
            "top1_text": top1_text,
        })

    out_detail = Path(args.out_detail)
    out_detail.parent.mkdir(parents=True, exist_ok=True)
    with open(out_detail, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail[0].keys())
        writer.writeheader(); writer.writerows(detail)

    primary_counts = Counter(r["primary_error_category"] for r in detail)
    flag_fields = [x for x in detail[0] if x.startswith("flag_")]
    flag_counts = {f.removeprefix("flag_"): sum(int(r[f]) for r in detail) for f in flag_fields}
    payload = {
        "evaluated_eids": sum(not str(x.get("status", "")).startswith("no_gold") for x in eval_rows.values()),
        "top1_errors": len(detail),
        "top1_error_rate": len(detail) / sum(not str(x.get("status", "")).startswith("no_gold") for x in eval_rows.values()),
        "primary_categories_mutually_exclusive": dict(primary_counts),
        "diagnostic_flags_nonexclusive": flag_counts,
        "classification_note": "Rule-based diagnostic audit; primary labels require blinded human confirmation before inferential use.",
    }
    Path(args.out_summary).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# WinEvidence Top-1 error analysis", "",
        f"Evaluable EIDs: **{payload['evaluated_eids']}**. Top-1 errors: **{len(detail)}** "
        f"({payload['top1_error_rate']:.1%}).", "",
        "## Mutually exclusive primary categories", "",
        "| Category | N | % of Top-1 errors |", "|---|---:|---:|",
    ]
    for name, count in primary_counts.most_common():
        lines.append(f"| {name} | {count} | {count / len(detail):.1%} |")
    lines += ["", "## Non-exclusive diagnostic flags", "", "| Flag | N | % of Top-1 errors |", "|---|---:|---:|"]
    for name, count in sorted(flag_counts.items()):
        lines.append(f"| {name.replace('_', ' ')} | {count} | {count / len(detail):.1%} |")
    lines += [
        "", "## Interpretation guardrail", "",
        "The five requested mechanisms are recorded as non-exclusive flags because a single failure can involve both, for example, a complex Variant representation and full-text distractor noise. The primary category uses a fixed hierarchy, prioritizing counterfactual evidence from the no-Variant ablation. These labels are reproducible diagnostic hypotheses, not new human gold annotations; manuscript claims should either describe them as a rule-based audit or add blinded manual adjudication.",
    ]
    Path(args.out_report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
