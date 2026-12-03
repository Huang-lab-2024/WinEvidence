import argparse, csv, json, re
from collections import defaultdict
from pathlib import Path


def norm(value):
    return re.sub(r"\s+", " ", str(value or "").strip())


def variant_class(value):
    raw = norm(value)
    s = raw.lower()
    # Order is intentional and mutually exclusive: specific molecular events
    # precede broad event labels.
    if re.search(r"(?:^|[\s(])(?:p\.)?[a-z]\d{1,6}[a-z*](?:$|[\s)])", s) and not re.search(r"fs|dup|del|ins|_", s):
        return "simple_protein_substitution"
    if re.search(r"frameshift|fs(?:\*?\d+)?", s):
        return "frameshift"
    if re.search(r"splice", s) or re.search(r"c\.\d+[+-]\d+", s):
        return "splice_site"
    if re.search(r"fusion|rearrang|translocat|::", s):
        return "fusion_or_rearrangement"
    if re.search(r"amplification|copy[- ]?number|\bcnv\b", s):
        return "copy_number_amplification"
    if re.search(r"exon", s) and re.search(r"delet|\bdel\b", s):
        return "exon_deletion"
    if re.search(r"deletion|duplication|insertion|\bdel\b|\bdup\b|\bins\b|_", s):
        return "indel_or_complex_hgvs"
    if re.search(r"expression|overexpression|underexpression", s):
        return "expression"
    if re.search(r"loss[- ]?of[- ]?function|gain[- ]?of[- ]?function|null|methylation", s):
        return "functional_or_epigenetic"
    if re.search(r"mutation|alteration|variant", s):
        return "generic_variant"
    return "other"


def evidence_bucket(value):
    s = norm(value).upper()
    for key in ("PREDICTIVE", "PROGNOSTIC", "DIAGNOSTIC", "PREDISPOSING", "FUNCTIONAL", "ONCOGENIC"):
        if s.startswith(key[:-1]) or s.startswith(key):
            return key
    return s or "UNKNOWN"


def l1_l2_variant_group(value):
    """Legacy pre-specified CIViC-name grouping used by the original project."""
    s = norm(value)
    patterns = [
        r"(?i)\bexon\s*\d+\b",
        r"(?i)\b(amplification|copy number gain|overexpression|deletion|duplication|insertion|methylation|frameshift|loss[-\s]?of[-\s]?function|mutation)\b",
        r"\b[A-Z]\d{1,5}\b",
        r"(?i)\bfusion\b|::",
        r"(?i)c\.",
        r"(?i)splice",
    ]
    return "L2-friendly" if any(re.search(pattern, s) for pattern in patterns) else "L1 (exact)"


def fusion_status(value):
    s = norm(value)
    return "Fusion" if re.search(r"(?i)fusion|rearrang|translocat|::", s) else "Non-fusion"


def split_pmids(value):
    return [part for part in re.split(r"[;,|\s]+", norm(value)) if part.isdigit()]


def load_pmid_scopes(path):
    scopes = defaultdict(set)
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid sentence JSON at line {line_number}: {exc}") from exc
            pmid = norm(row.get("pmid"))
            scope = norm(row.get("scope") or row.get("window_scope")).upper()
            if pmid and scope:
                scopes[pmid].add(scope)
    return scopes


def literature_scope(pmid_value, pmid_scopes):    #abstract还是fulltext-enabled
    pmids = split_pmids(pmid_value)
    observed = set()
    for pmid in pmids:
        observed.update(pmid_scopes.get(pmid, set()))
    if "FULLTEXT" in observed:
        return "Fulltext-enabled"
    if "ABSTRACT" in observed:
        return "Abstract-only"
    return "Unknown"


def match_rank(row):
    value = row.get("first_match_rank")
    return int(float(value)) if value not in (None, "") else 0


def load_eval(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return {str(row["eid"]): row for row in csv.DictReader(handle) if not str(row.get("status", "")).startswith("no_gold")}


def summarize(records, group_field, model):
    groups = defaultdict(list)
    for row in records:
        groups[row[group_field]].append(row)
    output = []
    for group, rows in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        ranks = [row["rank"] for row in rows]
        n = len(ranks)
        output.append({
            "model": model,
            "group_dimension": group_field,
            "group": group,
            "n": n,
            "hit@1": sum(rank == 1 for rank in ranks) / n,
            "hit@5": sum(1 <= rank <= 5 for rank in ranks) / n,
            "mrr": sum((1 / rank if rank else 0) for rank in ranks) / n,
            "miss_n": sum(rank == 0 for rank in ranks),
        })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--civic_csv", required=True)
    parser.add_argument("--ptc_sents_jsonl", required=True)
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "EVAL_CSV"), required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    with open(args.civic_csv, encoding="utf-8-sig", newline="") as handle:
        civic = {str(row["EID"]): row for row in csv.DictReader(handle)}
    pmid_scopes = load_pmid_scopes(args.ptc_sents_jsonl) 

    all_rows = []
    detail = []
    for model_name, eval_path in args.model:
        evaluation = load_eval(eval_path)
        records = []
        for eid, eval_row in evaluation.items():
            source = civic.get(eid)
            if source is None:
                raise KeyError(f"EID absent from CIViC CSV: {eid}")
            record = {
                "model": model_name,
                "eid": eid,
                "evidence_type": evidence_bucket(source.get("Evidence Type")),
                "variant_class": variant_class(source.get("Variant")),
                "variant_grounding_group": l1_l2_variant_group(source.get("Variant")),
                "fusion_status": fusion_status(source.get("Variant")),
                "literature_scope": literature_scope(source.get("source"), pmid_scopes),
                "variant": source.get("Variant", ""),
                "rank": match_rank(eval_row),
            }
            records.append(record); detail.append(record)
        all_rows.extend(summarize(records, "evidence_type", model_name))
        all_rows.extend(summarize(records, "variant_grounding_group", model_name))
        all_rows.extend(summarize(records, "fusion_status", model_name))
        all_rows.extend(summarize(records, "literature_scope", model_name))

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["model", "group_dimension", "group", "n", "hit@1", "hit@5", "mrr", "miss_n"]
    with open(out_dir / "performance_by_evidence_type_and_variant_class.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(all_rows)
    with open(out_dir / "subgroup_eid_detail.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "eid", "evidence_type", "variant_grounding_group", "fusion_status", "literature_scope", "variant_class", "variant", "rank"]); writer.writeheader(); writer.writerows(detail)
    metadata = {
        "evaluated_per_model": {name: len(load_eval(path)) for name, path in args.model},
        "variant_class_precedence": ["simple_protein_substitution", "frameshift", "splice_site", "fusion_or_rearrangement", "copy_number_amplification", "exon_deletion", "indel_or_complex_hgvs", "expression", "functional_or_epigenetic", "generic_variant", "other"],
        "main_dimensions": ["evidence_type", "variant_grounding_group", "fusion_status", "literature_scope"],
        "scope_definition": "Fulltext-enabled if any formal sentence for the source PMID has scope FULLTEXT; otherwise Abstract-only if ABSTRACT is present; otherwise Unknown.",
        "variant_grounding_definition": "Legacy pre-specified CIViC-name grouping: L2-friendly if exon/event/short-position/fusion/c./splice pattern is present; otherwise L1 (exact).",
        "note": "Groups are mutually exclusive. Small-N groups are descriptive and should not support inferential claims.",
    }
    (out_dir / "subgroup_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    supplementary = []
    for model_name, eval_path in args.model:
        evaluation = load_eval(eval_path)
        records = []
        for eid, eval_row in evaluation.items():
            source = civic[eid]
            records.append({"variant_class": variant_class(source.get("Variant")), "rank": match_rank(eval_row)})
        supplementary.extend(summarize(records, "variant_class", model_name))
    with open(out_dir / "supplementary_detailed_variant_classes.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(supplementary)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
