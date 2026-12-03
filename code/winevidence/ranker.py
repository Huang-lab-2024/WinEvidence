import argparse, csv, hashlib, json, re
from collections import defaultdict
from pathlib import Path

from .features import evidence_score, norm, therapy_score, variant_score, variants_from_window


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def alias_map(path, field, id_field=None):
    out = {}
    for key, value in load_json(path).items():
        if isinstance(value, dict):
            canonical = value.get(field) or value.get("canon") or value.get("name")
            identity = value.get(id_field) if id_field else None
        else:
            canonical, identity = value, None
        resolved = identity or canonical
        if resolved:
            out[norm(key)] = str(resolved).upper()
            out[norm(canonical)] = str(resolved).upper()
            if identity: out[norm(identity)] = str(resolved).upper()
    return out


def variant_alias_map(path):
    out = {}
    for key, value in load_json(path).items():
        if isinstance(value, dict):
            canonical = value.get("hgvs_main") or value.get("canon") or key
            values = [key, canonical, *(value.get("aliases") or [])]
        else:
            canonical, values = value, [key, value]
        for alias in values:
            if alias: out[norm(alias)] = str(canonical)
    return out


def drug_alias_map(path):
    data = load_json(path)
    terms = list(data.get("drugs") or []) + list(data.get("class_terms") or [])
    return {norm(term): norm(term) for term in terms if norm(term)}


def key(value, aliases):
    return aliases.get(norm(value), str(value or "").strip().upper())


def split_pmids(value):
    return [x for x in re.split(r"[;,|\s]+", str(value or "").strip()) if x.isdigit()]


def candidate_id(window):
    span = window.get("span") or window.get("window_span") or []
    raw = "|".join([str(window.get("pmid", "")), *map(str, span), str(window.get("text_join") or window.get("text_window") or "")])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def load_windows(path, gene_aliases, disease_aliases, variant_aliases=None):
    by_pmid = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for order, line in enumerate(handle):
            if not line.strip(): continue
            win = json.loads(line); win["_order"] = order
            win["pmid"] = str(win.get("pmid") or "").strip()
            win["_text"] = win.get("text_join") or win.get("text_window") or win.get("text") or ""
            win["_genes_u"] = sorted({key(x.get("canon") or x.get("text"), gene_aliases) if isinstance(x, dict) else key(x, gene_aliases) for x in (win.get("genes") or win.get("gene_hits") or []) if x})
            win["_diseases_u"] = sorted({key(x.get("canon") or x.get("text"), disease_aliases) if isinstance(x, dict) else key(x, disease_aliases) for x in (win.get("diseases") or win.get("disease_hits") or []) if x})
            win["_drugs_u"] = sorted({norm(x.get("canon") or x.get("text")) if isinstance(x, dict) else norm(x) for x in (win.get("drugs") or win.get("drug_hits") or []) if x})
            win["_variant_features"] = variants_from_window(win, variant_aliases)
            win["_text_norm"] = norm(win["_text"])
            win["candidate_id"] = candidate_id(win)
            by_pmid[win["pmid"]].append(win)
    return by_pmid


def component_score(window, row, gene_aliases, disease_aliases, mode, variant_aliases=None, drug_aliases=None):
    gene = key(row.get("Gene"), gene_aliases); disease = key(row.get("Disease"), disease_aliases)
    gene_sc = 20 if gene and gene in window["_genes_u"] else (5 if window["_genes_u"] else 0)
    disease_sc = 20 if disease and disease in window["_diseases_u"] else (5 if window["_diseases_u"] else 0)
    var_sc, var_reason = variant_score(window, row.get("Variant"), variant_aliases)
    anchors = [row.get("Gene"), row.get("Variant")]
    therapy = row.get("Therapy") if row.get("Therapy") and norm(row.get("Therapy")) != "nan" else None
    ev_sc, ev_reason = evidence_score(window["_text"], row.get("Evidence Type"), anchors + ([therapy] if therapy else []))
    th_sc, th_reason = therapy_score(window, therapy, drug_aliases)
    if therapy:
        # Five equal components. Variant's 30-point scale is normalized to 20.
        scores = {"gene": gene_sc, "variant": round(var_sc * 2 / 3, 3), "disease": disease_sc, "therapy": th_sc, "evidence": round(ev_sc * 2 / 3, 3)}
    else:
        scores = {"gene": gene_sc, "variant": var_sc, "disease": disease_sc, "therapy": 0, "evidence": ev_sc}
    masks = {"no_gene":"gene", "no_variant":"variant", "no_disease":"disease", "no_therapy":"therapy", "no_evidence":"evidence"}
    if mode in masks: scores[masks[mode]] = 0
    return scores, {"variant": var_reason, "evidence": ev_reason, "therapy": th_reason}


def rank(args):
    ga = alias_map(args.gene_alias, "gene", "hgnc_id"); da = alias_map(args.disease_alias, "name", "id")
    va = variant_alias_map(args.variant_alias); drugs = drug_alias_map(args.drug_lexicon)
    windows = load_windows(args.windows, ga, da, va)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.civic_csv, encoding="utf-8-sig", newline="") as src, open(out, "w", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        required = {"EID", "Gene", "Variant", "Disease", "Evidence Type", "source"}
        missing = required - set(reader.fieldnames or [])
        if missing: raise ValueError(f"CIViC missing columns: {sorted(missing)}")
        for row in reader:
            row["Therapy"] = None if "Therapy" not in row or norm(row.get("Therapy")) in {"", "nan"} else row["Therapy"]
            candidates = []
            for pmid in split_pmids(row.get("source")):
                for win in windows.get(pmid, []):
                    scores, reasons = component_score(win, row, ga, da, args.ablation, va, drugs)
                    total = max(0, min(100, sum(scores.values())))
                    span = win.get("span") or win.get("window_span")
                    candidates.append((total, int(win.get("n_sents") or 3), win["_order"], win["candidate_id"], pmid, win, scores, reasons, span))
            candidates.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
            ranked = []
            for rank_no, (total, n_sent, _, cid, pmid, win, scores, reasons, span) in enumerate(candidates[:args.top_k], 1):
                ranked.append({"rank":rank_no,"pmid":pmid,"candidate_id":cid,"window_span":span,"n_sents":n_sent,"score_final":round(total,3),"score_components":scores,"feature_reasons":reasons,"text_window":win["_text"],"window_scope":win.get("window_scope")})
            rec = {"eid":str(row["EID"]),"pmids":split_pmids(row.get("source")),"gene":row.get("Gene"),"variant":row.get("Variant"),"disease":row.get("Disease"),"therapy":row.get("Therapy"),"therapy_present":bool(row.get("Therapy")),"evidence_type":row.get("Evidence Type"),"ranked_windows":ranked,"linked":bool(ranked)}
            rec["top1"] = ranked[0] if ranked else None
            dst.write(json.dumps(rec, ensure_ascii=False)+"\n")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--civic_csv",required=True); p.add_argument("--windows",required=True); p.add_argument("--gene_alias",required=True); p.add_argument("--variant_alias",required=True); p.add_argument("--disease_alias",required=True); p.add_argument("--drug_lexicon",required=True); p.add_argument("--out",required=True); p.add_argument("--top_k",type=int,default=5); p.add_argument("--ablation",choices=["full","no_gene","no_variant","no_disease","no_therapy","no_evidence"],default="full"); rank(p.parse_args())

if __name__ == "__main__": main()
