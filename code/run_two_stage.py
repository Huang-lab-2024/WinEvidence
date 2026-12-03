import argparse, csv, json
from pathlib import Path

from winevidence.features import gated_variant_rerank, variant_rerank, variant_target_group
from winevidence.ranker import alias_map, component_score, drug_alias_map, load_windows, split_pmids, variant_alias_map


MODES=("full","ungated_variant","no_gene","no_variant","no_disease","no_evidence","no_therapy")


def select_variant_rerank(mode, gated, ungated):
    if mode == "no_variant":
        _, _, reason, group, _ = gated
        return 0, 0, reason, group, "disabled"
    return ungated if mode == "ungated_variant" else gated


def remove_redundant_supersets(ranked):
    """Keep the shortest of equally scored windows that only add surrounding text."""
    selected=[]
    for item in ranked:
        text=" ".join(item[6]["win"]["_text"].casefold().split())
        signature=(item[6]["pmid"],item[0],item[1],item[2],tuple(sorted(item[7].items())),item[8],item[10],item[11])
        if any(signature==(kept[6]["pmid"],kept[0],kept[1],kept[2],tuple(sorted(kept[7].items())),kept[8],kept[10],kept[11]) and " ".join(kept[6]["win"]["_text"].casefold().split()) in text for kept in selected):
            continue
        selected.append(item)
    return selected


def main():
    p=argparse.ArgumentParser()
    for name in ("civic_csv","windows","gene_alias","variant_alias","disease_alias","drug_lexicon","out_dir"): p.add_argument("--"+name,required=True)
    p.add_argument("--top_k",type=int,default=5);p.add_argument("--rerank_top_n",type=int,default=20)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES);args=p.parse_args()
    ga=alias_map(args.gene_alias,"gene","hgnc_id");da=alias_map(args.disease_alias,"name","id")
    va=variant_alias_map(args.variant_alias);drugs=drug_alias_map(args.drug_lexicon);windows=load_windows(args.windows,ga,da,va)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True);handles={m:open(out/f"prediction_{m}.jsonl","w",encoding="utf-8") for m in args.modes}
    masks={"no_gene":"gene","no_disease":"disease","no_evidence":"evidence","no_therapy":"therapy"}
    try:
        for row in csv.DictReader(open(args.civic_csv,encoding="utf-8-sig",newline="")):
            row["Therapy"]=None if not row.get("Therapy") or row["Therapy"].strip().lower()=="nan" else row["Therapy"]
            base=[]
            for pmid in split_pmids(row.get("source")):
                for win in windows.get(pmid,[]):
                    scores,reasons=component_score(win,row,ga,da,"full",va,drugs)
                    scores=dict(scores);scores["variant"]=0
                    gated=gated_variant_rerank(win,row.get("Variant"),va)
                    uadj,ucontext,ureason=variant_rerank(win,row.get("Variant"),va);vgroup=variant_target_group(row.get("Variant"),va)
                    ungated=(uadj,ucontext,ureason,vgroup,"ungated")
                    base.append({"pmid":pmid,"win":win,"scores":scores,"reasons":dict(reasons),"gated":gated,"ungated":ungated})
            for mode in args.modes:
                stage1=[]
                for item in base:
                    scores=dict(item["scores"])
                    if mode in masks:scores[masks[mode]]=0
                    score=max(0,min(100,sum(scores.values())))
                    w=item["win"]
                    stage1.append((score,int(w.get("n_sents") or 3),w["_order"],w["candidate_id"],item,scores))
                stage1.sort(key=lambda x:(-x[0],x[1],x[2],x[3]))
                selected=stage1[:args.rerank_top_n]
                reranked=[]
                for score,n_sent,order,cid,item,scores in selected:
                    adj,context,vreason,vgroup,vconfidence=select_variant_rerank(mode,item["gated"],item["ungated"])
                    reranked.append((score+adj,context,score,n_sent,order,cid,item,scores,adj,vreason,vgroup,vconfidence))
                reranked.sort(key=lambda x:(-x[0],-x[1],-x[2],x[3],x[4],x[5]))
                reranked=remove_redundant_supersets(reranked)
                ranked=[]
                for rank_no,(final,context,stage1_score,n_sent,_,cid,item,scores,adj,vreason,vgroup,vconfidence) in enumerate(reranked[:args.top_k],1):
                    w=item["win"]
                    reasons=dict(item["reasons"]);reasons["variant"]=vreason
                    ranked.append({"rank":rank_no,"pmid":item["pmid"],"candidate_id":cid,"window_span":w.get("span") or w.get("window_span"),"n_sents":n_sent,"score_final":round(final,3),"stage1_score":round(stage1_score,3),"variant_rerank_adjustment":adj,"variant_context_tiebreak":context,"variant_group":vgroup,"variant_confidence":vconfidence,"score_components":scores,"feature_reasons":reasons,"text_window":w["_text"],"window_scope":w.get("window_scope")})
                rec={"eid":str(row["EID"]),"pmids":split_pmids(row.get("source")),"gene":row.get("Gene"),"variant":row.get("Variant"),"disease":row.get("Disease"),"therapy":row.get("Therapy"),"therapy_present":bool(row.get("Therapy")),"evidence_type":row.get("Evidence Type"),"rerank_top_n":args.rerank_top_n,"ranked_windows":ranked,"linked":bool(ranked),"top1":ranked[0] if ranked else None}
                handles[mode].write(json.dumps(rec,ensure_ascii=False)+"\n")
    finally:
        for h in handles.values():h.close()

if __name__=="__main__":main()
