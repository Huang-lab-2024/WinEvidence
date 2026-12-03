import json
from collections import Counter


def load(path):
    with open(path, encoding="utf-8") as f: return {str(x["eid"]):x for line in f if line.strip() for x in [json.loads(line)]}


def compare_predictions(expected_path, actual_path):
    expected, actual = load(expected_path), load(actual_path); changes=[]
    for eid in sorted(set(expected)|set(actual)):
        a=expected.get(eid,{}).get("ranked_windows",[]); b=actual.get(eid,{}).get("ranked_windows",[])
        sig=lambda xs:[(x.get("window_span"),x.get("score_final"),x.get("score_components")) for x in xs]
        if sig(a)!=sig(b): changes.append(eid)
    return {"expected_eids":len(expected),"actual_eids":len(actual),"different_eids":len(changes),"examples":changes[:20],"exact":not changes and set(expected)==set(actual)}


def tie_stats(path):
    rows=load(path).values(); top_ties=[]; full=0
    for row in rows:
        wins=row.get("ranked_windows",[])
        if not wins: continue
        top=wins[0]["score_final"]; top_ties.append(sum(x["score_final"]==top for x in wins)); full += top==100
    return {"linked":len(top_ties),"top1_score_100":full,"top1_score_100_rate":full/len(top_ties) if top_ties else 0,"top_tie_gt1":sum(x>1 for x in top_ties),"mean_top_tie_size_in_topk":sum(top_ties)/len(top_ties) if top_ties else 0}
