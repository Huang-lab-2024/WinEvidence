"""Portable step-by-step workflow starting from CIViC CSV and PubTator BioC XML."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
CODE=ROOT/'code'
RAW=ROOT/'data/raw'
LEX=ROOT/'data/lexicons'
ANN=ROOT/'data/annotation'
MODES=['full','no_gene','no_disease','no_evidence','no_therapy','no_variant','ungated_variant']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['check','sentences','entities','windows','rank','evaluate','lexical','medcpt','bge','evaluate-baselines','statistics','annotation','completion','errors','core','all'])
    p.add_argument('--run-dir',type=Path,default=ROOT/'runs/student01')
    args=p.parse_args(); out=args.run_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    def run(script,*items):
        command=[sys.executable,'-u',str(CODE/script),*map(str,items)]
        print('RUN',command,flush=True)
        with (out/'commands.jsonl').open('a',encoding='utf-8') as f: 
            f.write(json.dumps(command,ensure_ascii=False)+'\n')
        subprocess.run(command,cwd=ROOT,check=True)
    def evaluate(mode,pred,baseline=False):
        run('evaluate_windows.py','--gold_csv',ANN/'gold.csv','--pred_jsonl',pred,'--pred_format','baseline' if baseline else 'civic_link','--ptc_sents_jsonl',out/'sentences.jsonl','--gold_text_col','gold_text','--top_k',5,'--iou_thres',.5,'--max_gold_win',3,'--out_detail',out/f'eval_{mode}.csv')
    def action(step):
        if step=='check':
            required=[RAW/'civic.csv',RAW/'pubtator.xml',ANN/'gold.csv',*[LEX/f'{n}.json' for n in ['gene_alias','variant_alias','disease_alias','drug_lexicon']]]
            assert all(f.is_file() for f in required),'Missing packaged input'
            gold=list(csv.DictReader((ANN/'gold.csv').open(encoding='utf-8-sig')))
            assert len(gold)==199 and len({r['eid'] for r in gold})==199
            print('PASS: 199 reference records; inputs present')
        elif step=='sentences': run('split_sentences.py','--bioc_xml',RAW/'pubtator.xml','--out',out/'sentences.jsonl')
        elif step=='entities': run('align_entities.py','--sents',out/'sentences.jsonl','--genes',LEX/'gene_alias.json','--variants',LEX/'variant_alias.json','--diseases',LEX/'disease_alias.json','--drugs',LEX/'drug_lexicon.json','--no_mp','--out',out/'mentions.jsonl')
        elif step=='windows': run('build_candidate_windows.py','--sents',out/'sentences.jsonl','--mentions',out/'mentions.jsonl','--out',out/'windows.jsonl')
        elif step=='rank':
            flags=[]
            for n in ['gene_alias','variant_alias','disease_alias','drug_lexicon']: flags+=['--'+n,LEX/f'{n}.json']
            run('run_two_stage.py','--civic_csv',RAW/'civic.csv','--windows',out/'windows.jsonl',*flags,'--out_dir',out,'--top_k',5,'--rerank_top_n',20,'--modes',*MODES)
        elif step=='evaluate':
            for mode in MODES: evaluate(mode,out/f'prediction_{mode}.jsonl')
        elif step=='lexical':
            for mode,label in [('sentence','sentence'),('bm25_window','bm25')]: run('baselines/benchmark_models.py','--gold_csv',RAW/'civic.csv','--ptc_sents_jsonl',out/'sentences.jsonl','--mode',mode,'--topk',5,'--out_jsonl',out/f'prediction_{label}.jsonl')
        elif step=='medcpt': run('baselines/baseline_medcpt_retrieval.py','--civic_csv',RAW/'civic.csv','--ptc_sents_jsonl',out/'sentences.jsonl','--eid_csv',ANN/'gold.csv','--query_source_jsonl',out/'prediction_sentence.jsonl','--query_model',ROOT/'models/medcpt-query','--article_model',ROOT/'models/medcpt-article','--device','cpu','--out_jsonl',out/'prediction_medcpt.jsonl')
        elif step=='bge':
            target=out/'prediction_bge.jsonl'
            assert not target.exists(),'Output already exists; choose a new run directory for a fresh run.'
            run('baselines/baseline_bge_reranker.py','--eval_csv',out/'eval_full.csv','--query_source',out/'prediction_sentence.jsonl','--sentences',out/'sentences.jsonl','--model',ROOT/'models/bge-reranker-large','--out',target)
        elif step=='evaluate-baselines':
            for mode in ['sentence','bm25','medcpt','bge']: evaluate(mode,out/f'prediction_{mode}.jsonl',True)
        elif step=='statistics':
            flags=[]
            for mode in MODES+['sentence','bm25','medcpt','bge']: flags+=['--model',mode,out/f'eval_{mode}.csv']
            run('cluster_bootstrap.py',*flags,'--samples',10000,'--seed',20260914,'--out_csv',out/'cluster_bootstrap.csv','--out_json',out/'cluster_bootstrap.json')
            flags=[]
            for label,mode in [('WinEvidence','full'),('Sentence','sentence'),('BM25','bm25'),('MedCPT','medcpt'),('BGE','bge')]: flags+=['--model',label,out/f'eval_{mode}.csv']
            run('evaluate_subgroups.py','--civic_csv',RAW/'civic.csv','--ptc_sents_jsonl',out/'sentences.jsonl',*flags,'--out_dir',out/'subgroups')
        elif step=='annotation': run('analyze_annotation_agreement.py','--input_xlsx',ANN/'annotation_reworked.xlsx','--out_dir',out/'agreement')
        elif step=='completion': run('analyze_completion_bias.py','--frame400',ANN/'sampling_frame400.csv','--completed192',ANN/'gold.csv','--out_dir',out/'completion_bias')
        elif step=='errors': run('top1_error_analysis.py','--eval_csv',out/'eval_full.csv','--prediction_jsonl',out/'prediction_full.jsonl','--no_variant_eval_csv',out/'eval_no_variant.csv','--gold_csv',ANN/'gold.csv','--out_detail',out/'errors.csv','--out_summary',out/'errors.json','--out_report',out/'errors.md')
    steps=['check','sentences','entities','windows','rank','evaluate']
    if args.step=='all': steps+=['lexical','medcpt','bge','evaluate-baselines','statistics','annotation','completion','errors']
    elif args.step!='core': steps=[args.step]
    for step in steps: action(step)

if __name__=='__main__': main()
