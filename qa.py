"""Fresh inputs. This module does not read any frozen answer or evaluation file."""
from pathlib import Path
import argparse, csv, json, math, os, re, urllib.request
from collections import defaultdict
import retrieval as ir
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/sufe-nlp-26-autumn-project'
DEMO='What threshold gave the highest validation accuracy in the Cedar experiment?'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def request(base,key,endpoint,**body):
    if not base.startswith('https://'):raise ValueError('HTTPS required')
    req=urllib.request.Request(base.rstrip('/')+'/'+endpoint,json.dumps(body).encode(),
            {'Content-Type':'application/json','Authorization':'Bearer '+os.environ[key]})
    with urllib.request.urlopen(req,timeout=120) as response:return json.load(response)

def chat(instruction,content):
    r=request(os.getenv('DEEPSEEK_BASE','https://api.deepseek.com'),'DEEPSEEK_API_KEY',
        'chat/completions',model=os.getenv('DEEPSEEK_MODEL','deepseek-chat'),temperature=0,
        response_format={'type':'json_object'},messages=[dict(role='system',content=instruction),
        dict(role='user',content=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False))])
    return json.loads(r['choices'][0]['message']['content'])

def school(endpoint,**kw):
    return request(os.environ['QWEN_BASE'],'QWEN_API_KEY',endpoint,**kw)

def vec(texts):
    import numpy as np
    vectors=[]
    for j in range(0,len(texts),16):
        r=school('embeddings',model='Qwen3-Embedding-8B',input=texts[j:j+16])
        vectors.extend(x['embedding'] for x in sorted(r['data'],key=lambda x:x['index']))
    a=np.array(vectors,dtype=np.float32)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)

def extract(q,sources):
    # A small, transparent fallback for offline demonstration, not the online solver.
    qt=set(ir.terms(q))
    number_question=bool(re.search(r'\b(threshold|many|number|rate|percentage|value|percent|much|ratio|how long|frequency)\b',q,re.I))
    scored=[]
    for rank,(pid,text) in enumerate(sources.items()):
        context=sum(ir.idf.get(t,0) for t in qt & set(ir.terms(text)))
        for sent in re.split(r'(?<=[.!?])\s+',text):
            for clause in re.split(r'\s+(?:whereas|while|but)\s+',sent):
                overlap=qt & set(ir.terms(clause))
                if not overlap:continue
                score=sum(ir.idf.get(t,0) for t in overlap)/(1+len(clause)/550)
                # Prefer clauses containing a value when the question requests one.
                if number_question and not re.search(r'(?<![\w.])\d+(?:\.\d+)?%?',clause):
                    score*=0.2
                if number_question:
                    score+=0.35*context
                    if len(re.findall(r'(?<![\w.])\d+(?:\.\d+)?%?',clause))==1:
                        score*=1.4
                scored.append((score,-rank,pid,clause))
    if not scored:return dict(answer='unknow',pid='',quote='')
    _,_,pid,clause=max(scored)
    values=re.findall(r'(?<![\w.])\d+(?:\.\d+)?%?',clause)
    ans=clause.strip()
    if len(values)==1 and re.search(r'\b(threshold|many|number|rate|percentage|value|percent|score|much)\b',q,re.I):
        ans=values[0]
    return dict(answer=ans,pid=pid,quote=clause)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',type=Path,help='UTF-8 passage CSV for offline retrieval')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--question')
    g.add_argument('--test',action='store_true',help='all 1000 questions; --limit N takes first N')
    p.add_argument('--limit',type=int)
    p.add_argument('--live',action='store_true',help='calls DeepSeek; costs tokens')
    p.add_argument('--qwen',action='store_true',help='embed 1585 papers and rerank via gateway')
    p.add_argument('--reverse',action='store_true',help='add reverse questions and Qwen cosine')
    args=p.parse_args()
    if (args.qwen or args.reverse) and not args.live:p.error('use --live for model calls')
    if args.live and args.corpus:p.error('--corpus is for offline mode')
    if args.live:
        for key in ['DEEPSEEK_API_KEY']+(['QWEN_BASE','QWEN_API_KEY'] if args.qwen or args.reverse else []):
            if not os.getenv(key):p.error('missing '+key)
    if args.test:
        with (DATA/'test-new.csv').open(encoding='gb18030',newline='') as f:
            items=[(r['id'],r['question']) for r in csv.DictReader(f)][:args.limit]
    else:items=[('QUERY',args.question or DEMO)]
    if not items:p.error('no input')
    if args.live:
        import pipeline
        pipeline.run(items,True,args.qwen,args.reverse)
        return
    print('Retrieval demonstration only. Use python pipeline.py for the five-route DEV experiment.')
    qs=[q for _,q in items];queries=[]
    queries=[[] for _ in qs]
    corpus=read(args.corpus or DATA/'corpus.csv');lookup={r['id']:r for r in corpus}
    print('FRESH | %d passages | %d questions | %s'%(len(corpus),len(qs),'online' if args.live else 'offline BM25 + extraction'))
    ir.index(corpus,qs+[v for row in queries for v in row])
    extra=[None]*len(qs)
    out=Path(os.getenv('PAPER_QA_OUTPUT',ROOT/'output'));out.mkdir(exist_ok=True)
    tag=('live' if args.live else 'offline')+('_test' if args.test else '_query')
    with (out/(tag+'.jsonl')).open('w',encoding='utf8') as details,(out/(tag+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','answer'])
        for (i,q),rewrites,hits in zip(items,queries,extra):
            a,_=ir.full(q,rewrites)
            b,_=ir.wide(q,rewrites)
            ans,trace=extract(q,{**b,**a}),{}
            doc=lookup.get(ans['pid'],{})
            record=dict(id=i,question=q,**ans,paper=doc.get('paper'),section=doc.get('section'),
                        loc=doc.get('loc'),verified=bool(ans['quote'] and ans['quote'] in doc.get('text','')),**trace)
            print(json.dumps(record,ensure_ascii=False),file=details,flush=True)
            w.writerow([i,ans['answer']]);f.flush()
            print(i,'answer:',ans['answer'][:90],'| paper:',record['paper'],'| pid:',ans['pid'])
            if not args.test:print('Verbatim:',record['verified'],'|',ans['quote'][:220])
if __name__=='__main__':main()
