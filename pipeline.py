"""Run the original DEV retrieval branches with recorded or live model calls."""
import argparse, json, csv, random, hashlib, math, re, os
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import retrieval as ir
import qa
from main import DATA, OUT, rows, load, require

PROMPT=load('prompts.json')
def digest(q,sources):
    return hashlib.sha256(json.dumps([q,sources],ensure_ascii=False).encode()).hexdigest()

def pack(q,rewrites,fn,i):
    src,ranks=fn(q,rewrites)
    return dict(id=i,question=q,sources=src,ranks=ranks)

def model_answer(tag,p):
    body=p['question']+'\n\n'+'\n'.join(f'[{pid}] {v}' for pid,v in p['sources'].items())
    x=qa.chat(PROMPT[tag],body)
    return dict(answer=str(x['answer']).strip(),pid=str(x.get('pid','')),quote=x.get('quote',''))

def adjudicate(i,q,ab,answers,cached):
    norm=lambda x:' '.join(re.findall(r'[\w%]+',x.casefold()))
    order=[0,1]
    random.Random(i).shuffle(order)
    sources={}
    for p,r in zip(ab,answers):
        if r.get('pid') in p['sources']:sources[r['pid']]=p['sources'][r['pid']]
        for pid,text in list(p['sources'].items())[:5]:sources.setdefault(pid,text)
    winner=1
    verdict={}; ok=False
    if norm(answers[0]['answer'])!=norm(answers[1]['answer']):
        options=[dict(option=str(j+1),answer=answers[k]['answer'],pid=answers[k].get('pid'),
                      quote=answers[k].get('quote')) for j,k in enumerate(order)]
        verdict=cached if cached is not None else qa.chat(PROMPT['ensemble'],dict(question=q,options=options,passages=sources))
        c=int(verdict.get('choice',0))
        quote=verdict.get('quote')
        ok=bool(quote and quote in sources.get(str(verdict.get('pid')),''))
        if ok and c in [1,2] and norm(answers[order[c-1]]['answer']) not in ('unknown','unknow'):
            winner=order[c-1]
    return dict(order=order,judgment=verdict,verified=ok,winner='AB'[winner],answer=answers[winner]['answer'])

def dense(corpus,B,C,cache):
    papers=defaultdict(list)
    byid={x['id']:x for x in corpus}
    for r in corpus:papers[r['paper']].append(r)
    ids=sorted(papers)
    if cache is None:
        texts=[]
        for key in ids:
            group=papers[key]
            d=next((r for r in group if r['section'].strip().lower() in ('abstract','summary')),group[0])
            texts.append((' '+d['text'])[:2300])
        texts.extend('Instruct: Retrieve the NLP research paper that directly answers this specific question.\nQuery: '+p['question'] for p in B)
        matrix=qa.vec(texts)
    else:
        matrix=np.load('frozen/embeddings.npz',allow_pickle=False)['vectors']
    sim=matrix[len(ids):]@matrix[:len(ids)].T
    for ix,(b,c) in enumerate(zip(B,C)):
        q=b['question'];i=b['id']
        top=[ids[int(j)] for j in np.argsort(-sim[ix])[:7]]
        tokens=set(ir.terms(q));hits=[]
        def relevance(row):
            return sum(1+math.log(1+len(w)) for w in tokens & set(ir.terms(row['text'])))
        # Cache order is consulted only within equal-score groups.
        prior={k:j for j,k in enumerate(cache[i]['pool'])} if cache else {}
        for paper in top:
            hits.extend(r['id'] for r in sorted(papers[paper],key=lambda r:(-round(relevance(r),11),prior.get(r['id'],99999)))[:3])
        pool=list(dict.fromkeys(hits+[x for r in b['ranks'] for x in r[:8]]+[x for r in c['lanes'] for x in r[:6]]))[:52]
        if cache is not None:
            ranked=cache[i]['rank']['ranked']
        else:
            docs=[' '+byid[j]['text'][:4200] for j in pool]
            r=qa.school('rerank',model='Qwen3-Reranker-8B',query=q,documents=docs,top_n=min(12,len(pool)))
            ranked=[pool[x['index']] for x in r['results']]
        src={};left=15000
        for pid in dict.fromkeys(ranked[:6]+hits[:3]+list(b['sources'])[:2]+ranked[6:]):
            text=byid[pid]['text']
            if len(text)<=left:src[pid]=text;left-=len(text)
        yield dict(id=i,question=q,sources=src,papers=top,pool=pool,ranked=ranked)

def run(items,live=False,qwen=True,reverse=False,learned=False):
    if learned:
        import selector
        fitted=selector.fit()
    cache=None if live else load('frozen/calls.json')
    saved={} if live else load('frozen/four.json')
    corpus=rows(DATA/'corpus.csv')
    byid={r['id']:r for r in corpus}
    require(live or [i for i,q in items]==list(cache),'recorded mode requires original ordered DEV questions')
    if not live:
        original=load('frozen/input_hash.json')
        for name in original:
            require(hashlib.sha256((DATA/name).read_bytes()).hexdigest()==original[name],'input mismatch '+name)
    print('MODEL CALLS:', 'live APIs' if live else 'archived outputs | retrieval and decisions recomputed',flush=True)
    print('Corpus: %d passages | %d papers | questions: %d'%(len(corpus),len(set(r['paper'] for r in corpus)),len(items)),flush=True)
    rew={i:([qa.chat(PROMPT['rewrite'],q)['queries'][:2] for _ in range(2)] if live else cache[i]['rewrites']) for i,q in items}
    ir.index(corpus,[q for i,q in items]+[s for a in rew.values() for lane in a for s in lane])
    A=[pack(q,rew[i][0],ir.full,i) for i,q in items]
    ties={} if live else load('frozen/window_ties.json')
    B=[pack(q,rew[i][1],lambda q,u:ir.wide(q,u,ties.get(q)),i) for i,q in items]
    branches=['blind-dev-e2e','blind-dev-e2e-v2','final-iterative','final-coverage']
    def get(k,p):
        if live:return model_answer(['A','B','iter','iter','dense'][k],p)
        i=p['id']
        if k==4:return cache[i]['qwen'].copy()
        return saved['runs/solver/'+branches[k]+'/'+i+'-answer.json'].copy()
    plans={};AB={}
    for a,b in zip(A,B):
        i=b['id'];q=b['question']
        AB[i]=[get(0,a),get(1,b)]
        if not live:plans[i]=cache[i]['plan'];continue
        seen={pid:v[:1100] for pid,v in list(b['sources'].items())[:3]}
        pid=AB[i][1].get('pid')
        if pid in b['sources']:seen[pid]=b['sources'][pid][:1900]
        plan=qa.chat(PROMPT['plan'],dict(question=q,passages=seen))
        plan['queries']=[x for x in plan['queries'] if isinstance(x,str) and len(x)<460][:3]
        plans[i]=plan
    # Keep BM25 statistics from the first pass, extending the vocabulary for the new queries.
    extra={t for p in plans.values() for q in p['queries'] for t in ir.terms(q)}-set(ir.idf)
    if extra:ir.extend_index(extra)
    C=[ir.make_pack(b,plans[b['id']],AB[b['id']][1],ties.get(b['question'])) for b in B]
    D=ir.coverage(B,plans,corpus,load('frozen/coverage_order.json') if not live else None)
    E=dense(corpus,B,C,cache) if qwen else [None]*len(items)
    records=[];checks=Counter()
    tag='online' if live else 'recorded'
    with (OUT/(tag+'.jsonl')).open('w',encoding='utf8') as f:
        for a,b,c,d,e in zip(A,B,C,D,E):
            i=a['id'];q=a['question']
            packs=[a,b,c,d]+([e] if e else [])
            answers=AB[i]+[get(k,x) for k,x in enumerate(packs[2:],2)]
            for k,(ans,p) in enumerate(zip(answers,packs)):
                if cache and digest(q,p['sources'])==cache[i]['inputs'][k]:checks['ABCDQ'[k]]+=1
                pid=str(ans.get('pid',''));quote=ans.get('quote')
                row=byid.get(pid,{})
                ans.update(paper=row.get('paper'),loc=row.get('loc'),section=row.get('section'),
                    verified=bool(quote and pid in p['sources'] and quote in row.get('text','')))
            if cache and e and e['pool']==cache[i]['pool']:checks['pool']+=1
            ab=adjudicate(i,q,[a,b],answers[:2],None if live else cache[i]['judge'])
            r=dict(id=i,question=q,rewrites=rew[i],plan=plans[i],AB=ab,answers=answers,
                 ranks=b['ranks'],packed=[list(x['sources']) for x in packs],
                 dense={k:e[k] for k in ('papers','pool','ranked')} if e else {})
            if live:
                valid=[x for x in answers if x['verified'] and x['answer'].casefold() not in ('unknow','unknown','')]
                if valid:
                    random.Random(i).shuffle(valid)
                    n=0
                    if len({v['answer'] for v in valid})>1:
                        decision=qa.chat('Choose the best complete short answer. Check evidence, scope, metric and unit. Return JSON index (zero based).',dict(question=q,options=valid,passages={v['pid']:byid[v['pid']]['text'] for v in valid}))
                        idx=int(decision['index'])
                        if 0<=idx<len(valid):n=idx
                    r['selection']=valid[n].copy()
                    if reverse:
                        for x in valid:
                            inv=qa.chat('Decide if the passage supports the answer. Without assuming the original question generate a natural question answered by it. Return JSON supported (boolean), question and reason.',dict(answer=x['answer'],passage=byid[x['pid']]['text']))
                            x['inverse']=inv
                        m=qa.vec([q]+[x['inverse']['question'] for x in valid])
                        for x,score in zip(valid,m[1:]@m[0]):x['inverse']['cosine']=float(score)
                else:r['selection']=dict(answer='unknow')
                if learned:
                    r['reader_selection']=r['selection']
                    learned_answer=selector.select(q,answers,fitted)
                    r['used_ranker']=bool(learned_answer)
                    if learned_answer:r['selection']=learned_answer
            print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
            records.append(r)
    if live:
        with (OUT/'online.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f);w.writerow(['id','answer']);w.writerows((r['id'],r['selection']['answer']) for r in records)
        for r in records[:3]:print(r['id'],r['selection'])
    else:
        print('Identical ordered evidence packs:',dict(checks))
        if any(checks[x]!=len(items) for x in ['A','B','C','D','Q','pool']):
            raise ValueError('Historical inputs changed, refusing to apply cached scores')
        from rag93.evaluate import _load_dev,_score
        gold={r['id']:r for r in _load_dev()}
        for j,name in enumerate(['A','B','iterative','coverage','Qwen','AB']):
            answers=[x['answers'][j]['answer'] if j<5 else x['AB']['answer'] for x in records]
            score=sum(_score(ans,gold[x['id']])['strict'] for ans,x in zip(answers,records))
            print('%-11s %3d / 100'%(name,score))
            if name=='AB':require(answers==[x['answer'] for x in rows('frozen/AB.csv')],'adjudication differs')
    return records

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--test',action='store_true')
    group.add_argument('--question')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--no-qwen',action='store_true')
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--learned',action='store_true')
    a=parser.parse_args()
    if a.learned and not (a.live and (a.test or a.question)):
        parser.error('Full DEV fitting is only allowed for fresh test or user questions')
    if not a.live and (a.question or a.test or a.limit or a.no_qwen or a.reverse):
        parser.error('Only the complete DEV set has archived model calls. Use --live for fresh inputs.')
    if a.live:
        for key in ['DEEPSEEK_API_KEY']+(['QWEN_BASE','QWEN_API_KEY'] if not a.no_qwen or a.reverse else []):
            if not os.getenv(key):parser.error('missing '+key)
    q=[('QUERY',a.question)] if a.question else [(r['id'],r['question']) for r in rows(DATA/('test-new.csv' if a.test else 'dev.csv'),'gb18030')][:a.limit]
    run(q,a.live,not a.no_qwen,a.reverse,a.learned)
