"""Offline nested grouped candidate ranking. No network or historical predictions."""
import csv, json, re, sys, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
sys.path.insert(0, str(Path.cwd()))
from rag93.evaluate import _load_dev, _score, _norm

ROOT=Path('runs/solver')
OUT=ROOT/'final-learned-rank'
BRANCHES=['blind-dev-e2e','blind-dev-e2e-v2','final-iterative','final-coverage']
BASE=2
def read(p): return json.loads(p.read_text(encoding='utf8'))
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def words(s): return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?",s.casefold())
def overlap(a,b):
    a,b=set(a),set(b)
    return len(a&b)/max(1,len(a))
def norm(s): return _norm(s)
def collect():
    corpus={}
    path=Path('data/sufe-nlp-26-autumn-project/corpus.csv')
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f): corpus[r['id']]=(r['paper'],r['text'])
    refs=_load_dev()
    rows=[]
    for ref in refs:
        i=ref['id']; question=ref['question']
        arms=[]
        for b in BRANCHES:
            p=ROOT/b/(i+'-answer.json')
            arms.append(read(p) if p.exists() else {})
        candidates={}
        for k,a in enumerate(arms):
            answer=a.get('answer')
            if not isinstance(answer,str) or not answer.strip(): continue
            key=norm(answer)
            c=candidates.setdefault(key,dict(answer=answer,arms=[],evidence=[]))
            c['arms'].append(k)
            pid=str(a.get('pid') or '')
            quote=a.get('quote') or ''
            paper,body=corpus.get(pid,('', ''))
            verified=bool(quote and quote in body)
            c['evidence'].append(dict(pid=pid,paper=paper,quote=quote,verified=verified))
        baseline=norm(arms[BASE]['answer'])
        # Paper identity is only grouping metadata, never a predictive feature.
        papers={e['paper'] for c in candidates.values() for e in c['evidence'] if e['paper']}
        rows.append(dict(id=i,q=question,base=baseline,candidates=candidates,papers=sorted(papers)))
    return rows,refs

def features(row,key,c):
    q=words(row['q']); a=words(c['answer'])
    ev=c['evidence']; quotes=[e['quote'] for e in ev if e['quote']]
    v=[e for e in ev if e['verified']]
    qt=[words(x) for x in quotes] or [[]]
    x=[float(k in c['arms']) for k in range(len(BRANCHES))]
    x += [len(c['arms']),float(key==row['base']),float(key in ('unknow','unknown')),
          len(a),len(c['answer']),float(bool(re.search(r'\d',c['answer']))),
          float('%' in c['answer']),overlap(a,q),overlap(q,a)]
    x += [len(v),float(bool(v)),max(overlap(a,t) for t in qt),
          max(overlap(q,t) for t in qt),max(overlap(t,q) for t in qt),
          float(any(c['answer'].casefold() in s.casefold() for s in quotes)),
          max((len(t) for t in qt),default=0)]
    return np.asarray(x,dtype=float)

def prepare(rows,refs,ablate=False):
    labels={r['id']:r for r in refs}
    for r in rows:
        r['keys']=list(r['candidates'])
        r['X']={k:features(r,k,c) for k,c in r['candidates'].items()}
        if ablate: r['X']={k:x[:13] for k,x in r['X'].items()}
        # Gold is used only for training and evaluation.
        r['y']={k:int(_score(c['answer'],labels[r['id']])['strict']) for k,c in r['candidates'].items()}

def group_ids(rows):
    # Connected components prevent any known candidate paper crossing folds.
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    seen={}
    for i,r in enumerate(rows):
        for p in r['papers']:
            if p in seen: parent[find(i)]=find(seen[p])
            else: seen[p]=i
    return np.array([find(i) for i in range(len(rows))])

def fit(rows,idx,kind,reg):
    X=[]; y=[]
    for i in idx:
        r=rows[i]
        for a in r['keys']:
            if not r['y'][a]: continue
            for b in r['keys']:
                if r['y'][b]: continue
                d=r['X'][a]-r['X'][b]
                X.extend([d,-d]); y.extend([1,0])
    if not X: return None
    X=np.array(X); scale=StandardScaler(with_mean=False).fit(X); X=scale.transform(X)
    model=(LogisticRegression(C=reg,fit_intercept=False,max_iter=2000) if kind=='logistic'
           else Ridge(alpha=reg,fit_intercept=False))
    model.fit(X,np.array(y) if kind=='logistic' else np.array(y)*2-1)
    return scale,model

def predict(r,model,threshold):
    if model is None:return r['base']
    scale,m=model
    keys=r['keys']; X=scale.transform(np.array([r['X'][k] for k in keys]))
    scores=m.decision_function(X) if hasattr(m,'decision_function') else m.predict(X)
    j=int(np.argmax(scores)); b=keys.index(r['base'])
    return keys[j] if scores[j]-scores[b]>threshold+1e-10 else r['base']

def vote(r):
    return max(r['keys'],key=lambda k:(len(r['candidates'][k]['arms']),k==r['base'],-r['keys'].index(k)))
def stats(rows,preds,idx):
    base=sum(rows[i]['y'][rows[i]['base']] for i in idx)
    acc=sum(rows[i]['y'][preds[i]] for i in idx)
    rescue=sum(not rows[i]['y'][rows[i]['base']] and rows[i]['y'][preds[i]] for i in idx)
    retreat=sum(rows[i]['y'][rows[i]['base']] and not rows[i]['y'][preds[i]] for i in idx)
    return dict(n=len(idx),correct=int(acc),baseline=int(base),rescues=int(rescue),retreats=int(retreat),
                switches=sum(preds[i]!=rows[i]['base'] for i in idx))

def run(rows,groups):
    n=len(rows); ix=np.arange(n)
    outer=GroupKFold(n_splits=5,shuffle=True,random_state=917)
    output={k:{} for k in ['baseline','vote','logistic','ridge','oracle']}
    folds=[]
    for fold,(tr,te) in enumerate(outer.split(ix,groups=groups)):
        record=dict(fold=fold,train=len(tr),test=len(te),chosen={})
        for i in te:
            r=rows[i]
            output['baseline'][i]=r['base'];output['vote'][i]=vote(r)
            output['oracle'][i]=next((k for k in r['keys'] if r['y'][k]),r['base'])
        inner=GroupKFold(n_splits=4,shuffle=True,random_state=1200+fold)
        splits=[(tr[a],tr[b]) for a,b in inner.split(tr,groups=groups[tr])]
        for kind in ['logistic','ridge']:
            choices=[]
            for reg in [0.1,1.,10.]:
                for_threshold={t:{} for t in [0.,0.5,1.,2.,4.,float('inf')]}
                for a,b in splits:
                    model=fit(rows,a,kind,reg)
                    for t,pp in for_threshold.items():
                        pp.update({i:predict(rows[i],model,t) for i in b})
                for t,pp in for_threshold.items():
                    s=stats(rows,pp,tr)
                    # Optimize accuracy, then fewer switches; stronger regularization on ties.
                    choices.append((s['correct'],-s['switches'], -abs(np.log10(reg)),t,reg))
            _,_,_,th,reg=max(choices)
            model=fit(rows,tr,kind,reg)
            output[kind].update({i:predict(rows[i],model,th) for i in te})
            record['chosen'][kind]=dict(reg=reg,threshold=str(th))
        record['scores']={k:stats(rows,p,te) for k,p in output.items()}
        folds.append(record)
    return output,folds

def main():
    rows,refs=collect()
    groups=group_ids(rows)
    summaries={}
    for name,ablate in [('full',False),('no_evidence',True)]:
        prepare(rows,refs,ablate)
        outputs,folds=run(rows,groups)
        summaries[name]=dict(scores={k:stats(rows,p,np.arange(len(rows))) for k,p in outputs.items()},folds=folds)
        with (OUT/(name+'-oof.jsonl')).open('w',encoding='utf8') as f:
            for i,r in enumerate(rows):
                f.write(json.dumps(dict(id=r['id'],group=int(groups[i]),papers=r['papers'],
                    baseline=r['candidates'][r['base']]['answer'],
                    predictions={k:r['candidates'][p[i]]['answer'] for k,p in outputs.items()},
                    correct={k:r['y'][p[i]] for k,p in outputs.items()}),ensure_ascii=False)+'\n')
    sizes=Counter(groups)
    summary=dict(n=len(rows),groups=len(sizes),largest_groups=sorted(sizes.values(),reverse=True)[:10],
                 paper_known=sum(bool(r['papers']) for r in rows),
                 group_method='connected components of all natural candidate source papers; unknown singleton',
                 branches=BRANCHES,metric='strict explicit alias via rag93.evaluate._score',
                 results=summaries,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
