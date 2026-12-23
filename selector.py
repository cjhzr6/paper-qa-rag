"""Optional deployment of the four-arm preference model, separate from OOF scoring."""
from rank import run as model
from main import load
from rag93.evaluate import _load_dev

def row(q,arms):
    candidates={}
    for k,a in enumerate(arms[:4]):
        ans=a.get('answer','').strip()
        if not ans:continue
        c=candidates.setdefault(ans,dict(answer=ans,arms=[],evidence=[]))
        c['arms'].append(k)
        c['evidence'].append(dict(quote=a.get('quote') or '',verified=False))
    return dict(q=q,base=arms[2]['answer'].strip(),candidates=candidates)

def fit():
    frozen=load('frozen/four.json')
    refs=_load_dev()
    data=[]
    for r in refs:
        arms=[frozen['runs/solver/'+b+'/'+r['id']+'-answer.json'] for b in model.BRANCHES]
        data.append(dict(row(r['question'],arms),id=r['id']))
    model.prepare(data,refs,ablate=True)
    return model.fit(data,range(len(data)),'logistic',1.0)

def select(q,arms,fitted):
    r=row(q,arms)
    r['keys']=list(r['candidates'])
    if r['base'] not in r['keys']:return None
    r['X']={k:model.features(r,k,c)[:13] for k,c in r['candidates'].items()}
    best=model.predict(r,fitted,1.0)
    return next((x for x in arms[:4] if x['answer'].strip()==best and x.get('verified')
                 and best.casefold() not in ('unknown','unknow')),None)
