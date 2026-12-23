"""Nested feature selection with exact candidate identity, offline only."""
import importlib.util, json, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from sklearn.model_selection import GroupKFold
sys.path.insert(0,str(Path.cwd()))
from rag93.evaluate import _norm

here=Path(__file__).parent
spec=importlib.util.spec_from_file_location('rankbase',here/'run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
# Keep distinct surface strings as distinct candidates.
m.norm=lambda s:s.strip()
rows,refs=m.collect()
m.prepare(rows,refs)
merge_groups=0; label_conflicts=[]
for r in rows:
    groups=defaultdict(list)
    for k in r['keys']:groups[_norm(k)].append(k)
    for ks in groups.values():
        if len(ks)>1:
            merge_groups+=1
            if len({r['y'][k] for k in ks})>1:
                label_conflicts.append(dict(id=r['id'],variants=[(k,r['y'][k]) for k in ks]))
reduced=[dict(r,X={k:x[:13] for k,x in r['X'].items()}) for r in rows]
variants={'full':rows,'no_evidence':reduced}
groups=m.group_ids(rows); ix=np.arange(len(rows))
outer=GroupKFold(n_splits=5,shuffle=True,random_state=917)
outputs={k:{} for k in ['baseline','vote','logistic','ridge','oracle']}
folds=[]
for fold,(tr,te) in enumerate(outer.split(ix,groups=groups)):
    for i in te:
        r=rows[i]
        outputs['baseline'][i]=r['base']; outputs['vote'][i]=m.vote(r)
        outputs['oracle'][i]=next((k for k in r['keys'] if r['y'][k]),r['base'])
    inner=GroupKFold(n_splits=4,shuffle=True,random_state=1200+fold)
    splits=[(tr[a],tr[b]) for a,b in inner.split(tr,groups=groups[tr])]
    chosen={}
    for kind in ['logistic','ridge']:
        choices=[]
        for name,rr in variants.items():
            for reg in [0.1,1.,10.]:
                ts=[0.,0.5,1.,2.,4.,float('inf')]
                pp={t:{} for t in ts}
                for a,b in splits:
                    model=m.fit(rr,a,kind,reg)
                    for t in ts:pp[t].update({i:m.predict(rr[i],model,t) for i in b})
                for t in ts:
                    s=m.stats(rr,pp[t],tr)
                    choices.append((s['correct'],-s['switches'],-abs(np.log10(reg)),
                                    int(name=='no_evidence'),t,reg,name))
        _,_,_,_,th,reg,name=max(choices)
        rr=variants[name]; model=m.fit(rr,tr,kind,reg)
        outputs[kind].update({i:m.predict(rr[i],model,th) for i in te})
        chosen[kind]=dict(features=name,reg=reg,threshold=str(th))
    folds.append(dict(fold=fold,chosen=chosen,scores={k:m.stats(rows,p,te) for k,p in outputs.items()}))
summary=dict(scores={k:m.stats(rows,p,ix) for k,p in outputs.items()},folds=folds,
             normalized_merge_groups=merge_groups,normalized_label_conflicts=label_conflicts,
             note='Exact stripped strings as candidates. Feature set, regularization and threshold selected only within inner folds. No inverse cosine used.')
(here/'nested-select-summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
with (here/'nested-select-oof.jsonl').open('w',encoding='utf8') as f:
    for i,r in enumerate(rows):
        f.write(json.dumps(dict(id=r['id'],group=int(groups[i]),
            predictions={k:p[i] for k,p in outputs.items()},
            correct={k:r['y'][p[i]] for k,p in outputs.items()}),ensure_ascii=False)+'\n')
print(json.dumps(summary['scores']))
print('normalized merge groups',merge_groups,'label conflicts',label_conflicts)
