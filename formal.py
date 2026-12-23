"""Recompute source checks and selection on recorded competition model outputs.
Review choices are archived decisions, not a general rule learned on the test set.
History CSVs are only used as checkpoints after each step.
"""
from collections import Counter, defaultdict
import csv,json
from main import DATA, OUT, rows, load, require
from rag93.finalize import choose, indexed
import relations
import refine

def checkpoint(stage,current):
    file=OUT/f'stage{stage}.csv'
    with file.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','answer']);w.writerows(current.items())
    require(rows(file)==rows(f'history/{stage}.csv'),f'checkpoint {stage} differs')
    print('%.3f   %4d rows match saved checkpoint'%(stage/1000,len(current)))

def run():
    qs=rows(DATA/'test-new.csv','gb18030')
    corpus={r['id']:r for r in rows(DATA/'corpus.csv')}
    files=list(load('frozen/selection.json')['source_rows'])
    pool={n:indexed(DATA.parents[1]/'frozen/first'/n) for n in files}
    first={};decisions=Counter()
    for q in qs:
        i=q['id']
        candidates=[(n,v[i]) for n,v in pool.items() if i in v]
        base=(files[0],pool[files[0]][i]) if i in pool[files[0]] else None
        path,ans,why=choose(q['question'],candidates,base)
        decisions[why]+=1;first[i]=ans['answer']
    require(decisions==load('frozen/selection.json')['decisions'],'selection decisions')
    print('36 candidate files | %d grounded rescues | %d retained grounded answers'%
          (decisions['grounded rescue'],decisions['retained grounded baseline']))
    checkpoint(907,first)
    current=first.copy()
    def valid(row):
        return [e for e in row['evidence'] if e.get('quote') and e['quote'] in corpus.get(str(e['id']),{}).get('text','')]
    # Inspect the individual intermediate files, distinct from aggregate API counts.
    proposals=defaultdict(list)
    for branch in ['independent','wider','judges']:
        batch=load('frozen/'+branch+'.json')
        for r in batch:
            if valid(r):proposals[r['id']].append(r['answer'])
        print('%-12s records %4d | a verbatim quote in %4d'%(branch,len(batch),sum(bool(valid(x)) for x in batch)))
    pool=load('frozen/rescue_pool.json')
    reviewed=[pool[batch][index] for batch,index in load('frozen/reviewed.json')]
    print('Recovery pool: %d records | %d historical approvals'%
          (sum(len(v) for v in pool.values()),len(reviewed)))
    print('Questions with only alternative proposals:',sum(current[i] not in v for i,v in proposals.items()))
    audit=[]
    for stage in (922,925,927,929,930,931,932):
        if stage in [930,931]:
            predicate,extractor=(relations.Q,relations.E) if stage==930 else (relations.asks,relations.witness)
            triggers=[q for q in qs if predicate(q['question'])]
            results=[(k,answer) for k,r in corpus.items() if (answer:=extractor(r['text']))]
            require(len(triggers)==len(results)==1,'ambiguous relation')
            pid,answer=results[0]
            if isinstance(answer,dict):answer=answer['answer']
            i=triggers[0]['id']
            audit.append(dict(id=i,stage=stage,before=current[i],answer=answer,pid=pid,source='relation extraction'))
            current[i]=answer
        else:
            changes=reviewed if stage==922 else [r for r in load('frozen/review_later.json') if r['stage']==stage]
            for r in changes:
                i=r['id'];ev=valid(r)
                require(ev and i in current and r['answer'].strip(),'invalid review '+i)
                if stage==922 and r.get('dimension_check'):
                    import re
                    dims=list(map(int,re.findall(r'(\d+)\s*dim',ev[0]['quote'])))
                    require(len(dims)>=3 and dims[0]==dims[-1]!=dims[1],'dimension ambiguity')
                elif stage==922:require(r['confidence']=='high' and not r['issue'],'unverified review')
                audit.append(dict(id=i,stage=stage,before=current[i],answer=r['answer'],evidence=ev,source='recorded review'))
                current[i]=r['answer']
        checkpoint(stage,current)
    (OUT/'review_evidence.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
    refine.main(OUT/'stage932.csv')

if __name__=='__main__':run()
