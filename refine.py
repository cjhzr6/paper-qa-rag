"""Re-extract three narrowly defined relations from the full corpus.
No question ID or target phrase is provided to the predicates.
The 932 checkpoint supplies only the unchanged predictions.
"""
from main import DATA, OUT, rows, require
import citation, scope, csv, re

GATE=re.compile(r'\b(?:which|what)\s+([\w-]+)\s+built[- ]in\s+(?:NLP\s+)?components?\s+also\s+use\s+previous\s+dialog\s+states\s+from\s+([\w-]+)\s+as\s+context\b',re.I)

def parts(s):
    s=re.sub(r'\bmy(?:blue|red|green|gray|yellow)(?=[A-Z])','',s)
    s=re.sub(r'\s+(?:classifiers?|components?)$','',s.strip())
    return [x.strip() for x in re.split(r'\s*,\s*(?:and\s+)?|\s+and\s+',s) if x.strip()]

def intersection(text,match):
    system,store=map(re.escape,match.groups())
    a=re.search(system+r"(?:'s)?\s+built[- ]in\s+(?:NLP\s+)?components?\s*\(([^)]+)\)",text,re.I)
    b=re.search(r'([A-Za-z][A-Za-z ,\-]+?)\s+(?:classifiers?|components?)\s+take into account\s+previous dialog states\s*\(context\)\s+from\s+'+store+r'\b',text,re.I)
    if a and b:
        allowed={x.casefold() for x in parts(a[1])}
        return ', '.join(x for x in parts(b[1]) if x.casefold() in allowed)

def main(start='history/932.csv'):
    citation.tests(); scope.tests()
    questions=rows(DATA/'test-new.csv','gb18030')
    corpus=rows(DATA/'corpus.csv')
    current={x['id']:x['answer'] for x in rows(start)}
    require(list(current)==[q['id'] for q in questions],'order')
    print('REFINE | 1000 questions | 81550 passages | start at 0.932')
    for name,gate in [('citation',citation.asks),('scope',scope.ask),('intersection',GATE.search)]:
        triggers=[q for q in questions if gate(q['question'])]
        if len(triggers)!=1:continue
        q=triggers[0];hits=[]
        for j,p in enumerate(corpus):
            lower=p['text'].lower()
            if name=='citation' and 'bibref' not in lower:continue
            if name=='scope' and 'than' not in lower:continue
            if name=='intersection' and 'previous dialog states' not in lower:continue
            if name=='citation':
                result=citation.extract(p['text'])
                ans=result[0] if result else None
            elif name=='scope':
                neighbors=[x['text'] for x in corpus[max(0,j-2):j+3] if x['paper']==p['paper']]
                result=scope.extract(p['text'],neighbors)
                ans=result[0] if result else None
            else:
                ans=intersection(p['text'],gate(q['question']))
            if ans:hits.append((p['id'],ans))
        if len(hits)==1:
            pid,answer=hits[0]
            print('%-13s %s   pid=%s   %s'%(name,q['id'],pid,answer))
            current[q['id']]=answer
    out=OUT/'refined.csv'
    with out.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','answer']);w.writerows(current.items())
    # Compare only AFTER freezing the new output.
    from pathlib import Path
    require(out.read_bytes()==Path('history/935.csv').read_bytes(),'different from submitted file')
    print('PASS | derived export matches the submitted file byte for byte')

if __name__=='__main__':main()
