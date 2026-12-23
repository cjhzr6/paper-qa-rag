"""Inspect recomputed retrieval and original API outputs without requesting new tokens."""
import sys, json, textwrap, hashlib, csv
import numpy as np
from main import OUT, require
def show(label,value):
    print(textwrap.fill(str(value),width=77,initial_indent=label+' ',subsequent_indent='    '))
def inverse():
    data=[json.loads(s) for s in open('frozen/inverse.jsonl',encoding='utf8')]
    def vector(t):return vs[hashlib.sha256(t.encode()).hexdigest()]
    with np.load('frozen/inverse_vectors.npz',allow_pickle=False) as vs:
        for d in data:
            if 'cosine' not in d:continue
            a,b=vector(d['question']),vector(d['reconstructed'])
            score=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
            require(abs(score-d['cosine'])<1e-9,'cosine drift')
            d['cosine']=score
    return data

if __name__=='__main__':
    if not (OUT/'recorded.jsonl').exists():raise SystemExit('Run python pipeline.py first.')
    case=sys.argv[1] if len(sys.argv)>1 else 'DEV-037'
    mode=sys.argv[2] if len(sys.argv)>2 else 'search'
    d=next((json.loads(x) for x in (OUT/'recorded.jsonl').read_text(encoding='utf8').splitlines() if json.loads(x)['id']==case),None)
    require(d is not None,'unknown question')
    print(case,' |  stored API calls + recomputed retrieval')
    show('Q',d['question'])
    if mode=='search':
        for j,q in enumerate(d['rewrites'][1]):show('B rewrite '+str(j+1)+':',q)
        print('BM25 top 4:', ' / '.join(' '.join(l[:4]) for l in d['ranks']))
        hit=d['dense'];ans=d['answers'][4];pid=ans['pid']
        show('Top papers:',', '.join(hit['papers']))
        print('Merged pool:',len(hit['pool']),'| Rerank top 5:',*hit['ranked'][:5])
        print('Source PID:',pid,'| Pool position:',hit['pool'].index(pid)+1 if pid in hit['pool'] else '-',
              '| Rerank:',hit['ranked'].index(pid)+1 if pid in hit['ranked'] else '-')
        show('Answer:',ans['answer']);show('Quote:',ans.get('quote'))
        print('Verbatim in source:',ans['verified'])
    elif mode=='decision':
        for branch,r in zip(['A','B','C','D','Qwen'],d['answers']):
            show(branch+' / '+str(r.get('pid'))+':',r['answer'])
        v=d['AB']
        print('Order:',*['AB'[j] for j in v['order']],' | chosen:',v['winner'],'| quote verified:',v['verified'])
        show('Judge:',v['judgment'].get('quote','No decisive quote'))
        show('Selected:',v['answer'])
    elif mode=='inverse':
        for x in inverse():
            if x['id']!=case:continue
            print('Candidate:',x['candidate'],'| support:',x['supported'],'| cosine: %.5f'%x.get('cosine',0))
            show('Reverse:',x.get('reconstructed','-'))
    else:raise SystemExit('mode: search | decision | inverse')
