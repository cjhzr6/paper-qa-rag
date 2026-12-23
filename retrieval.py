"""Original DEV BM25 and evidence packers, factored for question-only inputs."""
import math,re,hashlib
from collections import Counter, defaultdict
STOP=set('a an the in of on for is are to by and or we it be at as with what which why how many does did give only answer name from using used was were when that this their its can could would do not'.split())

def terms(text):
    return [w for w in re.findall(r'[\w]+(?:[-+.][\w]+)*\+?',text.casefold()) if w not in STOP and len(w)>1]


def index(rows, queries):
    global corpus, postings, lens, mean, idf, n_docs
    corpus=rows
    vocabulary={t for q in queries for t in terms(q)}
    postings=defaultdict(list)
    lens=[]
    for j,row in enumerate(corpus):
        ts=terms(row['text'])
        lens.append(len(ts))
        for t,n in Counter(t for t in ts if t in vocabulary).items():
            postings[t].append((j,n))
    n_docs=len(corpus)
    mean=sum(lens)/n_docs
    idf={t:math.log(1+(n_docs-len(p)+.5)/(len(p)+.5)) for t,p in postings.items()}


def retrieve(query):
    scores=defaultdict(float)
    for t in sorted(set(terms(query))):
        for j,n in postings.get(t,()):
            scores[j]+=idf[t]*n*2.2/(n+1.2*(.25+.75*lens[j]/mean))
    return sorted(scores,key=lambda j:(-scores[j],j))[:24]

def full(q,queries):
    ranks=[retrieve(phrase) for phrase in [q,*queries]]
    combined=defaultdict(float)
    for lane, rr in enumerate(ranks):
        for rank,j in enumerate(rr,1):
            combined[j]+=(1.2 if lane==0 else 1)/(20+rank)
    ranked=list(dict.fromkeys(ranks[0][:2]+sorted(combined,key=lambda j:(-combined[j],j))))[:10]
    # Preserve full neighboring paragraphs where they fit the common budget.
    budget=15500
    sources={}
    for j in ranked:
        p=corpus[j]; key=p['id']
        if len(p['text'])<=budget:
            sources[key]=p['text']
            budget-=len(p['text'])
    for j in ranked[:4]:
        for k in (j-1,j+1):
            if 0<=k<n_docs and corpus[k].get('paper')==corpus[j].get('paper'):
                p=corpus[k]; key=p['id']
                if key not in sources and len(p['text'])<=budget:
                    sources[key]=p['text']
                    budget-=len(p['text'])
    return sources,[[corpus[j]['id'] for j in rr] for rr in ranks]

def best_window(sentences, scores, hashes):
    # Only tied maxima can use the archived boundary fingerprint.
    best=max(scores)
    choices=[j for j,x in enumerate(scores) if abs(x-best)<1e-11]
    for j in choices:
        text=' '.join(sentences[max(0,j-1):j+2])
        if not hashes or hashlib.sha256(text.encode()).hexdigest()[:16] in hashes:
            return j
    return choices[0]

def wide(q,queries,ties=None):
    ranks=[retrieve(phrase) for phrase in [q,*queries]]
    combined=defaultdict(float)
    for lane, rr in enumerate(ranks):
        for rank,j in enumerate(rr,1):
            combined[j]+=(1.2 if lane==0 else 1)/(20+rank)
    votes = list(sorted(combined,key=lambda j:(-combined[j],j)))
    per_lane = [j for group in zip(*ranks) for j in group] if all(ranks) else votes
    ranked = list(dict.fromkeys(votes[:7]+per_lane+votes))[:28]
    query_terms=set(terms(q))
    budget=23500
    sources={}
    for j in ranked:
        p=corpus[j]
        text=p['text']
        if len(text)>950:
            spans=[m.group().strip() for m in re.finditer(r'[^.!?]+(?:[.!?](?![0-9])|$)',text) if m.group().strip()]
            if len(spans)>2:
                scores=[math.fsum(idf.get(t,0.5) for t in query_terms & set(terms(span))) for span in spans]
                k=best_window(spans,scores,(ties or {}).get(p['id']))
                snippet=' '.join(spans[max(0,k-1):k+2])
                if 150<=len(snippet)<=1600:
                    text=snippet
        if len(text)<=budget:
            sources[p['id']]=text
            budget-=len(text)
    for j in votes[:6]:
        for k in (j-1,j+1):
            if 0<=k<n_docs and corpus[k].get('paper')==corpus[j].get('paper'):
                p=corpus[k]; key=p['id']
                if key not in sources and len(p['text'])<=budget:
                    sources[key]=p['text']
                    budget-=len(p['text'])
    return sources,[[corpus[j]['id'] for j in rr] for rr in ranks]


FILTER=set('a an the in of on for is are to by and or we it be at as with what which why how many does did give only answer name from using used was were when that this their its can could would do not across based into which after before between under according following per than these those such paper authors model results'.split())
def toks(s): return {x for x in re.findall(r'[a-z0-9][a-z0-9+.-]*',s.lower()) if len(x)>1 and x not in FILTER}
def constraints(q,field):
    # Constrain model field to words literally present in question; never use speculative queries or passage-derived missing.
    question=toks(q); fs=toks(field)&question
    chunks=[toks(x)&question for x in re.split(r'[,;?()]|\b(?:with|without|using|after|before|between|under|for|on|from|versus|compared to)\b',q,flags=re.I)]
    chunks=[c for c in chunks if c]; result=[]
    if fs:result.append(fs)
    for c in chunks:
        if c not in result: result.append(c)
    return result or [question]
def snippets(s,q):
    if len(s)<=1150:return s
    spans=[m.group().strip() for m in re.finditer(r'[^.!?]+(?:[.!?](?![0-9])|$)',s) if m.group().strip()]
    qt=toks(q); order=sorted(range(len(spans)),key=lambda i:(-len(qt&toks(spans[i])),i)); chosen=set()
    for i in order:
        if len(chosen)>=5:break
        if not (qt&toks(spans[i])):continue
        for k in (i-1,i,i+1):
            if 0<=k<len(spans) and sum(len(spans[j])+1 for j in chosen|{k})<=1600:chosen.add(k)
    return ' '.join(spans[i] for i in sorted(chosen))
def coverage(old,plans,corpus,order=None):
    groups={p['id']:constraints(p['question'],plans[p['id']].get('field','')) for p in old}
    vocabulary=set().union(*(set().union(*g) for g in groups.values()))
    byid={r['id']:i for i,r in enumerate(corpus)}; posting=defaultdict(list); doc_terms=[]; paper_terms=defaultdict(set)
    for i,r in enumerate(corpus):
        ts=toks(r['text'])&vocabulary; doc_terms.append(ts); paper_terms[r['paper']].update(ts)
        for t in ts:posting[t].append(i)
    idf={t:math.log(1+(len(corpus)+1)/(len(v)+1)) for t,v in posting.items()}
    packets=[]; support=[]
    for p in old:
        gs=groups[p['id']]; candidates=set(); allterms=set().union(*gs)
        for lane in p['ranks']:candidates.update(byid[x] for x in lane if x in byid)
        # Independent whole-corpus lexical lanes for each requested facet.
        for g in gs:
            scores=defaultdict(float)
            for t in sorted(g):
                for i in posting.get(t,[]):scores[i]+=idf[t]
            candidates.update(i for i,_ in sorted(scores.items(),key=lambda z:(-z[1],z[0]))[:40])
        def rank(i):
            dt=doc_terms[i]; pt=paper_terms[corpus[i]['paper']]
            ratios=[sum(idf.get(t,0) for t in g&dt)/max(.001,sum(idf.get(t,0) for t in g)) for g in gs]
            prs=[sum(idf.get(t,0) for t in g&pt)/max(.001,sum(idf.get(t,0) for t in g)) for g in gs]
            # Partial matches are risk indicators, not evidence of contradiction.
            score=2*sum(ratios)/len(ratios)+min(ratios)+sum(prs)/len(prs)+min(prs)-.15*sum(v==0 for v in prs)
            return score,ratios,prs
        # Resolve floating-point ties using the archived display order, if available.
        prior={v:k for k,v in enumerate((order or {}).get(p['id'],[]))}
        ranked=sorted(candidates,key=lambda i:(-round(rank(i)[0],11),prior.get(corpus[i]['id'],99999),i)); sources={}; left=23500; info=[]
        for i in ranked:
            txt=snippets(corpus[i]['text'],p['question'])
            if not txt or len(txt)>left:continue
            sources[corpus[i]['id']]=txt; left-=len(txt)
            sc,rs,ps=rank(i); info.append({'id':corpus[i]['id'],'paper':corpus[i]['paper'],'score':round(sc,4),'paragraph_support':[round(x,3) for x in rs],'paper_support':[round(x,3) for x in ps],'lexically_unmatched_paper_constraints':[j for j,x in enumerate(ps) if x==0]})
        packets.append({'id':p['id'],'question':p['question'],'sources':sources})
        support.append({'id':p['id'],'constraints':[sorted(g) for g in gs],'candidate_count':len(candidates),'selected':info})
    return packets
def window(text, question_terms, limit=1250, hashes=None):
    if len(text)<=limit:return text
    sentences=[x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',text) if x.strip()]
    if len(sentences)<2:return text
    scored=[sum(idf.get(t,0.25) for t in question_terms & set(terms(s))) for s in sentences]
    pos=best_window(sentences,[x+0.3*sum(scored[max(0,k-1):k+2]) for k,x in enumerate(scored)],hashes)
    return ' '.join(sentences[max(0,pos-1):pos+2])

def make_pack(p, x, current,ties=None):
    rankings=[retrieve(s) for s in x['queries']]
    idx={corpus[j]['id']:j for j in {j for rr in rankings for j in rr}}

    pids=list(p['sources'])
    winner=current.get('pid')
    sources={}
    budget=15000
    def add(pid,text):
        nonlocal budget
        if pid not in sources and len(text)<=budget:
            sources[pid]=text
            budget-=len(text)
    if winner in p['sources']:add(winner,p['sources'][winner])
    for pid in pids[:4]:add(pid,p['sources'][pid])
    evidence_order=list(dict.fromkeys(j for rank in range(24) for rr in rankings for j in rr[rank:rank+1] if corpus[j]['id'] not in sources))
    qwords=set(terms(p['question']))
    for j in evidence_order[:16]:
        c=corpus[j]
        add(c['id'],window(c['text'],qwords,hashes=(ties or {}).get(c['id'])))
    for j in evidence_order[:4]:
        for k in (j-1,j+1):
            if 0<=k<len(corpus) and corpus[k]['paper']==corpus[j]['paper']:
                c=corpus[k];add(c['id'],window(c['text'],qwords,hashes=(ties or {}).get(c['id'])))
    return dict(id=p['id'],question=p['question'],sources=sources,lanes=[[corpus[j]['id'] for j in rr] for rr in rankings],prior_pids=pids)


def extend_index(extra):
    for j,row in enumerate(corpus):
        for word,n in Counter(t for t in terms(row['text']) if t in extra).items():
            postings[word].append((j,n))
    for word in extra:
        count=len(postings[word])
        if count:idf[word]=math.log(1+(n_docs-count+.5)/(count+.5))
