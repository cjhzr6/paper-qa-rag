"""Question and evidence predicates, extracted from the competition code."""
import re, csv, hashlib
AREA=r'\b(?:what|which)\s+(?:(?:research|study)\s+)?(?:area|field|discipline|domain)\b'
REGIONAL=r'\b(?:region\w*|dialect\w*|national\s+variet\w*|language\s+variet\w*)\b'
BROAD=r'\b(?:larger|broader|wider|more\s+(?:diverse|extensive)|greater)\s+(?:(?:[a-z-]+)\s+){0,4}(?:range|set|inventory|scope)\b'
STRUCT=r'\b(?:grammat\w*|syntacti\w*)\s+(?:structure\w*|construction\w*|representation\w*|feature\w*)\b'
CONTRAST=r'\b(?:unlike|rather than|in contrast|compared (?:with|to)|while)\b'
LIMIT=r'\b(?:only|handful|limited|few|smaller|narrow\w*|small(?:er)? number)\b'
GATE=re.compile(r'\b(?:takes?|uses?|uses? only|covers?|examines?|consider\w*|is limited to)\s+(?:only\s+)?(?:a\s+)?(?:smaller|narrower|more limited)\s+(?:range|set|scope|inventory)\s+of\s+(?:[a-z-]+\s+){0,2}(?:syntactic|grammatical)\s+(?:representations|structures|constructions|features)\s+than\s+(?:comparable|analogous|related|prior|similar)\s+(?:work|research|studies)\s+in\s+([a-z][a-z -]{2,55}?)(?=\s*[.,;(]|\s+(?:and|which|where)\s|$)',re.I)
def has(text,*values):return all(re.search(x,text,re.I) for x in values)
def ask(q):return has(q,AREA,REGIONAL,BROAD,STRUCT,CONTRAST,LIMIT)
def extract(text,neighbors):
    found=list(GATE.finditer(text))
    if len(found)!=1 or not has(text,LIMIT) or not has(' '.join(neighbors),REGIONAL):return None
    z=found[0];return z.group(1).strip(),z.group().strip()
def read(p,encoding):
    with p.open(encoding=encoding,newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tests():
    q='Which research area, unlike regional-variety studies that cover only a few syntactic constructions, is described as analyzing a wider set of grammatical structures?'
    line='This work uses a smaller range of syntactic representations than comparable work in document forensics (Smith).'
    assert ask(q)
    assert not ask(q.replace('research area','research method'))
    assert not ask(q.replace('regional-variety','recent'))
    assert not ask(q.replace('wider','similar'))
    assert extract(line,['The previous observations focus on regional dialects.'])[0]=='document forensics'
    assert not extract(line,['The prior work is a neural parser.'])
    assert not extract(line.replace('smaller','larger'),['regional dialects'])
    assert not extract(line+' '+line,['regional dialects'])
