"""Question and evidence predicates, extracted from the competition code."""
import re, csv, hashlib
EARLIER=r'\b(?:earlier|previous|prior|preceding)\s+(?:study|work|research|paper)\b'
TASK=r'\b(?:what|which)(?:\s+\w+){0,2}\s+task\b'
PRUNE=r'\b(?:prun\w*|remov\w*|discard\w*|eliminat\w*)\b'
PREFIX=r'\b(?:prefix\w*|starting\s+(?:segment|sequence)|partial\s+(?:sequence\w*|output\w*|hypothes\w*))\b'
ERROR=r'\b(?:erroneous|incorrect|wrong|unlikely|low[- ]probability)\b'
RECOVER=r'\b(?:recover\w*|yield\w*|obtain\w*|restor\w*|return\w*|produc\w*)\b'
OUTPUT=r'\b(?:output\w*|sequence\w*|translation\w*|result\w*)\b'
RIGHT=r'\b(?:correct|intended|desired|right)\b'
CITED=re.compile(r'\b(?:(?:such|this|a\s+similar|the\s+same)\s+(?:an\s+)?observation)\s+(?:was|has\s+been)\s+(?:made|reported|found|documented)\s+(?:by|in)\s+BIBREF\d+\s+in\s+the\s+context\s+of\s+([a-z][a-z -]{2,55}?)(?=\s*[,.;]|\s+(?:and|where|which)\s|$)',re.I)
SPLIT=re.compile(r'(?<=[.!?])\s+')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p,enc):
    with p.open(encoding=enc,newline='') as f:return list(csv.DictReader(f))
def find_all(text,spec):
    return all(re.search(k,text,re.I) for k in spec)
def asks(q):
    return find_all(q,(EARLIER,TASK,PRUNE,PREFIX,ERROR,RECOVER,RIGHT,OUTPUT)) and not re.search(r'\b(?:toy|illustrative)\s+example\b',q,re.I)
def extract(text):
    cites=list(CITED.finditer(text))
    if len(cites)!=1:return None
    c=cites[0];span=text[max(0,c.start()-650):c.start()]
    for line in reversed(SPLIT.split(span)):
        if find_all(line,(PRUNE,PREFIX,ERROR,RECOVER,RIGHT,OUTPUT)) and re.search(r'\b(?:greedy|beam|decod\w*)\b',line,re.I):
            return c.group(1).strip(),line.strip(),c.group().strip()
def tests():
    q='In a previous paper, beam decoding discarded an incorrect prefix to recover the desired output; what task did that paper study?'
    good='Beam decoding discarded the incorrect prefix and restored the desired output. A similar observation was reported by BIBREF7 in the context of image segmentation, but we study summarization.'
    assert asks(q) and extract(good)[0]=='image segmentation'
    assert not asks(q.replace('previous paper','toy example'))
    assert not asks(q.replace('what task','what metric'))
    assert not extract(good.replace('incorrect prefix','all inputs'))
    assert not extract(good.replace('by BIBREF7','by someone'))
    assert not extract(good.replace('image segmentation,','models; Such an observation was made by BIBREF1 in the context of tagging,'))
    assert not extract('Beam decoding discarded the incorrect prefix and restored the desired output. We use it for translation.')
