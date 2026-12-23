import re
def Q(q):
 q=q.casefold()
 return all(re.search(p,q) for p in (
 r'\b(?:ceiling|upper bound|oracle|upper-bound)',
 r'\b(?:post|tweet|social media)',
 r'\b(?:gold|ground.?truth|annotated|reference)',
 r'\b(?:overlap|bleu|meteor|rouge)',
 r'\bhuman',
 r'\b(?:baseline|extract)'
 ))
def E(t):
 cond=(r'\bn-grams?\b[^.]{0,110}\btweets?\b',
 r'\bmaximi[sz][a-z]*.{0,120}\bBLEU-1\b.{0,40}\bMETEOR\b.{0,40}\bROUGE-L\b',
 r'\bannotated ground\s?truth\b',
 r'\bhuman performance is slightly worse compared to the upper bound\b')
 if not all(re.search(p,t,re.I) for p in cond):return None
 m=re.search(r'\bupper bound of the extractive models\s*\(denoted as ([A-Za-z][A-Za-z0-9-]+)\)',t,re.I)
 return m.group(1) if m else None
def asks(q):
 return all(re.search(p,q,re.I) for p in (
 r'\b(?:ordered set|ordered sequence|sequence|ordered list)\b',
 r'\b(?:pairwise|pairs? of)\b',
 r'\b(?:positional|spatial|relative position)\b',
 r'\b(?:local span|window|local context)\b',
 r'\b(?:expression|equation|formula)\b',
 r'\b(?:components|symbols?|units?|operators?)\b',
 r'\b(?:before|prior to|precedes?)\s+(?:the |their )?embedding\b',
 r'\b(?:what|which)\s+(?:\w+\s+){0,2}representation\b'))
PAT=re.compile(
 r'\b(?:represents?|encodes?|converts?)\s+(?:mathematical\s+)?(?:equations?|expressions?|formulas?)\s+(?:as|into)\s+(?:a|an)\s+'
 r'(?P<name>[a-z][a-z -]{4,65})\s+\((?P<abbr>[A-Z][A-Z0-9-]{1,11})\),\s+'
 r'(?:a|an)\s+(?:ordered\s+)?(?:sequence|list)\s+of\s+(?P=abbr)\s+(?:tuples|records)'
 r'[^.!?]{0,170}\b(?:spatial|positional)\s+(?:relationship|relation|information)'
 r'[^.!?]{0,145}\bbetween\s+(?:two|a pair of)\s+(?:equation |expression |formula )?(?:symbols|components|units)'
 r'[^.!?]{0,90}\b(?:window|local span)\b[^.!?]*[.!?]',re.I)
def witness(s):
 m=PAT.search(s)
 if not m:return None
 name=m['name'].strip()
 if len(name.split())<2:return None
 return {'answer':name,'abbreviation':m['abbr'],'evidence':m.group(0)}
