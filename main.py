"""Course project. Offline commands do not perform network requests."""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, tempfile
from rag93.evaluate import _load_dev, _score

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
DATA=Path('data/sufe-nlp-26-autumn-project')
OUT=ROOT/'output'
OUT.mkdir(exist_ok=True)

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def rows(path,enc='utf-8-sig'):
    with open(path,encoding=enc,newline='') as f:
        return list(csv.DictReader(f))

def require(value,why):
    if not value:
        raise ValueError(why)

def train():
    # The original collector expects one file per response. Isolate writes.
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        rd=Path('runs/solver/final-learned-rank')
        (t/rd).mkdir(parents=True)
        for f in ['run.py','nested-select.py']:
            shutil.copyfile(Path('rank')/f,t/rd/f)
        (t/DATA).mkdir(parents=True)
        for f in ['corpus.csv','dev.csv']:
            shutil.copyfile(DATA/f,t/DATA/f)
        shutil.copytree('rag93',t/'rag93',ignore=shutil.ignore_patterns('__pycache__'))
        candidates=load('frozen/four.json')
        if (OUT/'recorded.jsonl').exists():
            rebuilt=[json.loads(line) for line in (OUT/'recorded.jsonl').read_text(encoding='utf8').splitlines()]
            require(len(rebuilt)==100,'incomplete retrieval run')
            for item in rebuilt:
                for j,b in enumerate(['blind-dev-e2e','blind-dev-e2e-v2','final-iterative','final-coverage']):
                    path='runs/solver/'+b+'/'+item['id']+'-answer.json'
                    old=candidates[path]
                    require(all(item['answers'][j].get(k)==v for k,v in old.items()),'candidate mismatch')
                    candidates[path]=item['answers'][j]
        for name,record in candidates.items():
            p=Path(name)
            require(p.parts[:2]==('runs','solver') and '..' not in p.parts and p.suffix=='.json'
                    and (t/p).resolve().is_relative_to(t.resolve()),'bad input path')
            (t/p).parent.mkdir(parents=True,exist_ok=True)
            (t/p).write_text(json.dumps(record),encoding='utf8')
        groups={json.loads(line)['group'] for line in Path('rank/nested-select-oof.jsonl').read_text(encoding='utf8').splitlines()}
        labels={q['id']:q for q in _load_dev()}
        flags={i:set() for i in labels}
        for filepath,ans in candidates.items():
            i=Path(filepath).name.split('-answer')[0]
            if ans.get('answer'):flags[i].add(_score(ans['answer'],labels[i])['strict'])
        print('Paper groups:',len(groups),' | questions with positive and negative examples:',sum(len(v)==2 for v in flags.values()))
        print('TRAIN | %d responses | 100 questions | paper-grouped 5 x 4 CV'%len(candidates),flush=True)
        run=subprocess.run([sys.executable,'-B','-X','utf8',str(rd/'nested-select.py')],
            cwd=t,capture_output=True,encoding='utf8',env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
        if run.returncode:
            raise RuntimeError(run.stderr)
        report=load(t/rd/'nested-select-summary.json')
        print('fold   features      C      threshold    correct / held out')
        for r in report['folds']:
            a=r['chosen']['logistic']
            s=r['scores']['logistic']
            print('%3d    %-12s  %-6s %-10s   %d / %d'%(r['fold']+1,a['features'],a['reg'],a['threshold'],s['correct'],s['n']))
        for k,s in report['scores'].items():
            print('%-11s %2d / 100    rescued %d    harmed %d'%(k,s['correct'],s['rescues'],s['retreats']))
        for name in ['nested-select-summary.json','nested-select-oof.jsonl']:
            shutil.copyfile(t/rd/name,OUT/name)
            require((OUT/name).read_text(encoding='utf8')==(Path('rank')/name).read_text(encoding='utf8'),
                    'Different from reference: '+name+' (inspect output and dependency versions)')
        print('PASS | all 100 held-out predictions and fold settings match')

def dev():
    gold={r['id']:r for r in _load_dev()}
    def marks(d):
        require(set(d)==set(gold),'DEV ids')
        return {i for i,a in d.items() if _score(a,gold[i])['strict']}
    preds={}; correct={}
    for tag in ['A','B','AB','base','qwen','merge','short','schema']:
        items=rows('frozen/'+tag+'.csv')
        require(len(items)==100,'DEV rows')
        preds[tag]={r['id']:r['answer'] for r in items}
        correct[tag]=marks(preds[tag])
    a,b,c=[correct[x] for x in ('A','B','AB')]
    print('DEV | strict alias scoring | 100 questions')
    print('A = %d   B = %d   adjudicated = %d   oracle = %d'%(len(a),len(b),len(c),len(a|b)))
    print('both %d   A only %d   B only %d   neither %d'%(len(a&b),len(a-b),len(b-a),100-len(a|b)))
    print('B -> adjudication    rescued %d    harmed %d'%(len(c-b),len(b-c)))
    # Ranking uses only support and similarity. Labels enter after ranking.
    from inspect_case import inverse
    scored=inverse()
    best={}
    for x in sorted((r for r in scored if r.get('supported') and 'cosine' in r),
                    key=lambda r:(-r['cosine'],r['token'])):
        best.setdefault(x['id'],x['candidate'])
    inv=marks({**preds['base'],**best})
    base=correct['base']
    print('Reverse check %d -> %d    rescued %d    harmed %d'%(len(base),len(inv),len(inv-base),len(base-inv)))
    print('Reverse embeddings: %d candidates with cosine checked'%sum('cosine' in x for x in scored))
    for tag in ['qwen','merge','short','schema']:
        print('%-12s %d / 100'%(tag,len(correct[tag])))
    for files in [('clean1','clean2'),tuple('R'+str(i) for i in range(3,8))]:
        print('  '.join(tag+'='+str(len(marks({r['id']:r['answer'] for r in rows('frozen/'+tag+'.csv')}))) for tag in files))
    require([len(x) for x in [a,b,c,base,inv,correct['qwen'],correct['merge'],correct['short'],correct['schema']]]==[77,83,85,87,88,86,94,95,96],'unexpected diagnostic')

def replay():
    template=rows(DATA/'sample_submission.csv')
    ids=[r['id'] for r in template]
    require(len(ids)==len(set(ids))==1000,'template')
    fs=load('history/stages.json')
    print('TEST | frozen submission history | scores from Kaggle')
    prev={};changes=[]
    for score,sha,method in fs:
        path=Path('history')/(str(score)+'.csv')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'hash '+path.name)
        rr=rows(path)
        require([r['id'] for r in rr]==ids and all(list(r)==['id','answer'] and r['answer'].strip() and
                r['answer']!='__FILL_IN__' for r in rr),'template '+path.name)
        current={r['id']:r['answer'] for r in rr}
        diff=[i for i in ids if prev and prev[i]!=current[i]]
        changes.extend((score,i,prev[i],current[i],method) for i in diff)
        print('%.3f   changed %2d   rows %d   SHA256 OK'%(score/1000,len(diff),len(rr)))
        prev=current
    with (OUT/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['stage','id','before','after','method']);w.writerows(changes)
    corpus={r['id']:r for r in rows(DATA/'corpus.csv')}
    links=load('history/locations.json')
    require(set(links)==set(ids) and all(links.values()),'incomplete evidence index')
    with (OUT/'evidence.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','answer','paper','pid','section','loc','status'])
        for i in ids:
            for pid in links[i]:
                r=corpus[pid]
                w.writerow([i,prev[i],r['paper'],pid,r['section'],r['loc'],'candidate location'])
    out=OUT/'submission.csv'
    with out.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','answer']);w.writerows(prev.items())
    require(out.read_bytes()==path.read_bytes(),'byte mismatch')
    print('PASS | %d edits | 1000 IDs in order | evidence locations resolved'%len(changes))
    print('Byte-identical export: output/submission.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','train','replay','all'])
    mode=parser.parse_args().mode
    for name,fn in [('dev',dev),('train',train),('replay',replay)]:
        if mode in (name,'all'):
            fn()
