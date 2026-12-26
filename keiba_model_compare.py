"""Prospective same-race comparison; never changes the live prediction engine."""
import csv, hashlib, io, itertools, json, math, os, re, unicodedata, zipfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

JST=ZoneInfo("Asia/Tokyo")
MODELS=("early","ability","flow","current")
KINDS=("win","place","pair","wide")
W=dict(recent=25,sp=10,klass=10,distance=10,going=9,time=8,jockey=8,pace=8,bias=5,gate=4,weight=3)
A=dict(recent=20,sp=15,klass=15,time=10,distance=10,jockey=5,pace=10,going=8,bias=4,gate=2,weight=1)
C=dict(body=25,training=20,paddock=20,rest=15,comment=10,warmup=5,transport=5)
TRIALS=50000

def valid(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and 0<=x<=100
def weighted(d,w):
    return sum(v*(d[k] if valid(d.get(k)) else 50) for k,v in w.items())/sum(w.values())
def key(r):
    return f"{r['date']}|{r['venue']}|{int(r['race'])}"
def timestamp(t):
    v=datetime.fromisoformat(t)
    if v.tzinfo is None:raise ValueError("timezone missing")
    return v
def pair(a,b):
    return '-'.join(map(str,sorted((int(a),int(b)))))
def runners(r):
    return [h for h in r['horses'] if not h.get('cancelled')]
def flow_times(scores,noise,styles,rng,b,distance=1400,pace="auto",profiles=None):
    m=len(scores)
    try:d=float(distance)
    except (ValueError,TypeError):d=1400.
    if not np.isfinite(d) or d<=0:d=1400.
    endurance=np.clip(d/1400.,.65,1.6)
    st=-np.asarray(styles,dtype=float)/3.
    profiles=profiles or [{} for _ in range(m)]
    def field(k,default,low,high):
        vals=[]
        for h in profiles:
            try:v=float(h.get(k,default))
            except (TypeError,ValueError):v=default
            vals.append(float(np.clip(v,low,high)) if np.isfinite(v) else default)
        return np.array(vals)
    noise=np.asarray(noise)*field("variation",1,.75,1.25)
    scores=np.asarray(scores)+field("margin_adjust",0,-3,3)
    stamina=field("stamina",1,.8,1.2)
    # Shared pace scenario, with stronger contention if more natural leaders.
    prob=min(.76,.20+.14*max(0,int(np.sum(st>0))-1))
    u=rng.random((b,1))
    p=np.where(u<prob,1.,np.where(u<prob+(1-prob)*.30,-1.,0.))
    if pace in ("high","slow","middle"):p=np.full((b,1),{"high":1.,"slow":-1.,"middle":0.}[pace])
    burst=np.clip(st+.65*rng.normal(size=(b,m)),-2,2)
    form=.72*rng.normal(size=(b,m))*noise
    delay=(rng.random((b,m))<.06)*rng.uniform(.5,1.7,(b,m))
    elapsed=np.zeros((b,m)); fatigue=np.zeros((b,m))
    for part in range(4):
        if part:
            gap=elapsed-elapsed.min(axis=1,keepdims=True)
            crowd=np.mean(gap<5.0,axis=1,keepdims=True)
            traffic=(rng.random((b,m))<np.clip(.05+.16*crowd+.025*(m-8)+.04*(st<0),.02,.40))*(gap>1.0)*(gap<12.0)*rng.uniform(.3,1.4,(b,m))
        else:
            gap=np.zeros((b,m)); traffic=delay
        # Different running roles across the race. The leader can tire; late runners can advance.
        role=(-1.9,-.8,.45,1.20)[part]*burst
        speed=.22*(scores-50+form+.60*rng.normal(size=(b,m))*noise)
        cost=100-speed+role+traffic+(-1.5,-.9,.35,.9)[part]*p
        if part>=2:
            cost+=fatigue*(.45 if part==2 else .85)*endurance*stamina
            cost+=.35*p*st
        cost=np.clip(cost,70.,132.)
        elapsed+=cost
        if part<2:
            # Actual early position, early expenditure and shared pace affect later effort.
            g=elapsed-elapsed.min(axis=1,keepdims=True)
            fatigue+=np.maximum(0,.70*burst+.43*p+.30*(g<2.2)+.075*np.maximum(0,100-cost))
    return elapsed



def probabilities(hs,kind,r,seed,n=TRIALS):
    w={k:v for k,v in (A if kind=="ability" else W).items() if k!="weight"}
    scores=np.array([weighted(h.get('ratings',{}),w)+.12*(weighted({**h.get('condition',{}),'body':h.get('condition',{}).get('body',h.get('ratings',{}).get('weight'))},C)-50) for h in hs])
    noise=np.array([9+.45*sum(not valid(h.get('ratings',{}).get(k)) for k in W)+.25*sum(not valid(h.get('condition',{}).get(k)) for k in C) for h in hs])
    styles=np.array([-3 if h.get('style')=='front' else 3 if h.get('style')=='close' else 0 for h in hs])
    rng=np.random.default_rng(seed);m=len(hs);win=np.zeros(m,dtype=np.int64);pr=np.zeros((m,m),dtype=np.int64);wi=pr.copy()
    for i in range(0,n,20000):
        b=min(n-i,20000)
        if kind=="flow":
            v=-flow_times(scores,noise,styles,rng,b,r.get('distance',1400),profiles=[h.get('raceflow_profile') or {} for h in hs])
        else:
            high=rng.random(b)<(.65 if sum(styles<0)>=3 else .25)
            slow=(~high)&(rng.random(b)<.3)
            v=scores+rng.normal(size=(b,m))*noise+(high.astype(int)-slow.astype(int))[:,None]*styles
        top=np.argsort(-v,axis=1)[:,:3]
        win+=np.bincount(top[:,0],minlength=m)
        for a,c in ((0,1),(0,2),(1,2)):
            x=np.minimum(top[:,a],top[:,c]);y=np.maximum(top[:,a],top[:,c])
            z=np.bincount(x*m+y,minlength=m*m).reshape(m,m);wi+=z
            if c==1:pr+=z
    nos=[str(h['no']) for h in hs]
    return dict(win={no:float(win[i]/n) for i,no in enumerate(nos)},pair={pair(nos[i],nos[j]):float(pr[i,j]/n) for i in range(m) for j in range(i+1,m)},wide={pair(nos[i],nos[j]):float(wi[i,j]/n) for i in range(m) for j in range(i+1,m)},trials=n)

def normalize(f,nos):
    def prob(v):
        if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1:raise ValueError("invalid probability")
        return float(v)
    out={'win':{str(k):prob(v) for k,v in f['win'].items()}}
    pairs={pair(a,b) for a,b in itertools.combinations(nos,2)}
    for k in ('pair','wide'):
        v=f[k]
        out[k]={str(x):prob(p) for x,p in v.items()} if isinstance(v,dict) else {str(x['pair']):prob(x['p']) for x in v}
        if set(out[k])!=pairs:raise ValueError("incomplete combinations")
    if set(out['win'])!=set(nos):raise ValueError("runner mismatch")
    for k,total in (('win',1),('pair',1),('wide',3)):
        if abs(sum(out[k].values())-total)>.015:raise ValueError("probability total")
    # For exactly 5–7 starters, top 2; for 8+, top 3. Smaller fields are excluded.
    k='pair' if len(nos)<=7 else 'wide'
    out['place']={no:sum(p for a,p in out[k].items() if no in a.split('-'))/(1 if k=='pair' else 2) for no in nos}
    if any(x>1.001 for x in out['place'].values()):raise ValueError("place probability")
    out['place']={k:min(1,v) for k,v in out['place'].items()}
    out['trials']=int(f['trials'])
    if out['trials']<=0:raise ValueError("invalid trials")
    out['picks']={k:dict(choice=min(out[k],key=lambda a:(-out[k][a],tuple(map(int,a.split('-'))))),p=0) for k in KINDS}
    for k,p in out['picks'].items():p['p']=out[k][p['choice']]
    return out

def official_place(raw):
    out={}
    norm=lambda s:unicodedata.normalize("NFKC",str(s)).strip().replace(" ","")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.lower().endswith('payback.csv'):continue
            b=z.read(name)
            try:s=b.decode('utf-8-sig')
            except UnicodeDecodeError:s=b.decode('cp932')
            for row in csv.DictReader(io.StringIO(s)):
                x={norm(k):v for k,v in row.items() if k is not None};d=x.get('競走年月日','')
                if not re.fullmatch(r'\d{8}',d) or not str(x.get('レース番号','')).isdigit():continue
                k=f"{d[:4]}-{d[4:6]}-{d[6:]}|{x.get('競馬場')}|{int(x['レース番号'])}"
                vals={}
                for i in range(1,4):
                    a=next((x[n] for n in (f'複勝組番{i}',f'複勝組番{i}馬番',f'複勝馬番{i}') if n in x),None)
                    p=next((x[n] for n in (f'複勝払戻金{i}(円)',f'複勝払戻金{i}',f'複勝払戻金(円){i}') if n in x),None)
                    if str(a).isdigit() and str(p).isdigit() and int(a)>0 and int(p)>0:vals[str(int(a))]=int(p)
                if vals:out[k]=vals
    return out

def settle(rec,f,o,places):
    nos=set(rec['active'])
    if not f or set(map(str,f.get('final_active',[])))!=nos:return None
    d={k:{a.split(':',1)[1]:p for a,p in o.items() if a.startswith(k+':') and isinstance(p,int) and p>0} for k in ('win','pair','wide')}
    if [len(d[k]) for k in ('win','pair','wide')]!=[1,1,3]:return None
    w=next(iter(d['win']));p=set(next(iter(d['pair'])).split('-'));top=set(x for a in d['wide'] for x in a.split('-'))
    if len(top)!=3 or len(p)!=2 or w not in p or not p<=top or not top<=nos or set(d['wide'])!={pair(a,b) for a,b in itertools.combinations(top,2)}:return None
    pnos=p if len(nos)<=7 else top
    d['place']=dict(places) if set(places)==pnos else None
    return d

def summarize(records,day=None,venue=None):
    stats={m:{k:dict(n=0,hit=0,roi_n=0,return_yen=0,prob_sum=0.) for k in KINDS} for m in MODELS}
    rows=[r for k,r in records.items() if (day is None or k.split('|')[0]==day) and (venue is None or k.split('|')[1]==venue)]
    matched=0
    for r in rows:
        o=r.get('outcome')
        if not o:continue
        matched+=1
        for m in MODELS:
            for k in KINDS:
                p=r['models'][m]['picks'][k];s=stats[m][k];v=o[k]
                if v is None:continue
                s['n']+=1;s['hit']+=int(p['choice'] in v);s['prob_sum']+=p['p']
                if all(x is not None for x in v.values()):s['roi_n']+=1;s['return_yen']+=v.get(p['choice'],0)
    return dict(saved=len(rows),settled=matched,stats=stats)

def run(races,now,raw,history_dir,state_path,clock=None):
    clock=clock or (lambda:datetime.now(JST))
    ledger=json.loads(Path(state_path).read_text(encoding='utf8'))
    fcs=ledger['forecasts'];outcomes=ledger['outcomes'];path=Path(state_path).parent/'model-compare-v1.json'
    state=json.loads(path.read_text(encoding='utf8')) if path.exists() else {'records':{},'place':{}}
    recs=state['records'];places=state['place']
    try:places.update({k:v for k,v in official_place(raw).items() if k in recs})
    except (ValueError,KeyError,zipfile.BadZipFile,UnicodeError,TypeError):pass
    # Backfill actual place payouts only, never predictions. Restrict to relevant months.
    needed={k for k in recs if k in outcomes and k not in places}
    if needed:
        stamps={k[:7].replace('-','') for k in needed}
        for f in Path(history_dir).glob('*.zip'):
            if not any(f.name.startswith(s) for s in stamps):continue
            try:places.update({k:v for k,v in official_place(f.read_bytes()).items() if k in needed})
            except (OSError,ValueError,KeyError,zipfile.BadZipFile,UnicodeError,TypeError):pass
    for k,rec in recs.items():
        if k in outcomes and k in fcs:
            rec['outcome']=settle(rec,fcs[k],outcomes[k],places.get(k,{}))
    for r in races:
        k=key(r);f=fcs.get(k);hs=runners(r);nos=[str(h['no']) for h in hs]
        if r.get('completed') or k in outcomes or not f or len(nos)<5 or len(set(nos))!=len(nos) or k.split('|')[0]!=now.astimezone(JST).date().isoformat():continue
        try:
            at=timestamp(f['at']);start=timestamp(f['start'])
            before=clock()
            if not now-timedelta(seconds=1)<=at<=before or not before<start:continue
            if k in recs and recs[k]['main_at']==f['at']:continue
            seed=int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],'big')
            models={'current':normalize(f,nos)}
            for m in MODELS[:-1]:models[m]=normalize(probabilities(hs,m,r,seed),nos)
            done=clock()
            if done>=start:continue
            compact={m:{k:v for k,v in x.items() if k in ('win','place','picks','trials')} for m,x in models.items()}
            recs[k]=dict(active=nos,at=done.isoformat(),main_at=f['at'],start=f['start'],models=compact,outcome=None)
        except (ValueError,KeyError,TypeError,OverflowError) as e:
            print('Model comparison skipped',k,type(e).__name__,flush=True)
    # Atomic write; no changes to the main ledger or existing models.
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    os.replace(tmp,path)
    for r in races:
        k=key(r)
        if k in recs:r['model_compare']=recs[k]
    day=now.astimezone(JST).date().isoformat()
    result={'all':summarize(recs),'today':summarize(recs,day),'date':day,'venues':{v:summarize(recs,venue=v) for v in sorted({k.split('|')[1] for k in recs})}}
    print(f"Model comparison: saved {result['all']['saved']}R / settled {result['all']['settled']}R",flush=True)
    return result

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:result['model_compare']=run(races,now,raw,history_dir,state_path)
        except Exception as e:
            print("Model comparison unavailable:",type(e).__name__,flush=True)
            result['model_compare']={'error':type(e).__name__}
        return result
    return process
