"""Accuracy-first selection using only frozen, prior-day prospective comparisons."""
from datetime import datetime
from pathlib import Path
import json, math, os, statistics
from zoneinfo import ZoneInfo

VERSION='accuracy-first-v1'
MODELS=('current','early','ability','flow')
KINDS=('win','place','pair','wide')
JST=ZoneInfo('Asia/Tokyo')

def ts(x):
    d=datetime.fromisoformat(x)
    if d.tzinfo is None:raise ValueError('timezone required')
    return d

def valid_record(r):
    try:
        return ts(r['main_at'])<=ts(r['at'])<ts(r['start']) and all(
            isinstance(r['models'][m]['picks'][k]['choice'],str)
            and 0<=r['models'][m]['picks'][k]['p']<=1
            for m in MODELS for k in KINDS)
    except (KeyError,TypeError,ValueError):return False

def history(records,day,kind,venue=None):
    rows=[]
    for key,r in records.items():
        parts=key.split('|')
        if len(parts)!=3 or parts[0]>=day or (venue and parts[1]!=venue):continue
        if not valid_record(r) or not isinstance(r.get('outcome'),dict):continue
        out=r['outcome'].get(kind)
        if not isinstance(out,dict) or not out:continue
        rows.append((parts[0],key,r,out))
    return sorted(rows,key=lambda x:(x[0],x[1]))

def hit(row,m,k):
    return int(row[2]['models'][m]['picks'][k]['choice'] in row[3])

def compare(rows,m,k):
    if not rows:return {'n':0,'days':0,'baseline_hits':0,'candidate_hits':0,'delta':0,'lower':None}
    byday={}
    for row in rows:
        byday.setdefault(row[0],[]).append(hit(row,m,k)-hit(row,'current',k))
    # Day-cluster standard error; small sample conservative multiplier.
    vals=[sum(x)/len(x) for x in byday.values()]
    n=len(rows); delta=sum(sum(x) for x in byday.values())/n
    lower=None
    if len(vals)>=5:
        # Cluster-robust variance of the race-weighted mean.
        se=math.sqrt(len(vals)/(len(vals)-1)*sum((sum(x)-len(x)*delta)**2 for x in byday.values()))/n
        lower=delta-2.5*se
    return dict(n=n,days=len(vals),baseline_hits=sum(hit(x,'current',k) for x in rows),candidate_hits=sum(hit(x,m,k) for x in rows),delta=delta,lower=lower)

def choose(rows,k,venue=False):
    # Candidate selection and validation use disjoint days, never the target day.
    dates=sorted({r[0] for r in rows})
    need=100 if venue else 150
    if len(rows)<need or len(dates)<10:
        return dict(model='current',status='WAIT',n=len(rows),days=len(dates),need=need)
    cut=dates[max(5,int(len(dates)*.60))]
    train=[r for r in rows if r[0]<cut]
    test=[r for r in rows if r[0]>=cut]
    ranked=sorted(MODELS[1:],key=lambda m:(-sum(hit(r,m,k) for r in train),m))
    m=ranked[0]; a=compare(train,m,k); b=compare(test,m,k)
    if len(train)<need//2 or len(test)<need//3 or b['days']<5:
        status='WAIT'
    elif a['delta']>=.03 and b['delta']>=.03 and b['lower'] is not None and b['lower']>0:
        status='ADOPT'
    else:status='BASELINE'
    return dict(model=m if status=='ADOPT' else 'current',candidate=m,status=status,n=len(rows),days=len(dates),need=need,train=a,validation=b)

def wilson(h,n):
    if not n:return None
    z=1.96;p=h/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)

def band(p):
    return min(9,int(p*10))

def calibrate(rows,m,k,p):
    # Same model, same ticket kind, same probability band. All prior-day observations.
    sample=[r for r in rows if band(r[2]['models'][m]['picks'][k]['p'])==band(p)]
    n=len(sample); days=len({r[0] for r in sample});h=sum(hit(r,m,k) for r in sample)
    lo=wilson(h,n)
    if n and days>=5:
        byday={}
        for row in sample:byday.setdefault(row[0],[]).append(hit(row,m,k))
        rate=h/n
        se=math.sqrt(days/(days-1)*sum((sum(x)-len(x)*rate)**2 for x in byday.values()))/n
        lo=max(0,min(lo,rate-2.5*se))
    grade='WAIT'
    if n>=40 and days>=5:
        grade='S' if lo>=.80 and p>=.80 else 'A' if lo>=.70 and p>=.70 else 'B' if lo>=.55 else 'C'
    return dict(n=n,days=days,hits=h,rate=h/n if n else None,lower=lo,grade=grade,band=band(p))

def save(path,x):
    tmp=path.with_suffix('.accuracy.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    os.replace(tmp,path)

def summarize_decisions(records,choices,day=None):
    stats={k:dict(n=0,hit=0,base_hit=0,s=0,a=0,sa_hit=0) for k in KINDS}
    n=0
    for key,c in choices.items():
        if day and key.split('|')[0]!=day:continue
        r=records.get(key)
        if not r or not valid_record(r) or not r.get('outcome') or c.get('at')!=r.get('at'):continue
        n+=1
        for k in KINDS:
            o=r['outcome'].get(k)
            if not o:continue
            p=c['picks'][k]; s=stats[k];s['n']+=1
            yes=int(p['choice'] in o);s['hit']+=yes
            s['base_hit']+=int(r['models']['current']['picks'][k]['choice'] in o)
            if p['grade'] in ('S','A'):
                s[p['grade'].lower()]+=1;s['sa_hit']+=yes
    return dict(settled=n,stats=stats)

def run(races,now,state_path,clock=None):
    clock=clock or (lambda:datetime.now(JST))
    path=Path(state_path).parent/'model-compare-v1.json'
    state=json.loads(path.read_text(encoding='utf8'))
    records=state['records']
    data=state.setdefault('accuracy_first_v1',{'policies':{},'decisions':{}})
    day=now.astimezone(JST).date().isoformat()
    policy=data['policies'].setdefault(day,{})
    choices=data['decisions']
    hist={k:history(records,day,k) for k in KINDS}
    if 'global' not in policy:policy['global']={k:choose(hist[k],k) for k in KINDS}
    for r in races:
        if r.get('date')!=day or r.get('completed'):continue
        venue=r['venue'];key=f'{day}|{venue}|{int(r["race"])}'
        c=records.get(key)
        if not c or not valid_record(c) or c.get('outcome'):continue
        t=clock()
        if t>=ts(c['start']):continue
        if venue not in policy:policy[venue]={k:choose([x for x in hist[k] if x[1].split('|')[1]==venue],k,True) for k in KINDS}
        old=choices.get(key)
        if old and old['at']==c['at']:continue
        picks={}
        for k in KINDS:
            local=policy[venue][k];general=policy['global'][k]
            chosen=local if local['status']=='ADOPT' else general
            m=chosen['model'];p=c['models'][m]['picks'][k]
            # Calibrate locally when enough local sample, otherwise global with explicit scope.
            loc=calibrate([x for x in hist[k] if x[1].split('|')[1]==venue],m,k,p['p'])
            glob=calibrate(hist[k],m,k,p['p'])
            cal=loc if loc['n']>=40 and loc['days']>=5 else glob
            if cal is glob: cal=dict(cal,scope='global')
            else:cal=dict(cal,scope=venue)
            picks[k]=dict(p,model=m,policy=chosen['status'],**cal)
        done=clock()
        if done>=ts(c['start']):continue
        choices[key]=dict(at=c['at'],selected_at=done.isoformat(),picks=picks)
    save(path,state)
    for r in races:
        key=f'{r["date"]}|{r["venue"]}|{int(r["race"])}'
        c=choices.get(key)
        if c and records.get(key,{}).get('at')==c['at']:r['accuracy_first']=c
    result=dict(version=VERSION,date=day,policy=policy,today=summarize_decisions(records,choices,day),all=summarize_decisions(records,choices))
    print('Accuracy-first: saved',len(choices),'settled',result['all']['settled'],flush=True)
    return result

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:result['accuracy_first']=run(races,now,state_path)
        except Exception as e:
            print('Accuracy-first unavailable:',type(e).__name__,flush=True)
            result['accuracy_first']={'error':type(e).__name__}
        return result
    return process
