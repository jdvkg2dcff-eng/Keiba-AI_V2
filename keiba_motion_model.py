"""Learn observable corner transitions from official results. No measured path/effort claims."""
from collections import defaultdict, Counter, deque
from pathlib import Path
from datetime import datetime
import re, unicodedata, json, hashlib
import numpy as np
import keiba_elite_ultra as u
VERSION='motion-observed-v1'
STAGES=('1C','2C','3C','4C','finish')
NFEAT=14

def norm(s):return unicodedata.normalize('NFKC',str(s or '')).strip()
def corner_name(s):
    m=re.fullmatch(r'([1-4])\s*(?:コーナー|角|C)',norm(s),re.I)
    return m[1]+'C' if m else None

def corner_targets(m,ids):
    """Official comma/parenthesis order. Parenthesized groups receive midpoint ranks."""
    out={};n=len(ids)
    for i in range(1,9):
        st=corner_name(m.get('コーナー名称'+str(i)));t=norm(m.get('コーナー通過順'+str(i)))
        if st is None or not t:continue
        if not re.fullmatch(r'[0-9(),\s*\-]+',t) or t.count('(')!=t.count(')'):continue
        tokens=re.findall(r'\([\d,\s*]+\)|\d+',t);groups=[re.findall(r'\d+',a) for a in tokens];flat=[str(int(v)) for a in groups for v in a]
        if len(flat)!=n or set(flat)!=set(ids):continue
        ranks={};j=0
        for group in groups:
            for v in group:ranks[str(int(v))]=1-2*(j+(len(group)-1)/2)/(n-1)
            j+=len(group)
        out[st]=np.array([ranks[v] for v in ids],float)
    return out

def ctx(m):return (norm(m.get('競馬場')),str(u.nval(m.get('距離'),0)),norm(m.get('回り')),norm(m.get('芝ダート区分')))
def going(m):return {'良':0,'稍重':1,'重':2,'不良':3}.get(norm(m.get('馬場')))
def centered(x):return np.asarray(x)-np.mean(x,axis=0)
def mean(xs,prior=0.,mass=3):return (sum(xs)+mass*prior)/(len(xs)+mass)
def finish_score(rows):return np.array([1-2*(u.rank(h)-1)/(len(rows)-1) for h in rows])
def late_targets(rows):
    vals=np.array([u.nval(h.get('上がり3F'),np.nan) for h in rows]);valid=np.isfinite(vals)&(vals>=25)&(vals<=65)
    if valid.sum()<len(rows)*.8:return None
    # Measured time relative to the race median, not acceleration or whip usage.
    y=np.full(len(rows),np.nan);y[valid]=np.clip((np.median(vals[valid])-vals[valid])/3,-2,2);return y

class History:
    def __init__(self):self.h=defaultdict(lambda:deque(maxlen=12));self.j=defaultdict(lambda:deque(maxlen=100));self.layouts=defaultdict(Counter)
    def features(self,rows,m):
        n=len(rows);c=ctx(m);g=going(m);dist=u.nval(m.get('距離'),1400);out=[]
        for h in rows:
            i=u.horseid(h);past=list(self.h.get(i,[]));early=[a['early'] for a in past if a['early'] is not None];last=[a['late'] for a in past if a['late'] is not None];gain=[a['gain'] for a in past if a['gain'] is not None];mid=[a['mid'] for a in past if a['mid'] is not None];f=[a['finish'] for a in past];local=[a['finish'] for a in past if a['course']==c];ground=[a['finish'] for a in past if g is not None and g==a['going']];j=self.j.get((c[0],norm(h.get('騎手名'))),[]);gate=u.nval(h.get('馬番'),(n+1)/2);load=u.nval(h.get('負担重量'),55);load=load/10 if load>100 else load
            out.append([mean(f),mean(early),mean(last),mean(gain),mean(mid),mean(local),mean(ground),mean([a[0] for a in j],mass=10),mean([a[1] for a in j if a[1] is not None],mass=10),(gate-1)/(n-1)-.5,(load-55)/10,min(len(past),12)/12,0 if g is None else g/3,dist/2000])
        return np.asarray(out,float)
    def observe(self,rows,m,corners,finish,late):
        c=ctx(m);g=going(m);layout=tuple(s for s in STAGES[:-1] if s in corners)
        if layout:self.layouts[c][layout]+=1
        early=corners.get(layout[0]) if layout else None;four=corners.get('4C');three=corners.get('3C');one=corners.get('1C')
        for j,h in enumerate(rows):
            i=u.horseid(h);lt=float(late[j]) if late is not None and np.isfinite(late[j]) else None;gain=float(finish[j]-four[j]) if four is not None else None;mid=float(three[j]-one[j]) if three is not None and one is not None else None
            a={'early':float(early[j]) if early is not None else None,'finish':float(finish[j]),'gain':gain,'mid':mid,'late':lt,'course':c,'going':g}
            if i:self.h[i].appendleft(a)
            jockey=norm(h.get('騎手名'))
            if jockey:self.j[(c[0],jockey)].appendleft((float(finish[j]),gain))

def design(x,prev=None):
    a=np.asarray(x,float);rel=centered(a);z=np.column_stack([np.ones(len(a)),rel,a[:,9]*a[:,13],a[:,1]*a[:,12],a[:,11],a[:,13]])
    if prev is None:prev=np.zeros(len(a));has=np.zeros(len(a))
    else:has=np.ones(len(a))
    return np.column_stack([z,prev,has,prev*a[:,13],prev*a[:,1]])

def ranked(y):
    # deterministic rank score; never treat actual corner groups as strict measured distances.
    return 1-2*np.argsort(np.argsort(-y,axis=-1),axis=-1)/(y.shape[-1]-1)

def fit(data):
    if not data:return None
    x=np.concatenate([a for a,b in data]);y=np.concatenate([b for a,b in data]);ok=np.isfinite(y);x=x[ok];y=y[ok]
    if len(y)<100 or not np.all(np.isfinite(x)):return None
    ridge=np.eye(x.shape[1])*20;ridge[0,0]=1e-6;coef=np.linalg.solve(x.T@x+ridge,x.T@y);err=y-x@coef
    return {'coef':coef.tolist(),'sigma':max(.05,float(np.sqrt(np.mean(err**2)))),'n':int(len(y))}

def collect(history,day,include_examples=True):
    byday=u.group_source(history,day);book=History();examples=[]
    for d in sorted(byday):
        pending=[]
        for k,m,rows in byday[d]:
            ids=[str(int(h['馬番'])) for h in rows];corners=corner_targets(m,ids);y=finish_score(rows);late=late_targets(rows);x=book.features(rows,m)
            if include_examples and corners and np.sum(x[:,11]>0)>=len(rows)/2:examples.append((d,x,corners,y,late))
            pending.append((rows,m,corners,y,late))
        # No same-day result is available to historical features, regardless of race order.
        for a in pending:book.observe(*a)
    return book,examples

def train(examples):
    days=sorted({r[0] for r in examples});cut=days[int(len(days)*.7)] if len(days)>=2 else None
    tr=[r for r in examples if cut and r[0]<cut];te=[r for r in examples if cut and r[0]>=cut];sets=defaultdict(list)
    for _,x,c,y,late in tr:
        prev=None
        for st in STAGES:
            t=y if st=='finish' else c.get(st)
            if t is None:continue
            sets[st].append((design(x,prev),t));prev=t
        if late is not None:sets['late'].append((design(x),late))
    models={k:v for k,ds in sets.items() if (v:=fit(ds)) is not None};errors=defaultdict(lambda:[0,0.,0.,0]);race_days=defaultdict(set)
    for d,x,c,y,late in te:
        prev=None
        for st in STAGES:
            t=y if st=='finish' else c.get(st)
            if t is None:continue
            if st not in models:prev=None;continue
            estimate=ranked(design(x,prev)@models[st]['coef']);baseline=ranked(x[:,0] if st=='finish' else (prev if prev is not None else x[:,1]));a=errors[st];a[0]+=1;a[1]+=float(np.mean(abs(estimate-t))*(len(x)-1)/2);a[2]+=float(np.mean(abs(baseline-t))*(len(x)-1)/2);a[3]+=len(x);race_days[st].add(d);prev=estimate
        if late is not None and 'late' in models:
            ok=np.isfinite(late);pr=design(x)@models['late']['coef'];a=errors['late'];a[0]+=1;a[1]+=float(np.mean(abs(pr[ok]-late[ok]))*3);a[2]+=float(np.mean(abs(x[ok,2]-late[ok]))*3);a[3]+=int(ok.sum());race_days['late'].add(d)
    metrics={}
    for st,a in errors.items():
        n=a[0];model=a[1]/n;base=a[2]/n;train_races=len(sets[st]);test_days=len(race_days[st]);passed=bool(train_races>=100 and n>=40 and len({r[0] for r in tr})>=10 and test_days>=5 and model+0.02<base)
        metrics[st]={'train_races':train_races,'test_races':n,'test_days':test_days,'mae':model,'baseline_mae':base,'unit':'秒' if st=='late' else '順位','passed':passed}
    return {'version':VERSION,'cut':cut,'train_races':len(tr),'test_races':len(te),'models':models,'metrics':metrics,'mode':'独立参考・未採用'}

def layout_for(m,book):
    explicit=tuple(s for s in STAGES[:-1] if s in {corner_name(m.get('コーナー名称'+str(i))) for i in range(1,9)})
    if explicit:return explicit,'当該出馬表のコーナー名称'
    freq=book.layouts.get(ctx(m),{});n=sum(freq.values())
    if n>=10:
        layout,hits=Counter(freq).most_common(1)[0]
        if hits/n>=.8:return layout,f'同コースの過去{n}R中{hits}R'
    return (), 'コース構成未取得'

def simulate(x,layout,policy,seed,trials=4096):
    seq=tuple(layout)+('finish',);models=policy['models'];metrics=policy['metrics']
    if not layout or any(not metrics.get(st,{}).get('passed') for st in seq):return None
    rng=np.random.default_rng(seed);n=len(x);prev=None;stages=[];prev_scores=None;loss={};gain={};sd=np.std(x[:,1])
    for st in seq:
        est=design(x)@np.array(models[st]['coef']);coef=np.array(models[st]['coef']);base=np.broadcast_to(est,(trials,n)).copy()
        if prev is not None:base+=prev*coef[-4]+coef[-3]+prev*x[:,13]*coef[-2]+prev*x[:,1]*coef[-1]
        noise=rng.normal(0,models[st]['sigma'],size=(trials,n));cur=ranked(base+noise);ranks=1+(1-cur)*(n-1)/2;stages.append(ranks.mean(axis=0).tolist())
        if prev is not None:
            delta=(cur-prev)*(n-1)/2;loss[st]=(delta<=-2).mean(0).tolist();gain[st]=(delta>=2).mean(0).tolist()
        prev=cur
    order=np.argsort(-prev,axis=1);top=[np.bincount(order[:,:k].ravel(),minlength=n)/trials for k in (1,2,3)];late=None
    if metrics.get('late',{}).get('passed'):
        est=design(x)@models['late']['coef'];rank=ranked(est);late={'relative_seconds':(3*est).tolist(),'level':np.clip(np.floor((rank+1)*2)+1,1,4).astype(int).tolist()}
    return {'stages':list(seq),'mean_rank':stages,'loss2':loss,'gain2':gain,'win':top[0].tolist(),'top2':top[1].tolist(),'top3':top[2].tolist(),'late':late,'trials':trials}

def run(races,current,history,now,state_path):
    day=now.astimezone(u.JST).strftime('%Y%m%d');iso=now.astimezone(u.JST).date().isoformat();path=Path(state_path);state=json.loads(path.read_text());root=state.setdefault('motion_research_v1',{});book,examples=collect(history,day,root.get('day')!=day)
    if root.get('day')!=day:root['policy']=train(examples);root['day']=day
    policy=root['policy'];records=root.setdefault('records',{});official=state.get('elite_pro_v2',{}).get('records',{})
    for key,rec in records.items():
        o=official.get(key,{})
        if o.get('at')==rec['at'] and set(o.get('active',[]))==set(rec['active']) and u.verified(o):rec['result']=o['result']
    hs,rs=current;raw=defaultdict(dict);meta={}
    for m in rs:
        try:meta[u.key(m)]=m
        except (KeyError,ValueError,TypeError):continue
    for h in hs:
        try:raw[u.key(h)][str(int(h['馬番']))]=h
        except (KeyError,ValueError,TypeError):continue
    count=0
    for r in races:
        if r.get('date')!=iso or r.get('completed') or not r.get('elite'):continue
        try:
            e=r['elite'];at=datetime.fromisoformat(e['at']);start=datetime.fromisoformat(e['start']);clock=datetime.now(u.JST)
            if not now<=at<=clock<start or (clock-now).total_seconds()>900:continue
            k=(day,r['venue'],int(r['race']));m=meta[k];ids=[str(h['no']) for h in r['horses'] if not h.get('cancelled')];rows=[raw[k][n] for n in ids]
            if len(ids)<5 or set(ids)!=set(e['active']) or any(u.rank(h) or u.scratch(h) for h in rows):continue
            x=book.features(rows,m);layout,source=layout_for(m,book)
            z=simulate(x,layout,policy,int(hashlib.sha256((day+r['venue']+str(r['race'])).encode()).hexdigest()[:8],16)) if np.sum(x[:,11]>0)>=len(rows)*.8 else None
            if datetime.now(u.JST)>=start:continue
            r['motion_research']={'version':VERSION,'at':e['at'],'start':e['start'],'active':ids,'layout_source':source,'simulation':z,'status':'過去検証基準通過・参考' if z else '検証不足・未表示'}
            if z:
                count+=1;key=f"{iso}|{r['venue']}|{int(r['race'])}";records[key]={'at':e['at'],'active':ids,'candidate':ids[int(np.argmax(z['win']))],'baseline':max(e['probabilities']['win'],key=e['probabilities']['win'].get),'result':None}
        except (KeyError,TypeError,ValueError,ArithmeticError):continue
    u.atomic(path,state);settled=[r for r in records.values() if r.get('result')]
    return {'version':VERSION,'policy':{k:v for k,v in policy.items() if k!='models'},'live':count,'prospective':{'n':len(settled),'hit':sum(r['candidate'] in r['result']['win'] for r in settled),'baseline_hit':sum(r['baseline'] in r['result']['win'] for r in settled)}}

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        out=original(races,current,history,now,raw,history_dir,state_path)
        try:out['motion_research']=run(races,current,history,now,state_path)
        except Exception as exc:print('Observed motion unavailable:',type(exc).__name__,flush=True);out['motion_research']={'version':VERSION,'mode':'既存予想維持・追加学習エラー','error':type(exc).__name__}
        return out
    return process
