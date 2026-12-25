"""KeibaAI V3 prospective challenger. Legacy forecasts and results are not replaced."""
import copy,hashlib,json,math,os,re
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from collections import defaultdict
from itertools import combinations
import numpy as np
from keiba_v3_history import History
from keiba_v3_traits import scenario_adjust

JST=ZoneInfo('Asia/Tokyo')
VERSION='v3-20261225-1'
KINDS=('win','pair','wide')
MODELS=('base','ability','course','condition','flow','ensemble')
W=dict(recent=25,sp=10,klass=10,time=8,distance=10,jockey=8,pace=8,going=9,bias=5,gate=4,weight=3)
N=20000
def num(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None
def cap(x,lo,hi):return max(lo,min(hi,x))
def val(d,k):
    v=num(d.get(k));return v if v is not None and 0<=v<=100 else None
def average(d,weights):
    return sum(w*(val(d,k) if val(d,k) is not None else 50) for k,w in weights.items())/sum(weights.values())
def load(p,default):
    if not p.exists():return default
    return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8');t.replace(p)
def stamp(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError('timestamp timezone')
    return t
def horse(n):
    if not str(n).isdigit() or int(n)<=0:raise ValueError('horse')
    return str(int(n))
def pair(n):
    x=[horse(z) for z in str(n).split('-')]
    if len(x)!=2 or len(set(x))!=2:raise ValueError('pair')
    return '-'.join(sorted(x,key=int))
def rid(r):return f"{r['date']}|{r['venue']}|{int(r['race'])}"
def top(d):return min(d.items(),key=lambda x:(-x[1],tuple(map(int,x[0].split('-')))))
def dist(f):
    w={horse(k):float(v) for k,v in f['win'].items()}
    result={'win':w}
    for k in ('pair','wide'):
        rows=f[k]
        pairs={pair(a):float(b) for a,b in rows.items()} if isinstance(rows,dict) else {pair(x['pair']):float(x['p']) for x in rows}
        result[k]=pairs
    expected={pair(a+'-'+b) for a,b in combinations(w,2)}
    if len(w)<3 or any(set(result[k])!=expected for k in ('pair','wide')):raise ValueError('incomplete probability table')
    for k,total in zip(KINDS,(1,1,3)):
        if any(not math.isfinite(x) or not 0<=x<=1 for x in result[k].values()) or abs(sum(result[k].values())-total)>.012:raise ValueError('probability sum')
    return result
def settled(o,active):
    a={k:set() for k in KINDS}
    for k,v in o.items():
        kind,_,choice=k.partition(':')
        if kind in a and type(v) is int and v>0:a[kind].add(horse(choice) if kind=='win' else pair(choice))
    if [len(a[k]) for k in KINDS]!=[1,1,3]:raise ValueError('incomplete/tied outcome')
    trio={n for c in a['wide'] for n in c.split('-')}
    two=set(next(iter(a['pair'])).split('-'))
    if len(trio)!=3 or not trio<=active or not two<=trio or not a['win']<=two or a['wide']!={pair(x+'-'+y) for x,y in combinations(trio,2)}:raise ValueError('outcome mismatch')
    return {k:sorted(v) for k,v in a.items()}
def trajectory(scores,styles,noise,profiles,extras,distance,rng,n):
    """Six hypothetical sectors, latent relative duration. Not physical timing."""
    m=len(scores);st=np.asarray(styles);scores=np.asarray(scores);noise=np.asarray(noise)
    endurance=cap(distance/1400,.65,1.7);front=int(np.sum(st>0));high=cap(.20+.14*max(0,front-1),.15,.75)
    u=rng.random((n,1));pace=np.where(u<high,1.,np.where(u<high+.30*(1-high),-1.,0.))
    form=rng.normal(size=(n,m))*noise*.65
    burst=st+rng.normal(size=(n,m))*.45
    elapsed=np.zeros((n,m));fatigue=np.zeros((n,m));parts=[]
    for j in range(6):
        gap=elapsed-elapsed.min(axis=1,keepdims=True)
        crowd=np.mean(gap<3,axis=1,keepdims=True)
        if j==0:traffic=(rng.random((n,m))<.07)*rng.uniform(.5,3,(n,m))
        else:traffic=(rng.random((n,m))<np.clip(.04+.15*crowd+.03*(st<0),.03,.35))*(gap>.5)*(gap<9)*rng.uniform(.2,1.6,(n,m))
        role=np.array([-2.,-1.3,-.65,.15,.75,1.35])[j]*burst
        adj=(pace==1)*np.array([x[2] for x in extras])+(pace==-1)*np.array([x[0] for x in extras])+(pace==0)*np.array([x[1] for x in extras])
        speed=.22*(scores-50+form+.55*rng.normal(size=(n,m))*noise+adj)
        cost=100-speed+role+traffic+pace*[-1.8,-1,-.5,.3,.7,1.1][j]
        if j>=3:cost+=fatigue*([0,0,0,.25,.50,.85][j])*endurance*np.array(profiles)
        cost=np.clip(cost,70,134);elapsed+=cost;parts.append(elapsed.copy())
        if j<3:fatigue+=np.maximum(0,.7*burst+.4*pace+.3*(gap<2)+.07*np.maximum(0,100-cost))
    return elapsed, np.stack(parts,axis=1),pace[:,0]
def sim(hs,r,kind,seed):
    nos=[str(x['no']) for x in hs];m=len(nos);d=num(r.get('distance')) or 1400
    ratings=[h.get('ratings',{}) for h in hs]
    a=[average(x,{k:v for k,v in W.items() if k not in ('going','gate','bias','weight','pace')}) for x in ratings]
    c=[average(x,{'distance':20,'going':25,'gate':10,'bias':20,'pace':15,'jockey':10}) for x in ratings]
    condition=[average(h.get('condition',{}),{'body':50,'rest':35,'transport':15}) for h in hs]
    # Actual video proxy not included until prospectively validated separately.
    score={'ability':a,'course':[.60*x+.40*y for x,y in zip(a,c)],'condition':[.78*x+.22*y for x,y in zip(a,condition)],'flow':[.62*x+.28*y+.10*z for x,y,z in zip(a,c,condition)]}[kind]
    noise=[];styles=[];profiles=[];extra=[];lead=sum(h.get('style')=='front' for h in hs)
    for h,x in zip(hs,ratings):
        pr=h.get('raceflow_profile',{})
        noise.append((9+.6*sum(val(x,k) is None for k in W))*cap(num(pr.get('variation')) or 1,.75,1.25))
        styles.append({'front':1.,'stalk':0.,'close':-1.}.get(h.get('style'),0))
        profiles.append(cap(num(pr.get('stamina')) or 1,.8,1.2))
        extra.append([cap(scenario_adjust(h,p,lead)+(num(h.get('_extra')) or 0),-8,8) if kind=='flow' else 0 for p in ('slow','middle','high')])
    rng=np.random.default_rng(seed); wins=np.zeros(m,dtype=np.int64);p=np.zeros((m,m),dtype=np.int64);w=p.copy();example=None
    for i in range(0,N,4000):
        elapsed,parts,pace=trajectory(score,styles,noise,profiles,extra,d,rng,min(4000,N-i))
        order=np.argsort(elapsed,axis=1)[:,:3];wins+=np.bincount(order[:,0],minlength=m)
        for aa,bb in ((0,1),(0,2),(1,2)):
            x=np.minimum(order[:,aa],order[:,bb]);y=np.maximum(order[:,aa],order[:,bb]);z=np.bincount(x*m+y,minlength=m*m).reshape(m,m);w+=z
            if bb==1:p+=z
        if example is None and kind=='flow':
            # Same model trial, cumulative relative durations, not an actual clock.
            example={'nos':nos,'times':parts[0].T.round(4).tolist(),'pace':int(pace[0])}
    result={'win':{no:int(wins[i])/N for i,no in enumerate(nos)},'pair':{},'wide':{}}
    for i,j in combinations(range(m),2):
        k=pair(nos[i]+'-'+nos[j]);result['pair'][k]=int(p[i,j])/N;result['wide'][k]=int(w[i,j])/N
    return result,example
def stats(rows,model,kind):
    ys=[];bs=[]
    for r in rows:
        k,p=r['picks'][model][kind];y=int(k in r['outcome'][kind]);ys.append(y);bs.append((p-y)**2)
    return {'n':len(ys),'hits':sum(ys),'hit':sum(ys)/len(ys) if ys else None,'brier':float(np.mean(bs)) if bs else None}
def split(rows):
    days=sorted({r['day'] for r in rows})
    if len(days)<5:return [],[]
    cutoff=days[-max(2,math.ceil(len(days)*.30))]
    return [r for r in rows if r['day']<cutoff],[r for r in rows if r['day']>=cutoff]
def choose(rows,minimum=150):
    rows=sorted(rows,key=lambda r:(r['day'],r['key']));tr,te=split(rows)
    decision={}
    for kind in KINDS:
        b=stats(te,'base',kind);out={'model':'base','status':'WAIT','n':len(rows),'days':len({r['day'] for r in rows}),'train':len(tr),'test':len(te),'base':b}
        if len(rows)>=minimum and len(tr)>=int(minimum*.55) and len(te)>=int(minimum*.30):
            # Candidate selected on training only; one challenger judged on later days.
            best=min(MODELS[1:],key=lambda m:(stats(tr,m,kind)['brier'],-stats(tr,m,kind)['hit'],m))
            c=stats(te,best,kind);out.update(challenger=best,candidate=c,status='BASELINE')
            if c['brier']<b['brier']-.005 and c['hit']>=b['hit']:
                out.update(model=best,status='ADOPT')
        decision[kind]=out
    return decision
def bin_key(p):return min(9,int(p*10))
def wilson(h,n):
    if n==0:return 0
    z=1.96;q=h/n;return max(0,(q+z*z/(2*n)-z*math.sqrt(q*(1-q)/n+z*z/(4*n*n)))/(1+z*z/n))
def calibrate(rows,model,kind,prob):
    tr,te=split(rows);b=bin_key(prob)
    def matched(a):return [r for r in a if bin_key(r['picks'][model][kind][1])==b]
    a,z=matched(tr),matched(te);s=stats(z,model,kind)
    result={'empirical':s['hit'],'n':s['n'],'hits':s['hits'],'days':len({r['day'] for r in z}),'lower':wilson(s['hits'],s['n']),'calibrated':None,'status':'WAIT'}
    if len(a)>=30 and len(z)>=20:
        u=stats(a,model,kind);q=(u['hits']+10*(b+.5)/10)/(len(a)+10)
        loss=float(np.mean([(q-int(r['picks'][model][kind][0] in r['outcome'][kind]))**2 for r in z]))
        if loss<s['brier']-.002:result.update(calibrated=q,status='ADOPT')
        else:result['status']='BASELINE'
    return result
def grade(p,ev,cov,agree):
    # Separate empirical evidence grade. A/S are never implied by Monte Carlo count.
    if cov<.9 or agree<.75:return 'WAIT'
    effective=ev['calibrated'] if ev['calibrated'] is not None else p
    if p>=.8 and effective>=.8 and ev['n']>=100 and ev['days']>=5 and ev['lower']>=.70:return 'S'
    if p>=.7 and effective>=.7 and ev['n']>=40 and ev['days']>=3 and ev['lower']>=.60:return 'A'
    return 'WAIT'
def reconcile(records,ledger,today):
    invalid=0
    for k,r in records.items():
        if 'outcome' in r:continue
        try:
            f=ledger['forecasts'][k];o=ledger['outcomes'][k]
            if set(map(horse,f.get('final_active',[])))!=set(r['active']):raise ValueError('changed roster')
            if not stamp(r['forecast_at'])<=stamp(r['saved_at'])<stamp(r['start']):raise ValueError('late snapshot')
            # Freeze only if the saved snapshot is still the final pre-race base timestamp.
            if r['forecast_at']!=f['at'] or stamp(f['start'])!=stamp(r['start']):raise ValueError('superseded snapshot')
            r['outcome']=settled(o,set(r['active']))
        except (KeyError,TypeError,ValueError,AttributeError):invalid+=1
    return invalid
def audit(rows):
    groups=defaultdict(lambda:[0,0]);hyp=defaultdict(int)
    for r in rows:
        for model in MODELS:
            for kind in KINDS:
                k,p=r['picks'][model][kind];hit=int(k in r['outcome'][kind])
                for group in (r['venue'],r['course'],'確率帯'+str(bin_key(p)*10)):
                    x=groups[group+'|'+model+'|'+kind];x[0]+=1;x[1]+=hit
        for kind in KINDS:
            k,p=r['picks']['base'][kind]
            if k not in r['outcome'][kind]:
                if r['coverage']<.9:hyp['能力欠損あり']+=1
                if r['picks']['flow'][kind][0]!=k:hyp['展開モデルとの不一致']+=1
                if r['picks']['course'][kind][0]!=k:hyp['馬場・コースモデルとの不一致']+=1
                if r['picks']['condition'][kind][0]!=k:hyp['コンディションモデルとの不一致']+=1
    return {'groups':{k:{'n':v[0],'hits':v[1]} for k,v in groups.items()},'miss_flags':dict(hyp)}
def report(summary):
    a=summary.get('keiba_v3',{});lines=[f"V3：保存{a.get('saved',0)}R／検証{a.get('matched',0)}R／{a.get('days',0)}日"]
    for k,label in zip(KINDS,('単勝','馬連','ワイド')):
        v=a.get('global',{}).get(k,{})
        lines.append(f"{label}：{v.get('status','WAIT')} / {v.get('model','base')}（比較{v.get('test',0)}R）")
    return '\n'.join(lines)
def run(races,current,history,t,ledger_path):
    path=Path(ledger_path).parent/'keiba-v3-state.json';state=load(path,{'version':VERSION,'records':{}})
    if state.get('version')!=VERSION:raise ValueError('state version mismatch')
    records=state['records'];ledger=load(Path(ledger_path),{})
    today=t.astimezone(JST).date().isoformat();reconcile(records,ledger,today)
    rows=[r for r in records.values() if 'outcome' in r and r['day']<today]
    cutoff=(datetime.fromisoformat(today).date()-timedelta(days=1095)).isoformat()
    rows=[r for r in rows if r['day']>=cutoff]
    gd=choose(rows);group=defaultdict(list)
    for r in rows:group[r['course']].append(r)
    cds={k:choose(v,minimum=100) for k,v in group.items() if len(v)>=100}
    pending=[]
    for r in races:
        k=rid(r);f=ledger.get('forecasts',{}).get(k,{})
        if r.get('completed') or r['date']!=today or f.get('at')!=t.isoformat():continue
        try:
            if stamp(f['start'])<=datetime.now(JST):continue
            b=dist(f);h=[x for x in r['horses'] if not x.get('cancelled')]
            if set(map(lambda x:horse(x['no']),h))!=set(b['win']):continue
            pending.append((r,k,f,b,h))
        except (KeyError,TypeError,ValueError):continue
    hist=None;src={};meta={}
    if pending:
        try:
            from update import key
            hh,rr=current;meta={key(m):m for m in rr};src={(key(h),str(h['馬番'])):h for h in hh}
            hist=History(history,t.strftime('%Y%m%d'))
        except Exception as e:print('V3 historical feature fallback:',type(e).__name__,flush=True)
    for r,k,f,b,hs in pending:
        try:
            hlist=[];notes={};evidence={}
            rk=(today.replace('-',''),r['venue'],int(r['race']))
            for h in hs:
                q=copy.deepcopy(h);q.setdefault('ratings',{});q.setdefault('condition',{})
                n=[];e={}
                if hist:
                    try:q,e,n=hist.features(r,meta[rk],src[(rk,str(h['no']))],q)
                    except (KeyError,TypeError,ValueError,AttributeError):n=['詳細履歴不明。既存能力値を使用。']
                else:n=['詳細履歴不明。既存能力値を使用。']
                for field in ('paddock','warmup','training','comment'):q.get('condition',{}).pop(field,None)
                hlist.append(q);notes[str(h['no'])]=n;evidence[str(h['no'])]=e
            cov=float(np.mean([sum(w for a,w in W.items() if val(h.get('ratings',{}),a) is not None)/100 for h in hlist]))
            course=r['venue']+' '+str(r.get('distance') or '?')+'m';pred={'base':b};replay=None
            for mode in MODELS[1:-1]:
                seed=int.from_bytes(hashlib.sha256((k+VERSION+mode).encode()).digest()[:8],'big')
                pred[mode],ex=sim(hlist,r,mode,seed)
                if ex:replay=ex
            variants=MODELS[1:-1]
            pred['ensemble']={kind:{key:sum(pred[m][kind][key] for m in variants)/len(variants) for key in b[kind]} for kind in KINDS}
            pred={mode:dist(v) for mode,v in pred.items()}
            picks={m:{kind:list(top(p[kind])) for kind in KINDS} for m,p in pred.items()}
            saved=datetime.now(JST)
            if saved>=stamp(f['start']):continue
            raw={'key':k,'day':today,'venue':r['venue'],'course':course,'active':sorted(b['win'],key=int),'forecast_at':f['at'],'saved_at':saved.isoformat(),'start':f['start'],'coverage':cov,'picks':picks}
            if k in records and 'outcome' in records[k]:continue
            records[k]=raw
            group_rows=group.get(course,[]);specific=cds.get(course,{})
            out={}
            for kind in KINDS:
                local=specific.get(kind,{})
                decision=local if local.get('status')=='ADOPT' else gd[kind]
                m=decision['model'];choice,p=picks[m][kind]
                agree=sum(picks[x][kind][0]==choice for x in variants)/len(variants)
                ev=calibrate(group_rows if local.get('status')=='ADOPT' else rows,m,kind,p)
                out[kind]={'key':choice,'prob':p,'model':m,'scope':course if local.get('status')=='ADOPT' else '全体','grade':grade(p,ev,cov,agree),'evidence':ev,'agreement':agree,'variants':{x:picks[x][kind] for x in MODELS}}
            marks={no:mark for no,mark in zip(sorted(pred[out['win']['model']]['win'],key=lambda no:(-pred[out['win']['model']]['win'][no],int(no))),('◎','○','▲','△','☆'))}
            r['keiba_v3']={'version':VERSION,'snapshot':saved.isoformat(),'coverage':cov,'course':course,'picks':out,'marks':marks,'notes':notes,'observations':evidence,'replay':replay,'trials_each':N,'video':'別欄・実映像未検証につき加算なし'}
        except Exception as e:print('V3 race skipped',k,type(e).__name__,flush=True)
    # Archived earlier matched/unmatched records kept for rolling 3-year comparison; legacy state never touched.
    state['records']={k:r for k,r in records.items() if r['day']>=cutoff}
    save(path,state)
    return {'version':VERSION,'saved':len(state['records']),'matched':len(rows),'days':len({r['day'] for r in rows}),'global':gd,'courses':cds,'audit':audit(rows),'pending':len(pending),'published':sum('keiba_v3' in r for r in races),'unmatched':sum('outcome' not in r for r in state['records'].values()),'note':'旧予測は保持。V3の別欄のみ検証済み候補へ切替。'}
def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:
            result['keiba_v3']=run(races,current,history,now,state_path)
            print(report(result),flush=True)
        except Exception as e:
            result['keiba_v3']={'status':'ERROR','note':'既存予測を維持','error_type':type(e).__name__}
            print('V3 fallback:',type(e).__name__,flush=True)
        return result
    return process
