"""Independent chronological research; never changes original picks, grades or Kelly ledger."""
import datetime as dt
import math
from collections import defaultdict, Counter
from pathlib import Path
import json, re, hashlib
import numpy as np
import keiba_elite_ultra as u

VERSION='extended-research-v1'
GOINGS=('良','稍重','重','不良')
RULES=(('近走好調',((0,.25),)),('時計上位',((3,.15),)),('相手強度上位',((4,.12),)),('当地・距離適性',((24,.12),(5,.12))),('格・直接対戦',((9,.05),(13,.10))),('近走上昇・安定',((17,.10),(23,.40))),('近走と時計',((0,.20),(3,.15))),('相手強度と近走',((4,.12),(0,.20))),('馬場・距離適性',((6,.12),(5,.12))),('時計・騎手',((3,.15),(7,.08))))

def matches(x,rule):
    return bool(x[14]>=.6 and all(x[i]>=v for i,v in rule))

def lower(h,n):
    if not n:return 0.
    p=h/n;z=1.96
    return max(0.,(p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))

def rule_stats(rows):
    # One independently defined rule per horse; report distinct dates/races AND runner counts.
    out={name:{'n':0,'races':0,'days':set(),'hits':[0,0,0],'necessary':[0,0,0],'total':[0,0,0], 'base':[0.,0.,0.]} for name,_ in RULES}
    for day,venue,x,order in rows:
        for name,rule in RULES:
            a=out[name];selected=[j for j,z in enumerate(x) if matches(z,rule)]
            for k in range(3):a['total'][k]+=k+1
            if not selected:continue
            a['races']+=1;a['days'].add(day);a['n']+=len(selected)
            for k in range(3):
                hits=sum(j in order[:k+1] for j in selected);a['hits'][k]+=hits;a['necessary'][k]+=hits;a['base'][k]+=len(selected)*(k+1)/len(x)
    result={}
    for name,a in out.items():
        n=a['n'];result[name]={'n':n,'races':a['races'],'days':len(a['days']),'hit':a['hits'],'rates':[v/n if n else None for v in a['hits']], 'recall':[v/t if t else None for v,t in zip(a['necessary'],a['total'])], 'base':[v/n if n else None for v in a['base']]}
    return result

def fit_rules(rows):
    ds=sorted({r[0] for r in rows});cut=ds[int(len(ds)*.7)] if len(ds)>=2 else None
    train=[r for r in rows if cut and r[0]<cut];test=[r for r in rows if cut and r[0]>=cut]
    a,b=rule_stats(train),rule_stats(test)
    return compare_rules(a,b,len(train),len(test),cut)

def compare_rules(a,b,ntrain,ntest,cut):
    out={}
    # Fixed rules, no fitting on held-out days; require positive difference in both portions.
    for name,_ in RULES:
        tr,te=a[name],b[name];labels=[]
        for k,l in enumerate(('S','R','P')):
            if min(tr['races'],te['races'])>=50 and min(tr['days'],te['days'])>=10 and tr['rates'][k]>tr['base'][k]+.05 and te['rates'][k]>te['base'][k]+.05:
                labels.append(l)
                if tr['hit'][k]==tr['n'] and te['hit'][k]==te['n']:labels.append(l+'100（過去のみ）')
        # Enforce nested classes; S only if R and P also qualify.
        if 'P100（過去のみ）' not in labels:labels=[l for l in labels if not l.endswith('100（過去のみ）')]
        elif 'R100（過去のみ）' not in labels:labels=[l for l in labels if l!='S100（過去のみ）']
        if 'P' not in labels:labels=[]
        elif 'R' not in labels:labels=[l for l in labels if l.startswith('P')]
        out[name]={'train':tr,'test':te,'labels':labels}
    return {'version':VERSION,'cut':cut,'train_races':ntrain,'test_races':ntest,'rules':out,'note':'条件別の過去着順・参考。信頼度A/Sではない。ルールを実運用で未検証。'}

def scenarios(p,styles,going_delta,gate):
    """60 stress cases, not an estimate of their occurrence probability. Exact PL conditional ranks."""
    result=[];p=np.asarray(p,float);styles=np.asarray(styles,float);gate=np.asarray(gate,float)
    for going in GOINGS:
        for pace in (-1,0,1):
            for bias in (-2,-1,0,1,2):
                # Explicit sensitivity parameters; no measured ground-bias probabilities claimed.
                logits=np.log(np.maximum(p,1e-12))+np.asarray(going_delta[going])-.27*pace*styles+.14*bias*styles
                q=u.softmax(logits);m=len(q);ij=~np.eye(m,dtype=bool)
                pair=np.where(ij,q[:,None]*q[None,:]/np.maximum(1-q[:,None],1e-15),0.)
                mask=ij[:,:,None]&ij[:,None,:]&ij[None,:,:]
                tri=np.where(mask,pair[:,:,None]*q[None,None,:]/np.maximum(1-q[:,None,None]-q[None,:,None],1e-15),0.)
                top2=pair.sum(0)+pair.sum(1);top3=tri.sum((1,2))+tri.sum((0,2))+tri.sum((0,1))
                result.append({'going':going,'pace':pace,'bias':bias,'win':q.tolist(),'top2':top2.tolist(),'top3':top3.tolist()})
    return result

def staged(p,styles,gates,distance,seed,trials=4096):
    """A distinct reference simulation; hypothetical path and stamina, not measured metres."""
    rng=np.random.default_rng(seed);p=np.asarray(p,float);st=np.asarray(styles,float);n=len(p)
    ability=np.log(np.maximum(p,1e-9));ability-=ability.mean()
    gates=np.asarray(gates,float);gates=np.where(np.isfinite(gates),(gates-1)/max(1,n-1),.5)
    latent=rng.normal(size=(trials,n));delay=(rng.random((trials,n))<.06)*rng.uniform(.2,1.2,(trials,n))
    pressure=np.sum(st>.30);pace=rng.choice([-1,0,1],size=(trials,1),p=[.24,.52-.03*min(pressure,5),.24+.03*min(pressure,5)])
    elapsed=np.zeros((trials,n));fatigue=np.zeros_like(elapsed);stages=[];distance=max(600,min(3600,float(distance or 1400)))
    for part in range(5):
        gap=elapsed-elapsed.min(axis=1,keepdims=True);crowd=(gap<1.5).mean(1,keepdims=True)
        outside=np.clip(gates[None,:]+rng.normal(0,.22,(trials,n)),0,1)
        route_cost=outside*.16 if part in (1,2,3) else 0.
        blocked=(rng.random((trials,n))<crowd*.15)*(gap>0)*(gap<2.5)*rng.uniform(0,.4,(trials,n)) if part else delay
        drive=np.clip(gap*.10+(.2 if part>=3 else 0)+rng.normal(0,.06,(trials,n)),0,.6)
        cost=10.-.26*ability-.13*latent+[-.42,-.22,.05,.2,.27][part]*st+route_cost+blocked+rng.normal(0,.18,(trials,n))
        if part>=3:cost+=fatigue*.17*distance/1400-drive
        elapsed+=np.maximum(1,cost)
        fatigue=np.maximum(0,fatigue+.18*np.maximum(st,0)+.1*np.maximum(pace,0)+drive*.18-(.14 if part==2 else 0))
        stages.append(np.argsort(elapsed,axis=1))
    order=stages[-1];top=[np.bincount(order[:,:k].ravel(),minlength=n)/trials for k in (1,2,3)]
    avg_rank=[np.argsort(o,axis=1).mean(axis=0)+1 for o in stages]
    effort=np.clip(np.floor(drive.mean(0)/.15)+1,1,4).astype(int)
    # Joint events from the SAME trial; correlation diagnostics for virtual evaluation only.
    keys=('win','place','pair','exacta','wide','trio','trifecta');events={};best={}
    for k in keys:
        options=[]
        for o in order:
            a,b,c=map(int,o[:3]);pair=tuple(sorted((a,b)));trio=tuple(sorted((a,b,c)))
            options.append({'win':[(a,)],'place':[(int(i),) for i in o[:2 if n<=7 else 3]],'pair':[pair],'exacta':[(a,b)],'wide':[tuple(sorted(t)) for t in ((a,b),(a,c),(b,c))],'trio':[trio],'trifecta':[(a,b,c)]}[k])
        counts=Counter(t for picks in options for t in picks);choice=counts.most_common(1)[0][0];best[k]=[int(i) for i in choice];events[k]=np.array([choice in picks for picks in options],float)
    corr=[]
    for k in keys:
        corr.append([float(np.corrcoef(events[k],events[j])[0,1]) if events[k].std()>0 and events[j].std()>0 else None for j in keys])
    return {'joint_diagnostics':{'kinds':list(keys),'choices':best,'correlation':corr},'trials':trials,'win':top[0].tolist(),'top2':top[1].tolist(),'top3':top[2].tolist(),'stage_mean_rank':[a.tolist() for a in avg_rank],'effort':effort.tolist(),'note':'模式的進路・消耗・中盤回復・仕掛けの仮説。物理計測ではない。'}

def marks(p,sc,ids,rule_hits):
    if not sc:return []
    win=np.array([s['win'] for s in sc]);two=np.array([s['top2'] for s in sc]);three=np.array([s['top3'] for s in sc]);chosen=[];out=[]
    def pick(mark,z,reason):
        avail=[i for i in range(len(ids)) if i not in chosen]
        if not avail:return None
        i=max(avail,key=lambda i:(z[i],-i));chosen.append(i);out.append({'mark':mark,'no':ids[i],'reason':reason});return i
    def weakness(a,i):
        return a[a[:,i]<=np.median(a[:,i])].mean(0) if i is not None else a.mean(0)
    a=pick('◎',p,'現行モデル勝率最大');pick('○',weakness(win,a),'◎が弱い想定条件での勝率（感度分析）');b=pick('▲',two.mean(0),'2着内安定性（想定条件の平均）');pick('△',weakness(two,b),'▲が弱い想定条件での2着内率');c=pick('★',three.mean(0),'残りの馬の3着内率');pick('☆',weakness(three,c),'★が弱い想定条件での3着内率')
    candidates=[i for i in range(len(ids)) if i not in chosen and rule_hits.get(ids[i])]
    if candidates:
        i=max(candidates,key=lambda i:len(rule_hits[ids[i]]));out.append({'mark':'注','no':ids[i],'reason':'時系列検証通過の好走条件（参考）'})
    return out

def fit_profiles(history,day):
    # Source only official historical results before target day. Separate from main ability model.
    byday=u.group_source(history,day);late=defaultdict(list);pace_counts=defaultdict(Counter);sire=defaultdict(lambda:[0,0]);direction=defaultdict(lambda:[0,0]);surface=defaultdict(lambda:[0,0]);horse={};jockey=defaultdict(lambda:[0,0]);pace=defaultdict(Counter);bias=defaultdict(Counter)
    def dr(m):
        s=str(m.get('回り') or m.get('コース回り') or '').strip();return s if s in ('右','左','右回り','左回り') else None
    for date in sorted(byday):
        for k,m,rows in byday[date]:
            d=u.nval(m.get('距離'));g=m.get('馬場');v=k[1];bucket=int(d//200)*200 if d else None;n=len(rows);di=dr(m);surf=m.get('芝ダート区分');ps=[]
            laps=[u.nval(m.get('ハロンタイム'+str(j))) for j in range(1,int(d//200)+1)] if d and d%200==0 and 1200<=d<=3000 else []
            pace_class=None
            if len(laps)>=6 and all(t is not None and 9<=t<=19 for t in laps):
                delta=sum(laps[:3])-sum(laps[-3:]);pace_class=-1 if delta>1.5 else 1 if delta< -1.5 else 0
                pace_counts[(v,bucket,g)][str(pace_class)]+=1
            finals=[u.nval(h.get('上がり3F')) for h in rows];known=[x for x in finals if x is not None and 25<=x<=65];median=float(np.median(known)) if len(known)>=n/2 else None
            for h in rows:
                hit=int(u.rank(h)<=3);i=u.horseid(h);s=str(h.get('父馬名') or '').strip();j=str(h.get('騎手名') or '').strip();pos=u.earlypos(h,m)
                for store,key in ((sire,(s,bucket,g,surf) if s and bucket and g and surf else None),(direction,(i,di) if i and di else None),(surface,(i,surf) if i and surf else None),(jockey,(j,v) if j else None)):
                    if key:store[key][0]+=1;store[key][1]+=hit
                if i:
                    horse[i]=(v,date,j)
                    t=u.nval(h.get('上がり3F'))
                    if median is not None and t is not None and 25<=t<=65:
                        late[i].append((median-t,pace_class));late[i]=late[i][-12:]
                if pos is not None:ps.append((pos,hit))
            # Actual pace requires section clocks; do not relabel early position as measured pace.
            if len(ps)==n:
                winners=[pos for pos,hit in ps if hit];bias[(v,bucket,g)][str(int(np.sign(np.mean(winners))))]+=1
    return sire,direction,surface,horse,jockey,bias,dr,late,pace_counts,len(byday),sum(len(x) for x in byday.values())

def race_reference(r,raw,m,book,policy,fit,profiles,day):
    e=r['elite'];ids=[str(h['no']) for h in r['horses'] if not h.get('cancelled')];rows=[raw[n] for n in ids]
    if set(ids)!=set(e['active']) or any(u.rank(h) or u.scratch(h) for h in rows):return None
    x,notes=book.project(rows,m,day);p=np.array([e['probabilities']['win'][n] for n in ids]);
    if not np.all(np.isfinite(p)) or abs(p.sum()-1)>1e-4:return None
    styles=[n['extra'][5] if n['extra'][6]>0 else 0 for n in notes];going_delta={};rh={};detail={}
    sire,directions,surfaces,horses,jockey,bias,dr,late,pace_counts,_,_=profiles;d=u.nval(m.get('距離'));bucket=int(d//200)*200 if d else None;g=m.get('馬場');surf=m.get('芝ダート区分');di=dr(m)
    for going in GOINGS:
        vals=[]
        for h in rows:
            hist=list(book.hist.get(u.horseid(h),[]));a=[q['y'] for q in hist if q['going']==going];b=[q['y'] for q in hist];vals.append(.45*(sum(a)/(len(a)+5)-sum(b)/(len(b)+5)) if a else 0.)
        going_delta[going]=vals
    # Preserve original model. Scenario baseline removes current-going sensitivity increment where available.
    if g in going_delta:
        current=going_delta[g];going_delta={k:[a-b for a,b in zip(v,current)] for k,v in going_delta.items()}
    sc=scenarios(p,styles,going_delta,[0]*len(ids));actual=[s for s in sc if s['going']==g] or sc
    def stat(a):return {'n':a[0],'top3':a[1]/a[0]} if a and a[0] else None
    for n,h,z,note in zip(ids,rows,x,notes):
        i=u.horseid(h);s=str(h.get('父馬名') or '').strip();prev=horses.get(i);j=str(h.get('騎手名') or '').strip();hist=list(book.hist.get(i,[]));runs=len(hist)
        rh[n]=[{'condition':name,'labels':policy['rules'][name]['labels'],'test':policy['rules'][name]['test']} for name,rule in RULES if matches(z,rule) and policy['rules'][name]['labels']]
        detail[n]={'sire':stat(sire.get((s,bucket,g,surf))) if s else None,'direction':stat(directions.get((i,di))) if i and di else None,'surface':stat(surfaces.get((i,surf))) if i and surf else None,'transport':None,'venue_change':bool(prev and prev[0]!=r['venue']) if prev else None,'jockey_change':bool(prev and prev[2]!=j) if prev and j and prev[2] else None,'growth':float(z[17]) if runs>=4 else None,'run_count':runs,'style':note['style'],'jockey':stat(jockey.get((j,r['venue']))),'going_runs':note['going_runs'],'geometry':None,'sectional':{'n':len(late[i]),'late3f_relative_seconds':float(np.mean([v for v,_ in late[i]]))} if i in late else None,'workout':None,'trainer_comment':None}
    sim=staged(p,styles,[u.nval(h.get('枠番'),float('nan')) for h in rows],d,int(hashlib.sha256((day+r['venue']+str(r['race'])).encode()).hexdigest()[:8],16))
    return {'version':VERSION,'simulation':sim,'at':e['at'],'start':e['start'],'active':ids,'going':g,'scenarios':sc,'marks':marks(p,actual,ids,rh),'conditions':rh,'details':detail,'past_bias':dict(bias.get((r['venue'],bucket,g),{})),'past_pace':dict(pace_counts.get((r['venue'],bucket,g),{})),'note':'60通りの感度分析。発生確率未推定。現行予想・信頼度・ケリーに自動加点なし。'}

def run(races,current,history,now,state_path):
    day=now.astimezone(u.JST).strftime('%Y%m%d');iso=now.astimezone(u.JST).date().isoformat();path=Path(state_path);state=json.loads(path.read_text());root=state.setdefault('extended_research_v1',{});need=root.get('day')!=day
    book,examples=u.dataset(history,day,need)
    if need:
        root['policy']=fit_rules(examples);root['day']=day;u.atomic(path,state)
    policy=root['policy'];profiles=fit_profiles(history,day)
    records=root.setdefault('records',{});official=state.get('elite_pro_v2',{}).get('records',{})
    for key,rec in records.items():
        o=official.get(key,{})
        if o.get('at')==rec['at'] and set(o.get('active',[]))==set(rec['active']) and u.verified(o):
            rec['result']=o['result']
    settled=[a for a in records.values() if a.get('result')]
    audit={'n':len(settled),'hit':sum(a['candidate'] in a['result']['win'] for a in settled),'baseline_hit':sum(a['baseline'] in a['result']['win'] for a in settled)}
    hs,rs=current;raw=defaultdict(dict);meta={}
    for m in rs:
        try:meta[u.key(m)]=m
        except (KeyError,ValueError,TypeError):continue
    for h in hs:
        try:raw[u.key(h)][str(int(h['馬番']))]=h
        except (KeyError,ValueError,TypeError):continue
    today_results=defaultdict(list)
    for k,m in meta.items():
        st=u.starttime(iso,m);rr=[h for h in raw[k].values() if not u.scratch(h)]
        if k[0]!=day or st is None or not st<now or len(rr)<5 or sorted(u.rank(h) or 0 for h in rr)!=list(range(1,len(rr)+1)):continue
        if u.nval(m.get('頭数')) not in (len(rr),len(raw[k])):continue
        pos=[u.earlypos(h,m) for h in rr if u.rank(h)<=3]
        if len(pos)==3 and all(x is not None for x in pos):today_results[(k[1],m.get('馬場'))].append(float(np.mean(pos)))
    n=0;errors=0
    for r in races:
        if r.get('date')!=iso or r.get('completed') or not r.get('elite'):continue
        try:
            e=r['elite'];start=dt.datetime.fromisoformat(e['start']);at=dt.datetime.fromisoformat(e['at']);clock=dt.datetime.now(u.JST)
            if not now<=at<=clock<start or (clock-now).total_seconds()>900:continue
            k=(day,r['venue'],int(r['race']));z=race_reference(r,raw[k],meta[k],book,policy,None,profiles,day)
            if z and dt.datetime.now(u.JST)<start:
                observed=today_results.get((r['venue'],z['going']),[]);z['today_early_position']={'races':len(observed),'mean':float(np.mean(observed)) if observed else None,'source_at':now.isoformat()}
                r['extended_research']=z;n+=1
                key=f"{iso}|{r['venue']}|{int(r['race'])}";ids=z['active'];candidate=ids[int(np.argmax(z['simulation']['win']))];baseline=max(e['probabilities']['win'],key=e['probabilities']['win'].get)
                records[key]={'at':z['at'],'start':z['start'],'active':ids,'candidate':candidate,'baseline':baseline,'result':None}
        except (KeyError,ValueError,TypeError,ArithmeticError):errors+=1
    u.atomic(path,state)
    print('Extended research:',n,'races; errors',errors,flush=True)
    return {'version':VERSION,'policy':policy,'history_days':profiles[-2],'history_races':profiles[-1],'live':n,'errors':errors,'prospective':audit,'mode':'参考・実運用未検証'}

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:result['extended_research']=run(races,current,history,now,state_path)
        except Exception as exc:
            print('Extended research unavailable:',type(exc).__name__,flush=True);result['extended_research']={'version':VERSION,'mode':'既存予想維持・追加解析エラー','error':type(exc).__name__}
        return result
    return process
