"""Four-section stochastic race model. Units are relative, not measured race times."""
import numpy as np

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


def build_margins(history,key,rank,num):
    """Signed race-time margins (seconds per 1000m); only unambiguous timed fields."""
    from collections import defaultdict
    fields=defaultdict(dict)
    for hh,rr in history:
        mm={key(m):m for m in rr}
        for h in hh:
            try:
                k=key(h); p=rank(h); t=num(h.get("タイム")); d=num(mm[k].get("距離"))
                no=int(h["馬番"])
                if p and t and d and 10<=t/10<=400 and 500<=d<=5000:
                    fields[k][no]=(p,t/10,d)
            except (KeyError,TypeError,ValueError):continue
    out={}
    for k,rows in fields.items():
        first=[v for v in rows.values() if v[0]==1]; second=[v for v in rows.values() if v[0]==2]
        if len(first)!=1 or len(second)!=1 or len(rows)<3:continue
        w=first[0][1]; t2=second[0][1]; d=first[0][2]
        if t2<w or any(t<w or dd!=d for _,t,dd in rows.values()):continue
        for no,(p,t,_) in rows.items():
            gap=(t2-w if p==1 else w-t)*1000/d
            out[(k,no)]=float(np.clip(gap,-8,5))
    return out

def flow_profile(allpast,dist,rank,num,margins):
    """Shrink estimates based on strictly previous races toward neutral defaults."""
    vals=[]; same=[]; gaps=[]
    for k,h,m in allpast[:10]:
        p=rank(h); n=num(m.get("頭数")); d=num(m.get("距離"))
        if p and n and 1<n and p<=n:
            x=(n-p)/(n-1); vals.append(x)
            if dist and d and abs(dist-d)<=200:same.append(x)
        try:g=margins.get((k,int(h["馬番"])))
        except (KeyError,ValueError,TypeError):g=None
        if g is not None:gaps.append(g)
    # Shrink variability: estimate dispersion, not average finish position.
    n=len(vals)
    ratio=1.
    if n>=3:
        sd=float(np.std(vals,ddof=1))
        # Stable horses have lower variability; default dispersion is ~0.3.
        raw=float(np.clip(sd/.30,.75,1.25))
        ratio=1+(raw-1)*n/(n+3)
    stamina=1.
    if len(same)>=2 and n:
        stamina=float(np.clip(1-.55*(float(np.mean(same))-float(np.mean(vals)))*len(same)/(len(same)+4),.8,1.2))
    adj=3*float(np.mean(np.tanh(np.array(gaps)/1.8)))*len(gaps)/(len(gaps)+5) if gaps else 0.
    return {"variation":round(ratio,4),"stamina":round(stamina,4),"margin_adjust":round(adj,4),"prior_runs":n,"distance_runs":len(same),"margin_runs":len(gaps),"source":"発走日前の過去10走・縮小推定"}

"""Four-section stochastic race model. Units are relative, not measured race times."""
import numpy as np

def flow_times_v1(scores,noise,styles,rng,b,distance=1400,pace="auto"):
    m=len(scores)
    try:d=float(distance)
    except (ValueError,TypeError):d=1400.
    if not np.isfinite(d) or d<=0:d=1400.
    endurance=np.clip(d/1400.,.65,1.6)
    st=-np.asarray(styles,dtype=float)/3.
    # Shared pace scenario, with stronger contention if more natural leaders.
    prob=min(.76,.20+.14*max(0,int(np.sum(st>0))-1))
    u=rng.random((b,1))
    p=np.where(u<prob,1.,np.where(u<prob+(1-prob)*.30,-1.,0.))
    if pace in ("high","slow","middle"):p=np.full((b,1),{"high":1.,"slow":-1.,"middle":0.}[pace])
    burst=np.clip(st+.65*rng.normal(size=(b,m)),-2,2)
    form=.78*rng.normal(size=(b,m))*noise
    delay=(rng.random((b,m))<.075)*rng.uniform(.6,2.4,(b,m))
    elapsed=np.zeros((b,m)); fatigue=np.zeros((b,m))
    for part in range(4):
        if part:
            gap=elapsed-elapsed.min(axis=1,keepdims=True)
            crowd=np.mean(gap<5.0,axis=1,keepdims=True)
            traffic=(rng.random((b,m))<np.clip(.07+.24*crowd+.035*(m-8)+.08*(st<0),.03,.55))*(gap>1.0)*(gap<12.0)*rng.uniform(.4,2.0,(b,m))
        else:
            gap=np.zeros((b,m)); traffic=delay
        # Different running roles across the race. The leader can tire; late runners can advance.
        role=(-2.25,-1.0,.55,1.35)[part]*burst
        speed=.22*(scores-50+form+.68*rng.normal(size=(b,m))*noise)
        cost=100-speed+role+traffic+(-1.5,-.9,.35,.9)[part]*p
        if part>=2:
            cost+=fatigue*(.60 if part==2 else 1.35)*endurance
            cost+=.75*p*st
        cost=np.clip(cost,70.,132.)
        elapsed+=cost
        if part<2:
            # Actual early position, early expenditure and shared pace affect later effort.
            g=elapsed-elapsed.min(axis=1,keepdims=True)
            fatigue+=np.maximum(0,.85*burst+.70*p+.5*(g<2.2)+.12*np.maximum(0,100-cost))
    return elapsed

def wrap_review(original,simulate):
    """Compare both engines on matched pre-start samples; don't rewrite past results."""
    import json,hashlib,copy
    from pathlib import Path
    from datetime import datetime
    def read(p,default):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default
    def write(p,x):
        t=p.with_suffix(".tmp")
        t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding="utf-8");t.replace(p)
    def compact(f):
        out={"win":f["win"]}
        for k in ("pair","wide","trio"):
            rows=f.get(k,[]) if k!="trio" else f.get("visual_extra",{}).get(k,[])
            if rows:out[k]=max(rows,key=lambda x:x["p"])["pair"]
        return out
    def summary(records,ledger):
        sums={k:{"loss":0.,"win":0,"pair":0,"wide":0,"trio":0} for k in ("old","new")};n=0
        for key,z in records.items():
            f=ledger["forecasts"].get(key,{})
            o=ledger["outcomes"].get(key,{})
            if f.get("at")!=z["at"] or not f.get("final_active"):continue
            active={str(x) for x in f["final_active"]}
            if active!=set(z["old"]["win"]) or active!=set(z["new"]["win"]):continue
            winners=[x[4:] for x,v in o.items() if x.startswith("win:") and v>0]
            pairs=[x[5:] for x,v in o.items() if x.startswith("pair:") and v>0]
            wides=[x[5:] for x,v in o.items() if x.startswith("wide:") and v>0]
            if len(winners)!=1 or len(pairs)!=1 or len(wides)!=3:continue
            trio=set(x for p in wides for x in p.split("-"))
            if len(trio)!=3 or not trio<=active or winners[0] not in pairs[0].split("-") or not set(pairs[0].split("-"))<=trio:continue
            from itertools import combinations
            if set(wides)!={"-".join(sorted(p,key=int)) for p in combinations(trio,2)}:continue
            key3="-".join(sorted(trio,key=int)); y=winners[0]
            if not all(all(k in z[v] for k in ("win","pair","wide","trio")) for v in ("old","new")):continue
            n+=1
            for v in ("old","new"):
                p=z[v];s=sums[v];s["loss"]-=float(np.log(max(.5/100000,p["win"][y])));s["win"]+=int(max(p["win"],key=p["win"].get)==y)
                s["pair"]+=int(p["pair"]==pairs[0]);s["wide"]+=int(p["wide"] in wides);s["trio"]+=int(p["trio"]==key3)
        return {"n":n,"saved":len(records),**{v:{k:(x/n if n else None) for k,x in z.items()} for v,z in sums.items()}}
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:
            path=Path(state_path); ledger=read(path,{"forecasts":{},"outcomes":{}})
            cp=path.parent/"raceflow-v2-comparison.json"; records=read(cp,{})
            for r in races:
                k=f"{r['date']}|{r['venue']}|{r['race']}";f=ledger["forecasts"].get(k,{})
                if r.get("completed") or f.get("at")!=now.isoformat() or f.get("engine_version")!="raceflow-v2":continue
                start=datetime.fromisoformat(f["start"])
                if start<=datetime.now(start.tzinfo):continue
                rr=copy.deepcopy(r)
                if r.get("adaptive_weights"):rr["_adaptive_weights"]=r["adaptive_weights"]
                seed=int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],"big")
                a=simulate(rr,f.get("scale",1),n=100000,seed=seed)
                rr["_raceflow_old"]=True;b=simulate(rr,f.get("scale",1),n=100000,seed=seed)
                if a and b and datetime.now(start.tzinfo)<start:
                    records[k]={"at":f["at"],"old":compact(b),"new":compact(a)}
            # Rolling record window, never use a forecast after the start.
            records=dict(sorted(records.items(),key=lambda x:x[1]["at"])[-1200:])
            write(cp,records)
            result["raceflow_comparison"]=summary(records,ledger)
            print("RACEFLOW V2 COMPARISON",json.dumps(result["raceflow_comparison"],ensure_ascii=False),flush=True)
        except Exception as e:
            print("RACEFLOW V2 COMPARISON WARNING",type(e).__name__,flush=True)
        return result
    return process
