"""Prospective, frozen challenger evaluation for the existing KeibaAI simulator."""
import copy, hashlib, json, math, re
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np

PRIOR=dict(recent=20,sp=15,klass=15,time=10,distance=10,jockey=5,pace=10,going=8,bias=4,gate=2,weight=1)
KEYS=list(PRIOR)
LIMITS={"all":(180,5),"venue":(120,5),"distance":(100,5)}
N=100000

def read(path,default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else copy.deepcopy(default)

def save(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def ts(s):return datetime.fromisoformat(s)
def key(r):return f"{r['date']}|{r['venue']}|{r['race']}"
def scopes(r):
    a=["all","venue:"+r["venue"]]
    d=str(r.get("distance","")).strip().removesuffix("m")
    if re.fullmatch(r"[0-9]{3,4}",d):a.append("distance:"+r["venue"]+":"+d)
    return a
def kind(s):return s.split(":",1)[0]

def fit(rows):
    """Historical winner labels only, no prices; prior-centered bounded regularization."""
    if not rows:return dict(PRIOR)
    p=np.array([PRIOR[k] for k in KEYS],float); w=p.copy(); lo=.65*p; hi=1.35*p
    data=[]
    for s in rows[-600:]:
        hs=s["race"]["horses"]
        y=next((i for i,h in enumerate(hs) if str(h["no"])==str(s["winner"])),None)
        if y is None:continue
        x=np.array([[h["ratings"].get(k,50) for k in KEYS] for h in hs],float)/100
        if not np.isfinite(x).all():continue
        data.append((x,y))
    if not data:return dict(PRIOR)
    for _ in range(75):
        grad=np.zeros(len(w))
        for x,y in data:
            z=x@w/12; z-=z.max(); q=np.exp(z); q/=q.sum()
            grad+=(q@x-x[y])/12
        w=np.clip(w-80*(grad/len(data)+.0009*(w-p)),lo,hi)
        delta=100-w.sum()
        if abs(delta)>1e-9:
            room=hi-w if delta>0 else w-lo
            w+=delta*room/room.sum()
    return dict(zip(KEYS,map(float,w)))

def pred(simulate,r,w,scale,seed):
    a=copy.deepcopy(r)
    if w is None:a.pop("_adaptive_weights",None)
    else:a["_adaptive_weights"]=w
    f=simulate(a,scale,n=N,seed=seed)
    if not f:return None
    out={"win":f["win"]}
    for t in ("pair","wide","trio"):
        rows=f.get(t,[]) if t!="trio" else f.get("visual_extra",{}).get("trio",[])
        if rows:out[t]=max(rows,key=lambda v:v["p"])["pair"]
    return out

def settle(rec,f,o):
    if f.get("at")!=rec["at"] or not ts(rec["at"])<ts(rec["start"]):return None
    active={str(x) for x in f.get("final_active",[])}
    if not active or active!=set(rec["base"]["win"]):return None
    wins=[k[4:] for k,v in o.items() if k.startswith("win:") and v>0]
    pairs=[k[5:] for k,v in o.items() if k.startswith("pair:") and v>0]
    wides=[k[5:] for k,v in o.items() if k.startswith("wide:") and v>0]
    if len(wins)!=1 or len(pairs)!=1 or len(wides)!=3:return None
    trio=set(n for x in wides for n in x.split("-"))
    if len(trio)!=3 or not trio<=active or not set(pairs[0].split("-"))<=trio or wins[0] not in pairs[0].split("-"):return None
    from itertools import combinations
    if set(wides)!={"-".join(sorted(x,key=int)) for x in combinations(trio,2)}:return None
    y=wins[0]; t="-".join(sorted(trio,key=int))
    def score(p):
        if set(p["win"])!=active or not all(k in p for k in ("pair","wide","trio")):return None
        w=p["win"]
        return {"loss":-math.log(max(.5/N,w[y])),"brier":sum((v-(k==y))**2 for k,v in w.items()),
                "win":int(max(w,key=w.get)==y),"pair":int(p["pair"]==pairs[0]),"wide":int(p["wide"] in wides),"trio":int(p["trio"]==t)}
    b=score(rec["base"]);c=score(rec["candidate"])
    return {"base":b,"candidate":c} if b is not None and c is not None else None

def summarize(rows):
    fields=("loss","brier","win","pair","wide","trio")
    if not rows:return {"n":0,"days":0}
    return {"n":len(rows),"days":len({r["date"] for r in rows}),**{m:{k:sum(r["score"][m][k] for r in rows)/len(rows) for k in fields} for m in ("base","candidate")}}

def passes(s,scope):
    n,days=LIMITS[kind(scope)]
    if s["n"]<n or s["days"]<days:return False
    b,c=s["base"],s["candidate"]
    return c["loss"]<b["loss"]-.005 and c["brier"]<=b["brier"] and all(c[k]>=b[k] for k in ("win","pair","wide","trio"))

class Review:
    def __init__(self,path,adaptive,today):
        self.path=path;self.today=today
        self.state=read(path,{"version":1,"models":{},"forecasts":{}})
        if self.state["version"]!=1:raise ValueError("review version")
        self.models=self.state["models"];self.records=self.state["forecasts"]
        self.training=defaultdict(list)
        for s in adaptive["snapshots"].values():
            if s.get("winner") and s["race"]["date"]<today and ts(s["at"])<ts(s["start"]):
                for a in scopes(s["race"]):self.training[a].append(s)
        for a in self.training:self.training[a].sort(key=lambda v:v["start"])

    def reconcile(self,ledger):
        fs=ledger.get("forecasts",{});os=ledger.get("outcomes",{})
        for race,recs in self.records.items():
            for a,rec in recs.items():
                # Recheck if official outcome is available, including corrections.
                if race in fs and race in os:
                    x=settle(rec,fs[race],os[race])
                    if x:rec["score"]=x
                    else:rec.pop("score",None)

    def activate(self,races):
        for r in races:
            for a in scopes(r):
                if a in self.models:continue
                rows=self.training[a]
                if a!="all" and (len(rows)<LIMITS[kind(a)][0] or len({s["race"]["date"] for s in rows})<5):continue
                # First challenger begins with exactly the approved global prior.
                weights=dict(PRIOR) if a=="all" else fit(rows)
                self.models[a]={"weights":weights,"generation":1,"since":self.today,"status":"WAIT","train":0 if a=="all" else len(rows)}
        # Evaluate only completely elapsed dates; freeze decisions for the full day.
        for a,m in self.models.items():
            if m.get("checked")==self.today:continue
            rows=[recs[a] for recs in self.records.values() if a in recs and recs[a]["generation"]==m["generation"] and recs[a].get("score") and recs[a]["date"]<self.today]
            rows.sort(key=lambda r:r["start"])
            summary=summarize(rows[-300:])
            m["summary"]=summary;m["checked"]=self.today
            n,days=LIMITS[kind(a)]
            if summary["n"]>=n and summary["days"]>=days:
                if passes(summary,a):m["status"]="ADOPT"
                else:
                    m["status"]="WAIT"
                    # Rejected candidate is retired; fit new frozen version on past snapshots.
                    m["previous"]={"generation":m["generation"],"summary":summary,"status":"REJECT"}
                    m["generation"]+=1;m["weights"]=fit(self.training[a]);m["since"]=self.today
                    m["train"]=len(self.training[a]);m["summary"]={"n":0,"days":0}
            # Existing ADOPT remains until enough data can be evaluated again.

    def choose(self,r,fallback):
        for a in reversed(scopes(r)):
            m=self.models.get(a)
            if m and m["status"]=="ADOPT":return m["weights"]
        return fallback

    def capture(self,r,f,baseline,simulate):
        if r.get("completed") or ts(f["at"])>=ts(f["start"]) or datetime.now(ts(f["start"]).tzinfo)>=ts(f["start"]):return
        # Compare all contenders using equal trial count, same seed, same inputs.
        seed=int.from_bytes(hashlib.sha256(key(r).encode()).digest()[:4],"big")
        scale=float(f.get("scale",r.get("noise_scale",1)))
        b=pred(simulate,r,baseline,scale,seed)
        if not b or "trio" not in b:return
        recs={}
        for a in scopes(r):
            m=self.models.get(a)
            if not m:continue
            c=pred(simulate,r,m["weights"],scale,seed)
            if not c or "trio" not in c or set(c["win"])!=set(b["win"]):continue
            recs[a]={"date":r["date"],"at":f["at"],"start":f["start"],"generation":m["generation"],"base":b,"candidate":c}
        if datetime.now(ts(f["start"]).tzinfo)<ts(f["start"]) and recs:self.records[key(r)]=recs

    def finish(self,ledger):
        self.reconcile(ledger)
        # Keep a rolling 1200 races per scope, rather than unbounded state.
        for a in self.models:
            ks=sorted((k for k,v in self.records.items() if a in v),key=lambda k:self.records[k][a]["start"])
            for k in ks[:-1200]:self.records[k].pop(a,None)
        self.records={k:v for k,v in self.records.items() if v};self.state["forecasts"]=self.records
        save(self.path,self.state)
        result={}
        for a,m in self.models.items():
            rows=[v[a] for v in self.records.values() if a in v and v[a]["generation"]==m["generation"] and v[a].get("score")]
            rows.sort(key=lambda r:r["start"])
            result[a]={"status":m["status"],"generation":m["generation"],"train":m["train"],"weights":m["weights"],"stats":summarize(rows[-300:]),"saved":sum(a in v and v[a]["generation"]==m["generation"] for v in self.records.values())}
        print("ABILITY REVIEW",json.dumps({"all":result.get("all"),"venue_models":sum(k.startswith("venue:") for k in result),"distance_models":sum(k.startswith("distance:") for k in result)},ensure_ascii=False),flush=True)
        return result
