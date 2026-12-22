"""Leakage-controlled nightly/next-day training for KeibaAI Phase 6."""
import copy, hashlib, json, math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np

BASE = dict(recent=25,sp=10,klass=10,time=8,distance=10,jockey=8,pace=8,going=9,bias=5,gate=4,weight=3)
KEYS=list(BASE)
LABELS=dict(recent="近5走",sp="SP",klass="クラス",time="持ち時計",distance="距離",jockey="騎手",pace="脚質・展開",going="馬場",bias="当日バイアス",gate="枠",weight="馬体重")
VERSION=1

def read_json(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else copy.deepcopy(default)

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def valid(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and 0<=x<=100

def ts(s):
    a=datetime.fromisoformat(s)
    if a.tzinfo is None: raise ValueError("timezone missing")
    return a

def snapshot(r,f):
    horses=[]
    for h in r["horses"]:
        if h.get("cancelled"): continue
        horses.append({"no":int(h["no"]),"ratings":{k:float(v) for k,v in h.get("ratings",{}).items() if k in BASE and valid(v)},
            "condition":{k:float(v) for k,v in h.get("condition",{}).items() if valid(v)},"style":h.get("style"),"raceflow_profile":h.get("raceflow_profile",{})})
    if set(str(h["no"]) for h in horses)!=set(f["win"]): raise ValueError("snapshot starters differ")
    return {"at":f["at"],"start":f["start"],"scale":float(f.get("scale",r.get("noise_scale",1.0))),
            "race":{"date":r["date"],"venue":r["venue"],"race":r["race"],"distance":str(r.get("distance","")),
                    "coverage":float(r.get("coverage",0)),"horses":horses},
            "win":{k:float(v) for k,v in f["win"].items()},
            "weights":r.get("_adaptive_weights")}

def reconcile(state,ledger):
    for key,s in state["snapshots"].items():
        f=ledger.get("forecasts",{}).get(key,{}); o=ledger.get("outcomes",{}).get(key,{})
        if f.get("at")!=s["at"] or not ts(s["at"])<ts(s["start"]): continue
        # Entire field must match, exclude late scratches, ambiguous/tied/unfinished results.
        if not f.get("final_active"): continue
        active={str(x) for x in f["final_active"]}
        if active!=set(s["win"]): continue
        winners=[k.split(":",1)[1] for k,v in o.items() if k.startswith("win:") and isinstance(v,int) and v>0]
        if len(winners)==1 and winners[0] in active:
            s["winner"]=winners[0]

def eligible(state,today):
    return sorted([s for s in state["snapshots"].values() if s.get("winner") and s["race"]["date"]<today],
                  key=lambda s:(s["start"],s["race"]["venue"],int(s["race"]["race"])))

def split(rows,min_train,min_test,cut=None):
    days=sorted({s["race"]["date"] for s in rows})
    if len(days)<5: return None
    # Entire dates held out; last 25% of dates, at least two.
    cut=cut or days[-max(2,math.ceil(len(days)*.25))]
    train=[s for s in rows if s["race"]["date"]<cut][-600:]
    test=[s for s in rows if s["race"]["date"]>=cut][-240:]
    return (train,test) if len(train)>=min_train and len(test)>=min_test else None

def fit(rows,prior):
    """Regularized conditional softmax surrogate; learn on training dates only."""
    b=np.array([BASE[k] for k in KEYS],dtype=float)
    p=np.array([prior[k] for k in KEYS],dtype=float)
    data=[]
    for s in rows:
        h=s["race"]["horses"]
        x=np.array([[ho["ratings"].get(k,50.) for k in KEYS] for ho in h],dtype=float)/100
        ix=next(i for i,ho in enumerate(h) if str(ho["no"])==s["winner"])
        data.append((x,ix))
    w=p.copy()
    for _ in range(100):
        grad=np.zeros(len(w))
        for x,y in data:
            z=x@w/12.; z-=max(z); q=np.exp(z); q/=q.sum()
            grad+=(q@x-x[y])/12
        grad=grad/len(data)+.0008*(w-p)
        w-=90*grad
        w=np.clip(w,.65*b,1.35*b)
        # project to 100 points within bounds
        for j in range(10):
            delta=100-w.sum()
            if abs(delta)<1e-9: break
            room=(1.35*b-w) if delta>0 else (w-.65*b)
            w+=delta*room/room.sum()
    out={k:float(v) for k,v in zip(KEYS,w)}
    return out

def evaluate(rows,weights,simulate):
    losses=[]; briers=[]; hits=[]
    for s in rows:
        r=copy.deepcopy(s["race"])
        if weights is not None: r["_adaptive_weights"]=weights
        seed=int.from_bytes(hashlib.sha256((s["start"]+r["venue"]+str(r["race"])).encode()).digest()[:4],"big")
        f=simulate(r,s["scale"],n=10000,seed=seed)
        if not f or s["winner"] not in f["win"]: raise ValueError("validation prediction missing")
        q=f["win"]; y=s["winner"]
        # Finite MC floor only for log loss.
        losses.append(-math.log(max(.5/10000,float(q[y]))))
        briers.append(sum((float(p)-(k==y))**2 for k,p in q.items()))
        hits.append(max(q,key=q.get)==y)
    return {"n":len(rows),"logloss":float(np.mean(losses)),"brier":float(np.mean(briers)),"top1":float(np.mean(hits))}

def better(c,b):
    # Avoid deploying trivial improvements or an accuracy decline.
    return c["logloss"] < b["logloss"]-.005 and c["brier"]<=b["brier"] and c["top1"]>=b["top1"]

def select(rows,prior,old,fallback,simulate,min_train,min_test,cut=None):
    parts=split(rows,min_train,min_test,cut)
    if not parts:
        return None,{"status":"WAIT","n":len(rows),"reason":"時系列検証用のサンプル不足"}
    train,test=parts
    candidate=fit(train,prior)
    base=evaluate(test,fallback,simulate)
    cand=evaluate(test,candidate,simulate)
    old_score=evaluate(test,old,simulate) if old is not None else base
    # A failing incumbent rolls back; an improved incumbent remains if challenger fails.
    incumbent=old if old is not None and better(old_score,base) else fallback
    incumbent_score=old_score if incumbent is old and old is not None else base
    chosen=candidate if better(cand,incumbent_score) and better(cand,base) else incumbent
    status="ADOPT" if chosen is candidate else ("KEEP" if chosen is old and old is not None else "BASELINE")
    return chosen,{"status":status,"train":len(train),"test":len(test),"holdout_from":test[0]["race"]["date"],
                   "baseline":base,"candidate":cand,"incumbent":old_score,"weights":chosen}

def diagnose(rows):
    groups=defaultdict(list)
    for s in rows: groups[s["race"]["venue"]].append(s)
    out={}
    for v,rs in groups.items():
        diffs=defaultdict(list); missing=defaultdict(int); misses=0
        for s in rs:
            hs={str(h["no"]):h["ratings"] for h in s["race"]["horses"]}
            top=max(s["win"],key=s["win"].get); y=s["winner"]
            if top==y: continue
            misses+=1
            for k in KEYS:
                if k in hs[y] and k in hs[top]:
                    diffs[k].append(hs[y][k]-hs[top][k])
                else: missing[k]+=1
        out[v]={"races":len(rs),"misses":misses,"top1":(len(rs)-misses)/len(rs),
                "winner_minus_pick":[{"feature":LABELS[k],"n":len(diffs[k]),"mean_gap":round(float(np.mean(diffs[k])),2)}
                    for k in sorted(diffs,key=lambda k:np.mean(diffs[k]),reverse=True) if len(diffs[k])>=5],
                "missing_on_misses":{LABELS[k]:missing[k] for k in KEYS}}
    return out

def train(state,today,simulate):
    rows=eligible(state,today)
    prev=state.get("model",{})
    # Refit at most once per JST date, including days with insufficient samples.
    if prev.get("trained_date")==today: return prev
    days=sorted({s["race"]["date"] for s in rows})
    cut=days[-max(2,math.ceil(len(days)*.25))] if len(days)>=5 else None
    global_w,g=select(rows,BASE,prev.get("global"),None,simulate,120,60,cut)
    grouped=defaultdict(list)
    for s in rows: grouped[s["race"]["venue"]].append(s)
    venues={}; detail={}
    for v,rs in sorted(grouped.items()):
        w,info=select(rs,BASE,prev.get("venues",{}).get(v),global_w,simulate,100,40,cut)
        # WAIT always uses global fallback. No stale track model without validation.
        if w is not None and w!=global_w: venues[v]=w
        detail[v]=info
    model={"trained_date":today,"samples":len(rows),"global":global_w,"venues":venues,
           "global_validation":g,"venue_validation":detail,"miss_diagnostics":diagnose(rows[-600:]),
           "note":"差分は相関的な診断で、外れの真の原因を証明するものではない。時系列検証区間は日々重複し得るため、独立した将来成績も別途確認する。"}
    state["model"]=model
    return model

def wrap_process(original,simulate):
    def process(races,current,history,now,raw,history_dir,state_path):
        ledger_path=Path(state_path)
        path=ledger_path.parent/"adaptive-learning-v1.json"
        today=now.date().isoformat()
        state=None; model={}; review=None; baseline_by_race={}
        try:
            state=read_json(path,{"version":VERSION,"snapshots":{},"model":{}})
            if state["version"]!=VERSION: raise ValueError("unsupported state version")
            reconcile(state,read_json(ledger_path,{}))
            model=train(state,today,simulate)
            # KeibaAI prospective ability review v1
            try:
                from ability_review import Review, key as review_key
                review=Review(ledger_path.parent/"ability-review-raceflow-v2.json",state,today)
                review.reconcile(read_json(ledger_path,{}))
                review.activate([r for r in races if not r.get("completed")])
            except Exception as e:
                review=None
                print("ABILITY REVIEW WARNING: preparation",type(e).__name__,flush=True)
            for r in races:
                weights=model.get("venues",{}).get(r["venue"],model.get("global"))
                if review is not None:
                    baseline_by_race[review_key(r)]=weights
                    weights=review.choose(r,weights)
                if weights is not None:
                    r["_adaptive_weights"]=weights
                else:
                    r.pop("_adaptive_weights",None)
        except Exception as e:
            print("ADAPTIVE WARNING: training failed, original predictor kept:",type(e).__name__,flush=True)
            for r in races: r.pop("_adaptive_weights",None)
            state=None
        result=original(races,current,history,now,raw,history_dir,state_path)
        if state is None:
            result["adaptive_learning"]={"status":"ERROR","note":"既存予測にフォールバック"}
            return result
        try:
            ledger=read_json(ledger_path,{})
            for r in races:
                key=f"{r['date']}|{r['venue']}|{r['race']}"
                f=ledger.get("forecasts",{}).get(key,{})
                # Only snapshot the actual forecast just written by this run, strictly pre-start.
                if not r.get("completed") and f.get("at")==now.isoformat() and ts(f["at"])<ts(f["start"]):
                    state["snapshots"][key]=snapshot(r,f)
                    if review is not None:
                        try:
                            review.capture(r,f,baseline_by_race.get(key),simulate)
                        except Exception as e:
                            print("ABILITY REVIEW WARNING: capture",type(e).__name__,flush=True)
                r.pop("_adaptive_weights",None)
                # Metadata represents the actual stored forecast, not today's model for historical rows.
                s=state["snapshots"].get(key,{})
                if s.get("at")==f.get("at") and s.get("weights") is not None:
                    r["adaptive_weights"]=s["weights"]
            reconcile(state,ledger)
            write_json(path,state)
            if review is not None:
                try:
                    result["ability_review"]=review.finish(ledger)
                except Exception as e:
                    print("ABILITY REVIEW WARNING: save",type(e).__name__,flush=True)
            result["adaptive_learning"]={**model,"saved_snapshots":len(state["snapshots"]),
                                         "settled_snapshots":sum("winner" in s for s in state["snapshots"].values())}
            print("ADAPTIVE",json.dumps({"saved":len(state["snapshots"]),"settled":result["adaptive_learning"]["settled_snapshots"],
                   "global":model.get("global_validation",{}).get("status"),"venue_models":list(model.get("venues",{}))},ensure_ascii=False),flush=True)
        except Exception as e:
            print("ADAPTIVE WARNING: save failed:",type(e).__name__,flush=True)
            result["adaptive_learning"]={"status":"ERROR","note":"学習データ保存失敗"}
        finally:
            for r in races:r.pop("_adaptive_weights",None)
        return result
    return process
