"""Evidence grade for one maximum-probability forecast per race and bet category.
No retrospective predictions, no bets placed, no probability modification.
"""
import json, math
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

VERSION="verified-grade-v1"
ENGINE="raceflow-v2"
JST=ZoneInfo("Asia/Tokyo")
KINDS=("win","pair","wide")
COVERAGE=.9

def prob(p):
    return type(p) in (int,float) and math.isfinite(p) and 0<=p<=1

def stamp(x):
    d=datetime.fromisoformat(x)
    if d.tzinfo is None:raise ValueError("timezone")
    return d

def horse(x):
    if not str(x).isdigit() or int(x)<=0:raise ValueError("horse")
    return str(int(x))

def pair(x):
    ns=[horse(n) for n in str(x).split("-")]
    if len(ns)!=2 or len(set(ns))!=2:raise ValueError("pair")
    return "-".join(sorted(ns,key=int))

def top(f):
    w=f["win"]
    if len(w)<3 or not all(horse(k)==k and prob(v) for k,v in w.items()) or abs(sum(w.values())-1)>.005:raise ValueError("win")
    # Match the existing preview's stable ranking: probability, horse number.
    win=sorted(w.items(),key=lambda e:(-e[1],int(e[0])))[0]
    out={"win":win}
    for kind,total in (("pair",1),("wide",3)):
        rows=f[kind]; seen={}
        for row in rows:
            k=pair(row["pair"]); p=row["p"]
            if k in seen or not set(k.split("-"))<=set(w) or not prob(p):raise ValueError(kind)
            seen[k]=p
        if len(seen)!=len(w)*(len(w)-1)//2 or abs(sum(seen.values())-total)>.01:raise ValueError(kind)
        # Python max retains stable ledger order on ties, like auto_preview.
        out[kind]=max(seen.items(),key=lambda e:e[1])
    return out

def settled(o,active):
    cats={k:set() for k in KINDS}
    for k,v in o.items():
        kind,_,key=k.partition(":")
        if kind in cats and type(v) is int and v>0:
            cats[kind].add(horse(key) if kind=="win" else pair(key))
    if [len(cats[k]) for k in KINDS]!=[1,1,3]:raise ValueError("missing or tied")
    winner=next(iter(cats["win"])); p=next(iter(cats["pair"])); trio={h for x in cats["wide"] for h in x.split("-")}
    if len(trio)!=3 or not trio<=active or winner not in p.split("-") or not set(p.split("-"))<=trio:raise ValueError("outcome")
    if cats["wide"]!={pair("-".join(x)) for x in combinations(trio,2)}:raise ValueError("wide")
    return cats

def band(p):
    return min(9,int(p*10))

def wilson(h,n):
    if not n:return 0.
    z=1.959963984540054; ph=h/n; den=1+z*z/n
    return max(0.,(ph+z*z/(2*n)-z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n)))/den)

def eligible(state,today):
    groups=defaultdict(list); reference=verified=0
    earliest=(datetime.fromisoformat(today).date()-timedelta(days=365)).isoformat()
    for k,f in state.get("forecasts",{}).items():
        try:
            day,venue,_=k.split("|")
            if not earliest<=day<today or f.get("engine_version")!=ENGINE or not prob(f.get("coverage")) or f["coverage"]<COVERAGE:continue
            at,start=stamp(f["at"]),stamp(f["start"])
            if not at<start or start.astimezone(JST).date().isoformat()!=day:continue
            picks=top(f)
            active={horse(x) for x in f.get("final_active",[])}
            if active!=set(f["win"]):continue
            actual=settled(state.get("outcomes",{}).get(k,{}),active)
            reference+=1
            # Older logs do not have independently recorded post-computation time.
            # Keep them available as reference counts only, not evidence for S/A.
            saved=f.get("reliability_saved_at")
            if not saved or not at<=stamp(saved)<start:continue
            verified+=1
            for kind,(choice,p) in picks.items():
                groups[(venue,kind,band(p))].append((day,start,k,int(choice in actual[kind])))
        except (KeyError,TypeError,ValueError,AttributeError,OverflowError):continue
    for rows in groups.values():rows.sort(key=lambda x:(x[0],x[1],x[2]))
    return groups,reference,verified

def assess(rows,p,venue,kind):
    # Fixed, predeclared gates. No threshold search or same-day result use.
    rows=rows[-300:]; n=len(rows); h=sum(x[3] for x in rows); days=len({x[0] for x in rows})
    recent=rows[-30:]; rn=len(recent); rh=sum(x[3] for x in recent)
    lower=wilson(h,n); rate=h/n if n else None
    grade="WAIT"
    if p>=.8 and n>=100 and days>=10 and lower>=.8 and rn==30 and rh/rn>=.8:
        grade="S"
    elif p>=.7 and n>=50 and days>=5 and lower>=.65 and rn>=25 and rh/rn>=.65:
        grade="A"
    elif n>=30 and days>=5:
        grade="B" if lower>=.5 else "C"
    evidence={"version":VERSION,"venue":venue,"kind":kind,"band_low":band(p)/10,"band_high":(band(p)+1)/10,
              "n":n,"hits":h,"days":days,"rate":rate,"lower95":lower,"recent_n":rn,"recent_hits":rh,
              "method":"同場・同券種・同確率帯・最多確率1点／レース、当日除外"}
    return grade,evidence

def annotate(r,f,groups,now):
    a=r.get("analysis")
    if isinstance(a,dict):a.update(grade="WAIT",reliability_version=VERSION)
    p=r.get("auto_preview")
    if not isinstance(p,dict):return 0
    p["reliability_version"]=VERSION
    for name in ("horses","bets","outsiders"):
        for x in p.get(name,[]):
            x["grade"]="WAIT";x.pop("evidence",None)
    if r.get("completed") or f.get("engine_version")!=ENGINE or not prob(f.get("coverage")) or f["coverage"]<COVERAGE:return 0
    try:
        if p.get("at")!=f["at"] or f["at"]!=now.isoformat() or stamp(f["reliability_saved_at"])>=stamp(f["start"]):return 0
        if datetime.now(JST)>=stamp(f["start"]):return 0
        active={horse(h["no"]) for h in r["horses"] if not h.get("cancelled")}
        if active!=set(f["win"]):return 0
        picks=top(f); venue=r["venue"]; grades={}
        for kind,(key,pp) in picks.items():
            grades[kind]=(key,pp,*assess(groups.get((venue,kind,band(pp)),[]),pp,venue,kind))
        count=0
        for name in ("horses","bets"):
            for x in p.get(name,[]):
                kind=x.get("kind")
                if kind not in grades:continue
                key,pp,g,e=grades[kind]; k=horse(x["key"]) if kind=="win" else pair(x["key"])
                if k==key and prob(x.get("p")) and abs(pp-x["p"])<1e-9:
                    x.update(grade=g,evidence=e)
                    if name=="bets" and g in ("A","S"):count+=1
        if isinstance(a,dict):
            a["grade"]=grades["win"][2];a["reliability_evidence"]=grades["win"][3]
        return count
    except (KeyError,ValueError,TypeError,AttributeError):return 0

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        # Fail closed for old or invalid grades even if ledger access fails.
        for r in races:
            if isinstance(r.get("analysis"),dict):r["analysis"].update(grade="WAIT",reliability_version=VERSION)
            if isinstance(r.get("auto_preview"),dict):
                r["auto_preview"]["reliability_version"]=VERSION
                for name in ("horses","bets","outsiders"):
                    for x in r["auto_preview"].get(name,[]):x["grade"]="WAIT";x.pop("evidence",None)
        try:
            path=Path(state_path); state=json.loads(path.read_text(encoding="utf-8"));saves=0
            for r in races:
                k=f"{r['date']}|{r['venue']}|{r['race']}";f=state.get("forecasts",{}).get(k,{})
                if r.get("completed") or f.get("at")!=now.isoformat() or f.get("engine_version")!=ENGINE:continue
                saved=datetime.now(JST)
                if stamp(f["at"])<=saved<stamp(f["start"]):
                    f["reliability_saved_at"]=saved.isoformat();saves+=1
            if saves:
                tmp=path.with_name(path.name+".grade.tmp")
                tmp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False),encoding="utf-8");tmp.replace(path)
            groups,ref,n=eligible(state,now.astimezone(JST).date().isoformat())
            picks=sum(annotate(r,state.get("forecasts",{}).get(f"{r['date']}|{r['venue']}|{r['race']}",{}),groups,now) for r in races)
            result["reliability"]={"version":VERSION,"reference_races":ref,"verified_races":n,"saved_this_run":saves,"as_candidates":picks}
            print("VERIFIED GRADE:",json.dumps(result["reliability"],ensure_ascii=False),flush=True)
        except Exception as e:
            result["reliability"]={"status":"WAIT","error":type(e).__name__}
            print("VERIFIED GRADE WAIT",type(e).__name__,flush=True)
        return result
    return process
