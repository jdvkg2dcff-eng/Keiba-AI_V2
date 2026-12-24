"""Venue-specific race group residuals; chronological validation, conservative fallback."""
import math
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from statistics import mean

MIN_TRANSITIONS=20
MIN_TEST_RACES=60
HOLDOUT_DAYS=14
KANJI=dict(zip("一二三四五六七八九十", range(1,11)))

def norm(s):
    return unicodedata.normalize("NFKC",str(s or "")).upper().strip()

def group(venue, name):
    """Return explicit class/group only; never order different tracks by label."""
    s=norm(name)
    # Mixed-class strings including adjacent labels are not a single group.
    tokens=re.findall(r"[ABCＳS]\s*\d{1,2}",s)
    tokens={x.replace(" ","") for x in tokens}
    if len(tokens)!=1: return None
    token=next(iter(tokens))
    if venue in ("名古屋","笠松","高知","佐賀","金沢","門別","盛岡","水沢","大井","川崎","船橋","浦和","園田","姫路"):
        # Explicit parenthesized or suffixed subdivisions, e.g. C2一組, C2(3).
        matches=list(re.finditer(r"(?<![A-Z0-9])"+token+r"(?!\d)\s*(?:[(（]\s*([0-9]{1,2}|[一二三四五六七八九十])\s*[)）]|([一二三四五六七八九十])(?:組)?|\s+([0-9]{1,2})組)", s))
        if len({next(x for x in m.groups() if x is not None) for m in matches})>1:return None
        m=matches[0] if matches else None
        if m:
            v=next(x for x in m.groups() if x is not None)
            return token+":"+str(KANJI.get(v,v))
        # Single-number class labels are separate categories, not universal grades.
        if venue in ("名古屋","笠松") and re.search(r"(?<![A-Z0-9])"+token+r"(?!\d)(?:組|\s*$)",s):
            return token
        if re.search(r"(?<![A-Z0-9])"+token+r"(?!\d)",s):
            return token
    return None

def label(venue,m):
    for k in ("レース名","競走名","競走条件","クラス"):
        g=group(venue,m.get(k))
        if g: return g
    return None

def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError): return None

def key(x):
    d=str(x["競走年月日"]).replace("-","")
    datetime.strptime(d,"%Y%m%d")
    return (d,str(x["競馬場"]),int(x["レース番号"]))

def ident(h):
    vals=tuple(str(h.get(k) or "").strip() for k in ("馬名","生年月日","父馬名","母馬名"))
    return vals if all(vals[:2]) else None

def prize(m):
    p=number(m.get("1着賞金(円)"))
    return p if p and p>0 else None

def clip(x): return min(100,max(0,x))

def baseline(p, target):
    if p["prize"] and target["prize"]:
        return clip(p["y"]+10*math.log(p["prize"]/target["prize"]))
    return None

def records(history):
    races={}; horses={}
    for hh,rr in history:
        for m in rr:
            try: races[key(m)]=m
            except (KeyError,ValueError,TypeError): continue
        for h in hh:
            try: horses[key(h),int(h["馬番"])]=h
            except (KeyError,ValueError,TypeError): continue
    grouped=defaultdict(list)
    for (k,no),h in horses.items():
        if k in races:
            grouped[k].append((no,h))
    days=defaultdict(list)
    for k, rows in grouped.items():
        m=races[k]; g=label(k[1],m)
        if not g: continue
        valid=[]
        for no,h in rows:
            rank=number(h.get("着順"))
            if rank and rank.is_integer() and rank>0:
                valid.append((no,h,int(rank)))
        n=len(valid)
        if n<3 or set(x[2] for x in valid)!=set(range(1,n+1)): continue
        declared=number(m.get("頭数"))
        if declared is None or int(declared)!=len(rows): continue
        if any(not (number(h.get("着順")) or re.search("取消|除外",str(h.get("着順","")))) for _,h in rows):continue
        if any(number(h.get("着順")) is not None and (number(h.get("着順"))<=0 or not number(h.get("着順")).is_integer()) for _,h in rows):continue
        observations=[]
        for no,h,r in sorted(valid):
            observations.append(dict(ident=ident(h),day=k[0],venue=k[1],group=g,prize=prize(m),
                                     y=100*(n-r)/(n-1),rank=r,no=no))
        days[k[0]].append(observations)
    return days

def transition(p,t):
    if p["venue"]!=t["venue"] or not p["group"] or not t["group"]: return None
    if p["group"]==t["group"]: return None
    return (t["venue"],p["group"],t["group"])

def pool_key(k):
    v,a,b=k
    if v not in ("名古屋","笠松"):return None
    x=re.fullmatch(r"([ABC])(\d+)",a)
    y=re.fullmatch(r"([ABC])(\d+)",b)
    if not x or not y or x[1]!=y[1]:return None
    d=int(y[2])-int(x[2])
    if not d:return None
    return (v,"POOL:"+x[1],str((1 if d>0 else -1)*min(abs(d),5)))

def learn_pair(p,t,stats):
    k=transition(p,t); b=baseline(p,t)
    if k is None or b is None:return
    for a in (k,pool_key(k)):
        if a is None:continue
        n,s=stats.get(a,(0,0.))
        stats[a]=(n+1,s+max(-35,min(35,t["y"]-b)))

def delta(p,t,stats):
    k=transition(p,t)
    if k is None:return None
    n,s=stats.get(k,(0,0.))
    if n>=MIN_TRANSITIONS:return max(-20,min(20,s/(n+30)))
    n,s=stats.get(pool_key(k),(0,0.))
    return max(-20,min(20,s/(n+50))) if n>=40 else None

def compare(past,t,stats):
    base=[]; modified=[]; count=0
    for p in past[-5:]:
        b=baseline(p,t)
        if b is None: continue
        d=delta(p,t,stats)
        base.append(b); modified.append(clip(b+(d or 0.)))
        count+=d is not None
    if not base or not count:return None
    return mean(base),mean(modified),count

def metrics(scores,winner):
    z=[x/20 for x in scores]
    v=[math.exp(x-max(z)) for x in z]; q=[x/sum(v) for x in v]
    return int(max(range(len(q)),key=q.__getitem__)==winner),-math.log(q[winner]),sum((x-int(i==winner))**2 for i,x in enumerate(q))

def fit(history, cutoff):
    days=records(history)
    dates=[d for d in sorted(days) if d<cutoff]
    validation=set(dates[-HOLDOUT_DAYS:])
    past=defaultdict(list); stats={}; results=defaultdict(list)
    for day in dates:
        stage=[]
        for race in days[day]:
            base=[]; cand=[]; changed=0
            for t in race:
                ps=past.get(t["ident"],[]) if t["ident"] else []
                b=[x for p in ps[-5:] if (x:=baseline(p,t)) is not None]
                # Match class component, with a simple shared recent form term.
                old=mean(b) if b else 50
                recent=mean([p["y"] for p in ps[-5:]]) if ps else 50
                c=compare(ps,t,stats)
                new=c[1] if c else old
                base.append(.35*old+.65*recent)
                cand.append(.35*new+.65*recent)
                changed+=int(c is not None and abs(new-old)>1e-9)
                if t["ident"]:stage.append((t,ps[-1] if ps else None))
            if day in validation and changed:
                win=next(i for i,t in enumerate(race) if t["rank"]==1)
                results[race[0]["venue"]].append((metrics(base,win),metrics(cand,win)))
        # Never learn from outcomes on the same date as predictions.
        for t,p in stage:
            if p:learn_pair(p,t,stats)
            past[t["ident"]].append(t)
    report={}
    venues={k[0] for k in stats}|set(results)
    for venue in sorted(venues):
        rows=results[venue]
        def summary(i):
            return dict(zip(("top1","logloss","brier"),(round(mean(x[i][j] for x in rows),6) for j in range(3)))) if rows else None
        b,c=summary(0),summary(1)
        passed=len(dates)>HOLDOUT_DAYS and len(rows)>=MIN_TEST_RACES and c["logloss"]<b["logloss"]-.005 and c["brier"]<=b["brier"] and c["top1"]>=b["top1"]
        report[venue]=dict(status="ADOPT" if passed else "WAIT" if len(rows)<MIN_TEST_RACES else "BASELINE",
                           races=len(rows),baseline=b,candidate=c,learned_pairs=sum(k[0]==venue and v[0]>=MIN_TRANSITIONS for k,v in stats.items()))
    return past,stats,report

def apply(races,current,history,now):
    """Apply only pre-start; retain baseline score when no validated group effect."""
    cutoff=now.strftime("%Y%m%d")
    past,stats,report=fit(history,cutoff)
    hh,rr=current
    meta={key(m):m for m in rr}
    raw={(key(h),int(h["馬番"])):h for h in hh}
    for r in races:
        day=str(r["date"]).replace("-",""); venue=r["venue"]
        if day!=cutoff or r.get("completed"):continue
        k=(day,venue,int(r["race"])); m=meta.get(k)
        if not m:continue
        g=label(venue,m); rep=report.get(venue,{"status":"WAIT","races":0})
        r["class_group"]={"group":g,**rep}
        if not g:continue
        t=dict(day=day,venue=venue,group=g,prize=prize(m))
        for h in r["horses"]:
            src=raw.get((k,int(h["no"])))
            rating=h["ratings"].get("klass")
            if h.get("cancelled") or not src or number(rating) is None:continue
            c=compare(past.get(ident(src),[]),t,stats)
            if not c:continue
            adjustment=round(c[1]-c[0],3)
            detail=dict(baseline=rating,adjustment=adjustment,evidence_runs=c[2],status=rep["status"])
            if rep["status"]=="ADOPT":
                h["ratings"]["klass"]=round(clip(rating+adjustment),2)
                h.setdefault("feature_provenance",{})["klass"]="賞金差＋同場組数移動の時系列検証補正"
                detail["applied"]=True
            else:detail["applied"]=False
            h["class_group"]=detail
    print("CLASS_GROUP",report,flush=True)

def safe_apply(races,current,history,now):
    # Compute on copies; failures never partially change production ratings.
    import copy
    try:
        shadow=copy.deepcopy(races)
        apply(shadow,current,history,now)
    except Exception as e:
        print("CLASS_GROUP fallback",type(e).__name__,str(e)[:180],flush=True)
        return
    for r,s in zip(races,shadow):
        if "class_group" in s:r["class_group"]=s["class_group"]
        for h,j in zip(r["horses"],s["horses"]):
            if "class_group" in j:
                h["class_group"]=j["class_group"]
                h["ratings"]=j["ratings"]
                if "feature_provenance" in j:h["feature_provenance"]=j["feature_provenance"]
