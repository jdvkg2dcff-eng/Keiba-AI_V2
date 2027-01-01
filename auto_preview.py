"""Pre-race forecast presentation; official odds are used only for classifying outsiders."""
import csv, io, json, math, os, re, time, zipfile, urllib.request
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from unicodedata import normalize

URL="https://www.keiba.go.jp/KeibaWeb/DataDownload/OddsDataDownload?type=daily"
JST=timezone(timedelta(hours=9))

def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def load(path,default):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError): return default

def parse_odds(raw,day):
    results=defaultdict(dict)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            if not info.filename.lower().endswith("_odds.csv"): continue
            if info.file_size>120_000_000: raise ValueError("odds CSV too large")
            b=z.read(info)
            try: s=b.decode("utf-8-sig")
            except UnicodeDecodeError: s=b.decode("cp932")
            for row in csv.DictReader(io.StringIO(s)):
                x={normalize("NFKC",k).strip():str(v or "").strip() for k,v in row.items() if k}
                if x.get("競走年月日")!=day.replace("-","") or normalize("NFKC",x.get("賭式","")) not in ("単勝","単勝式"): continue
                try:
                    no=str(int(x["番号1"])); odds=float(x["オッズ"]); race=int(x["レース番号"])
                    if int(no)<1 or race<1 or not math.isfinite(odds) or odds<1: continue
                    k=f"{day}|{x['競馬場']}|{race}"
                    if no in results[k] and results[k][no]!=odds: results[k][no]=None
                    else: results[k][no]=odds
                except (ValueError,KeyError,TypeError): continue
    return dict(results)

def market(path,day):
    # Cache the attempt as well as successes, and never fetch more often than every 2 min per cache.
    if os.getenv("NAR_USE_AUTHORIZED")!="yes":
        return {}
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data=load(path,{})
    if not isinstance(data,dict): data={}
    now=time.time()
    if now-float(data.get("attempt",0))<125:
        return data if data.get("day")==day and now-float(data.get("fetched",0))<=900 else {}
    data["attempt"]=now
    save(path,data)
    try:
        req=urllib.request.Request(URL,headers={"User-Agent":"KeibaAI official data downloader"})
        with urllib.request.urlopen(req,timeout=25) as res:
            if not res.geturl().startswith("https://www.keiba.go.jp/"): raise ValueError("unexpected URL")
            raw=res.read(50_000_001)
        if len(raw)>50_000_000: raise ValueError("odds ZIP too large")
        rows=parse_odds(raw,day)
        if not rows: raise ValueError("no current-date win odds")
        # KeibaAI all odds capture v1: same authorized download; no extra request
        try:
            from keiba_kelly_shadow import parse_all_odds
            kelly_rows=parse_all_odds(raw,day)
            place_rows={key:v['place'] for key,v in kelly_rows.items() if 'place' in v}
        except Exception as exc:
            print("Kelly odds unavailable:",type(exc).__name__,flush=True)
            kelly_rows={};place_rows={}
        data={"day":day,"attempt":now,"fetched":time.time(),"rows":rows,"place_rows":place_rows,"kelly_rows":kelly_rows}
        save(path,data)
        print("AUTO PREVIEW: NAR odds races",len(rows),flush=True)
    except Exception as e:
        print("AUTO PREVIEW: odds unavailable",type(e).__name__,flush=True)
    return data if data.get("day")==day and time.time()-float(data.get("fetched",0))<=900 else {}

ODDS_KINDS=("win","place","pair","exacta","wide","trio","trifecta")

def upcoming(r, now):
    if r.get("completed") or r.get("date")!=now.astimezone(JST).date().isoformat(): return False
    try:
        t=str(r["time"]).replace(":","").zfill(4)
        if len(t)!=4 or not t.isdigit(): return False
        start=datetime.fromisoformat(r["date"]+"T"+t[:2]+":"+t[2:]).replace(tzinfo=JST)
        return now<start
    except (ValueError, KeyError, TypeError): return False

def prefetch_official_odds(races,state_path,now):
    if os.getenv("NAR_USE_AUTHORIZED")!="yes": return
    if not any(upcoming(r,now) for r in races): return
    try:
        market(Path(state_path).parent/"preview-odds-cache.json",now.astimezone(JST).date().isoformat())
    except Exception as exc:
        print("OFFICIAL ODDS prefetch unavailable:",type(exc).__name__,flush=True)

def official_odds_status(races,state_path,now):
    # This reports retrieval time, not the source's production timestamp.
    day=now.astimezone(JST).date().isoformat()
    pending=[r for r in races if upcoming(r,now)]
    cache=load(Path(state_path).parent/"preview-odds-cache.json",{})
    status={"day":day,"pending_races":len(pending),"fetched_at":None,
            "condition":"no_upcoming" if not pending else "unavailable",
            "by_kind":{k:{"races":0,"combinations":0} for k in ODDS_KINDS}}
    if not pending or os.getenv("NAR_USE_AUTHORIZED")!="yes" or cache.get("day")!=day: return status
    try:
        fetched=float(cache["fetched"])
        age=now.timestamp()-fetched
        if not 0<=age<=900: return status
        status["fetched_at"]=datetime.fromtimestamp(fetched,JST).isoformat()
        status["condition"]="cached" if age>360 or float(cache.get("attempt",0))>fetched else "retrieved"
        for r in pending:
            key=f"{r['date']}|{r['venue']}|{r['race']}"
            active={str(h["no"]) for h in r["horses"] if not h.get("cancelled")}
            maps=cache.get("kelly_rows",{}).get(key,{})
            counts={}
            for kind in ODDS_KINDS:
                values=maps.get(kind,{})
                if kind=="win":
                    values={n:(v,v) for n,v in cache.get("rows",{}).get(key,{}).items() if isinstance(v,(int,float))}
                count=sum(1 for c,v in values.items() if set(c.split("-"))<=active
                          and isinstance(v,(tuple,list)) and len(v)==2
                          and all(isinstance(x,(int,float)) and math.isfinite(x) for x in v)
                          and 1<=v[0]<=v[1])
                counts[kind]=count
                status["by_kind"][kind]["races"]+=bool(count)
                status["by_kind"][kind]["combinations"]+=count
            r["official_odds_status"]={"fetched_at":status["fetched_at"],"condition":status["condition"],"counts":counts}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        print("OFFICIAL ODDS status unavailable:",type(exc).__name__,flush=True)
    return status

def valid(p):
    return isinstance(p,(float,int)) and not isinstance(p,bool) and math.isfinite(p) and 0<=p<=1

def grade(p,base,cov):
    # Deliberately provisional. Confidence is a separate per-pick score, not calibrated accuracy.
    tiers="DCBAS"
    g=4 if p>=.70 else 3 if p>=.50 else 2 if p>=.30 else 1 if p>=.15 else 0
    cap=tiers.index(base) if base in tiers else 0
    return tiers[min(g,cap,4 if cov>=.9 else 2 if cov>=.75 else 1 if cov>=.55 else 0)]

def make_preview(r, f, market_row, market_at=None):
    active={str(h["no"]) for h in r["horses"] if not h.get("cancelled")}
    w=f.get("win",{})
    if len(active)<3 or set(w)!=active or not all(valid(v) for v in w.values()) or abs(sum(w.values())-1)>.02: return None
    coverage=f.get("coverage",r.get("coverage",0))
    if not valid(coverage): coverage=0
    base=f.get("grade","D")
    def ticket(kind, key,p):
        return {"kind":kind,"key":key,"p":p,"grade":grade(p,base,coverage)}
    win=[ticket("win",k,p) for k,p in sorted(w.items(),key=lambda x:(-x[1],int(x[0])))]
    out={"at":f["at"],"trials":f.get("trials"),"coverage":coverage,"horses":win,"bets":[],"outsiders":[],"market":"unavailable"}
    out["bets"].append(win[0])
    for kind in ("pair","wide","exacta","trio","trifecta"):
        rows=f.get(kind,[]) if kind in ("pair","wide") else f.get("visual_extra",{}).get(kind,[])
        clean=[]
        for x in rows:
            k=x.get("pair",""); ns=k.split("-"); p=x.get("p")
            if len(ns)==(3 if kind in ("trio","trifecta") else 2) and len(set(ns))==len(ns) and set(ns)<=active and valid(p):
                clean.append(ticket(kind,k,p))
        out["bets"].extend(sorted(clean,key=lambda x:-x["p"])[:3])
    # Classify real outsiders only when all active horses have a current market price.
    # Raw official prices are not copied into public output.
    if market_at and set(market_row)>=active and all(isinstance(market_row[k],(int,float)) and market_row[k]>=1 for k in active):
        out["market"]="available"
        out["market_at"]=market_at
        odds={k:market_row[k] for k in active}
        for x in win:
            o=odds[x["key"]]
            if o>=20 and x["p"]>=.03:
                out["outsiders"].append({**x,"category":"大穴" if o>=50 else "穴"})
        out["outsiders"]=out["outsiders"][:3]
    return out

def wrap_process(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:
            ledger_path=Path(state_path)
            ledger=load(ledger_path,{}).get("forecasts",{})
            day=now.date().isoformat()
            pending=[]
            for r in races:
                k=f"{r['date']}|{r['venue']}|{r['race']}"
                f=ledger.get(k,{})
                if r.get("completed") or r["date"]!=day or f.get("at")!=now.isoformat(): continue
                try:
                    if datetime.fromisoformat(f["start"])<=datetime.now(JST): continue
                except (KeyError,ValueError,TypeError): continue
                pending.append((r,k,f))
            data=market(ledger_path.parent/"preview-odds-cache.json",day) if pending else {}
            at=datetime.fromtimestamp(data["fetched"],JST).isoformat() if data.get("fetched") else None
            count=0
            for r,k,f in pending:
                if datetime.fromisoformat(f["start"])<=datetime.now(JST): continue
                p=make_preview(r,f,data.get("rows",{}).get(k,{}),at)
                if p:
                    r["auto_preview"]=p
                    count+=1
            print("AUTO PREVIEW: published",count,"races",flush=True)
        except Exception as e:
            print("AUTO PREVIEW WARNING:",type(e).__name__,flush=True)
        return result
    return process
