"""Retrospective same-day track-bias experiment. No network or production changes.

Only earlier races with complete results, same course surface/going, and
a conservative schedule gap are considered. Schedule gaps do NOT prove
publication timestamps; output is a retrospective hypothesis, not a live test.
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
import KeibaAI_venue_validation as v

MODELS=("neutral","historical","day_only_60m","combined_60m","combined_30m")
def minutes(m):
    s=str(m.get("発走時刻") or "").strip().replace(":","")
    if not re.fullmatch(r"\d{3,4}",s):return None
    s=s.zfill(4); h=int(s[:2]); minute=int(s[2:])
    return h*60+minute if h<24 and minute<60 else None

def gate_band(g,n):
    # Frame number is normally 1..8. Use inside/outside frame bands, not horse number.
    if g is None or int(g)!=g or not 1<=g<=8:return None
    return "inner" if g<=3 else "outer" if g>=6 else "middle"

def prior_style(h,history):
    xs=history.get(v.identity(h),[])[-5:]
    ps=[x["early"] for x in xs if x["early"] is not None]
    return v.style(mean(ps) if ps else None)

def residuals(previous,course_history,target_meta,target_no,gap):
    now=minutes(target_meta); dist=v.num(target_meta.get("距離"))
    surf=str(target_meta.get("芝ダート区分") or "").strip()
    going=str(target_meta.get("馬場") or "").strip()
    if now is None or not surf or not going or dist is None:return {},0
    groups=defaultdict(list); nr=0
    # Historical track tendencies act as a reference; today's residual is shrunk.
    hist=[x for x in course_history if x["going"]==going and v.near(x["distance"],dist)]
    refs=defaultdict(list)
    for x in hist:
        st=v.style(x["early"]); gate=gate_band(x["gate"],x["n"])
        if st:refs["style",st].append(x["y"])
        if gate:refs["gate",gate].append(x["y"])
    for race_no,meta,obs in previous:
        t=minutes(meta)
        if race_no>=target_no or t is None or now-t<gap:continue
        if str(meta.get("芝ダート区分") or "").strip()!=surf or str(meta.get("馬場") or "").strip()!=going:continue
        if not v.near(v.num(meta.get("距離")),dist):continue
        nr+=1
        for x in obs:
            for typ,group in (("style",v.style(x["early"])),("gate",gate_band(x["gate"],x["n"]))):
                if group is None:continue
                ref=refs[typ,group]
                # Require meaningful reference support; do not invent tendency.
                if len(ref)<20:continue
                prior=v.smooth(ref,20)
                groups[typ,group].append(x["y"]-prior)
    if nr<2:return {},nr
    # Shrink residual to zero, and cap absolute score correction.
    return {k:max(-15,min(15,sum(xs)/(len(xs)+20))) for k,xs in groups.items() if len(xs)>=3},nr

def correction(h,history,values,n):
    st=prior_style(h,history); gate=gate_band(v.num(h.get("枠番")),n)
    terms=[values[k] for k in (("style",st),("gate",gate)) if k in values]
    return mean(terms) if terms else None

def assign(base,hist,delta,combine):
    out=base.copy()
    out.pop("bias",None)
    if combine and hist is not None:out["bias"]=hist
    if delta is not None:out["bias"]=v.clip((hist if combine and hist is not None else 50)+delta)
    return out

def evaluate(data,days):
    history=defaultdict(list); jockey=defaultdict(list); track=defaultdict(list)
    byday=defaultdict(list)
    for k,items in data.items():
        if "帯広" not in k[1] and "ばんえい" not in k[1]:byday[k[0]].append((k,items))
    dates=sorted(byday)
    if days<1 or len(dates)<=days:raise ValueError("Insufficient historical dates")
    test=set(dates[-days:])
    result=defaultdict(list); cover=defaultdict(lambda:defaultdict(int))
    for day in dates:
        staged=[]; earlier=defaultdict(list)
        for k,(m,hs) in sorted(byday[day]):
            n=len(hs); ranks=[v.num(h.get("着順")) for h in hs]
            if n<3 or any(x is None for x in ranks) or sorted(ranks)!=list(range(1,n+1)):continue
            venue=k[1]; surf=str(m.get("芝ダート区分") or "").strip()
            actual=[v.field(h,m,n) for h in hs]
            for h,o in zip(hs,actual):staged.append((v.identity(h),o))
            if day in test:
                reference=track.get((venue,surf),[])
                e60,r60=residuals(earlier[venue],reference,m,k[2],60)
                e30,r30=residuals(earlier[venue],reference,m,k[2],30)
                rows={x:[] for x in MODELS}; count60=count30=0
                for h in hs:
                    base,cand=v.features(h,m,venue,history,jockey,track,[],n)
                    historic=cand.get("bias")
                    a=correction(h,history,e60,n);b=correction(h,history,e30,n)
                    count60+=a is not None;count30+=b is not None
                    rows["neutral"].append(assign(base,None,None,False))
                    rows["historical"].append(assign(base,historic,None,True))
                    rows["day_only_60m"].append(assign(base,None,a,False))
                    rows["combined_60m"].append(assign(base,historic,a,True))
                    rows["combined_30m"].append(assign(base,historic,b,True))
                winner=ranks.index(1)
                result[venue].append({x:v.metrics(v.probs(rows[x]),winner) for x in MODELS})
                cv=cover[venue];cv["runners"]+=n;cv["races"]+=1
                cv["races_with_2_earlier_60m"]+=r60>=2;cv["races_with_2_earlier_30m"]+=r30>=2
                cv["runners_with_delta_60m"]+=count60;cv["runners_with_delta_30m"]+=count30
            earlier[venue].append((k[2],m,actual))
        for ident,o in staged:
            if ident[0]:history[ident].append(o)
            if o["jockey"]:jockey[o["jockey"]].append(o)
            if o["surface"]:track[o["venue"],o["surface"]].append(o)
    def summarize(rs):
        return {k:dict(top1=mean(r[k][0] for r in rs),logloss=mean(r[k][1] for r in rs),
                    brier=mean(r[k][2] for r in rs),hits=sum(r[k][0] for r in rs)) for k in MODELS}
    report={venue:dict(races=len(rs),metrics=summarize(rs),coverage=dict(cover[venue])) for venue,rs in sorted(result.items())}
    allrows=[x for rs in result.values() for x in rs]
    return dict(status="RETROSPECTIVE_PROXY_ONLY",test_dates=sorted(test),history_dates=len(dates)-len(test),
                global_comparison=summarize(allrows) if allrows else {},venues=report,
                notes=["Published result observation time and actual off time are not recorded. 30/60 minute scheduled gaps are proxy assumptions only.",
                       "Prior races: same venue, surface, going, distance within 200m, complete unique ranks, at least two earlier races.",
                       "Current-race actual corner positions are not used for features; style is inferred from earlier days.",
                       "Bias uses one existing 5-point slot, not an additional score; historical style and day residual are compared and shrunk.",
                       "No live predictions, payouts, bet recommendations or production changes. Confirm with future timestamped snapshots."])

def main():
    p=argparse.ArgumentParser();p.add_argument("--history-dir",default=".race-cache");p.add_argument("--days",type=int,default=60);p.add_argument("--out",default="day_bias_validation.json");a=p.parse_args()
    paths=sorted(Path(a.history_dir).glob("*.zip"))
    if not paths:raise SystemExit("No authorized historical ZIP files found")
    report=evaluate(v.read_paths(paths),a.days);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    for venue,r in report["venues"].items():
        print(venue,r["races"],"R",json.dumps(r["metrics"],ensure_ascii=False),r["coverage"])
    print("Saved:",out)
if __name__=="__main__":main()
