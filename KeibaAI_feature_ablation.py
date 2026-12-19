"""Offline only: chronological ablation of KeibaAI_venue_validation features.

Uses authorized cached ZIPs; never changes production or outputs live picks.
Python 3.11+, no external dependencies besides the adjacent validation module.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
import KeibaAI_venue_validation as v

BASELINE = "baseline"
FEATURES = tuple(v.FEATURES)
MODELS = (BASELINE,) + FEATURES + ("all",)
MIN_SELECT_RACES = 50
MIN_SELECT_DAYS = 5
MIN_TEST_RACES = 50
MIN_TEST_DAYS = 5
# The selection rule is fixed before inspecting holdout results.
MIN_LOGLOSS_GAIN = .005

def split_dates(dates, select_days=60, test_days=60):
    if select_days < 1 or test_days < 1 or len(dates) <= select_days + test_days:
        raise ValueError("Not enough history for disjoint selection and holdout periods")
    return (dates[:-(select_days+test_days)], dates[-(select_days+test_days):-test_days], dates[-test_days:])

def replace_features(base, candidate, keys):
    result = base.copy()
    for key in keys:
        if key in candidate:
            result[key] = candidate[key]
        else:
            result.pop(key, None)
    return result

def variants(pairs):
    base = [a for a, _ in pairs]
    yield BASELINE, base
    for key in FEATURES:
        yield key, [replace_features(a,b,[key]) for a,b in pairs]
    yield "all", [replace_features(a,b,FEATURES) for a,b in pairs]

def collect(data, selection, holdout):
    history=defaultdict(list); jockey=defaultdict(list); track=defaultdict(list)
    byday=defaultdict(list)
    for k,items in data.items():
        if "帯広" in k[1] or "ばんえい" in k[1]:continue
        byday[k[0]].append((k,items))
    selection=set(selection); holdout=set(holdout)
    out={"selection":defaultdict(list),"holdout":defaultdict(list)}
    for date in sorted(byday):
        staged=[]
        for k,(m,hs) in sorted(byday[date]):
            n=len(hs)
            if n<3:continue
            rank=[v.num(h.get("着順")) for h in hs]
            if sorted(rank)!=list(range(1,n+1)):continue
            winner=rank.index(1)
            part="selection" if date in selection else "holdout" if date in holdout else None
            if part:
                pairs=[v.features(h,m,k[1],history,jockey,track,[],n) for h in hs]
                scores={}
                for name,ratings in variants(pairs):
                    scores[name]=v.metrics(v.probs(ratings),winner)
                counts={name:[sum(name in a for a,b in pairs),sum(name in b for a,b in pairs),n] for name in FEATURES}
                changed={name:sum(a.get(name,50)!=b.get(name,50) for a,b in pairs) for name in FEATURES}
                out[part][k[1]].append({"date":date,"scores":scores,"coverage":counts,"changed":changed})
            for h in hs:staged.append((v.identity(h),v.field(h,m,n)))
        # Even earlier races on the same day cannot enter the retrospective features.
        for ident,o in staged:
            if ident[0]:history[ident].append(o)
            if o["jockey"]:jockey[o["jockey"]].append(o)
            if o["surface"]:track[o["venue"],o["surface"]].append(o)
    return out

def summaries(rows):
    if not rows:return {}
    return {m:dict(top1=mean(r["scores"][m][0] for r in rows),
                   logloss=mean(r["scores"][m][1] for r in rows),
                   brier=mean(r["scores"][m][2] for r in rows),
                   hits=sum(r["scores"][m][0] for r in rows)) for m in MODELS}

def coverage(rows):
    out={}
    for f in FEATURES:
        b=sum(r["coverage"][f][0] for r in rows)
        c=sum(r["coverage"][f][1] for r in rows)
        n=sum(r["coverage"][f][2] for r in rows)
        if n:out[f]=dict(baseline=b/n,candidate=c/n,changed=sum(r["changed"][f] for r in rows)/n)
    return out

def day_count(rows):return len({r["date"] for r in rows})

def choose(rows):
    # Only selection data may enter this function.
    if len(rows)<MIN_SELECT_RACES or day_count(rows)<MIN_SELECT_DAYS:
        return BASELINE,"INSUFFICIENT_SELECTION"
    s=summaries(rows); b=s[BASELINE]
    accepted=[m for m in MODELS[1:]
              if s[m]["logloss"]<=b["logloss"]-MIN_LOGLOSS_GAIN
              and s[m]["brier"]<=b["brier"]
              and s[m]["top1"]>=b["top1"]]
    if not accepted:return BASELINE,"NO_SELECTION_GAIN"
    return min(accepted,key=lambda m:(s[m]["logloss"],s[m]["brier"],m)),"SELECTION_ONLY"

def paired_day_ci(rows, model, index, iterations=1000):
    """Descriptive cluster bootstrap; positive = candidate improvement."""
    if not rows or day_count(rows)<MIN_TEST_DAYS:return None
    days=defaultdict(list)
    for r in rows:
        a=r["scores"][BASELINE][index];b=r["scores"][model][index]
        days[r["date"]].append(b-a if index==0 else a-b)
    groups=[(sum(x),len(x)) for x in days.values()]
    rng=random.Random(1729+index)
    samples=[]
    for _ in range(iterations):
        draw=[rng.choice(groups) for _ in groups]
        samples.append(sum(x[0] for x in draw)/sum(x[1] for x in draw))
    samples.sort()
    return [samples[int(.025*(iterations-1))],samples[int(.975*(iterations-1))]]

def report_track(sel,test):
    chosen,reason=choose(sel)
    ss=summaries(sel); tt=summaries(test)
    result=dict(selection_races=len(sel),selection_dates=day_count(sel),holdout_races=len(test),
                  holdout_dates=day_count(test),selected_model=chosen,selection_status=reason,
                  selection=ss,holdout_exploratory=tt,holdout_feature_coverage=coverage(test))
    if not tt:
        result["status"]="NO_HOLDOUT";return result
    b,c=tt[BASELINE],tt[chosen]
    ci={name:paired_day_ci(test,chosen,i) for i,name in enumerate(("top1","logloss","brier"))}
    result["holdout_selected"]={"baseline":b,"selected":c,
        "delta_top1":c["top1"]-b["top1"],"gain_logloss":b["logloss"]-c["logloss"],
        "gain_brier":b["brier"]-c["brier"],"paired_day_bootstrap_95":ci}
    if len(test)<MIN_TEST_RACES or day_count(test)<MIN_TEST_DAYS:status="INSUFFICIENT_HOLDOUT"
    elif chosen==BASELINE:status="BASELINE_ONLY"
    elif c["logloss"]>=b["logloss"] or c["brier"]>b["brier"] or c["top1"]<b["top1"]:status="HOLDOUT_NOT_IMPROVED"
    elif ci["logloss"] is None or ci["logloss"][0]<=0:status="HOLDOUT_UNCERTAIN"
    else:status="SHADOW_REVIEW"
    result["status"]=status
    return result

def run(data, select_days=60, test_days=60):
    dates=sorted({k[0] for k in data if "帯広" not in k[1] and "ばんえい" not in k[1]})
    prior,selection,holdout=split_dates(dates,select_days,test_days)
    rows=collect(data,selection,holdout)
    s,t=rows["selection"],rows["holdout"]
    venues={name:report_track(s[name],t[name]) for name in sorted(set(s)|set(t))}
    # Global selection is independent from venue selection, also never uses holdout.
    global_result=report_track([x for rs in s.values() for x in rs],[x for rs in t.values() for x in rs])
    return dict(history_dates=len(prior),history_range=[prior[0],prior[-1]],selection_dates=selection,
        holdout_dates=holdout,models=list(MODELS),global_comparison=global_result,venues=venues,
        notes=["SHADOW ONLY: no production model changes, no live predictions or betting.",
        "Fixed approximate feature comparison, not the production Monte Carlo or return analysis.",
        "Final holdout model is selected using earlier selection period only. Other holdout models are exploratory, not a second selection.",
        "Prior period builds historical features; completed earlier days enter later predictions sequentially.",
        "Retrospective confirmed starters and going: publication time is not proven. Same-day track bias, clock and body weight unavailable in this experiment.",
        "Bias means historical track-style proxy, not bias observed on the day. Class remains a prize proxy.",
        "Banei excluded: incompatible race format. Incomplete or tied ranks excluded.",
        "Day-cluster intervals are descriptive, not adjusted for multiple venue comparisons. Independent future evaluation remains necessary."])

def print_table(report):
    print("Venue | selection R | test R | selected | base top1 | selected top1 | status")
    for name,r in report["venues"].items():
        x=r.get("holdout_selected",{})
        a=x.get("baseline",{}).get("top1");b=x.get("selected",{}).get("top1")
        fmt=lambda q: "--" if q is None else f"{q*100:.2f}%"
        print(f"{name} | {r['selection_races']} | {r['holdout_races']} | {r['selected_model']} | {fmt(a)} | {fmt(b)} | {r['status']}")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history-dir",default=".race-cache");p.add_argument("--select-days",type=int,default=60)
    p.add_argument("--test-days",type=int,default=60);p.add_argument("--out",default="feature_ablation.json")
    a=p.parse_args()
    files=sorted(Path(a.history_dir).glob("*.zip"))
    if not files:raise SystemExit("No cached ZIPs found")
    report=run(v.read_paths(files),a.select_days,a.test_days)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print_table(report);print("Saved:",out)
if __name__=="__main__":main()
