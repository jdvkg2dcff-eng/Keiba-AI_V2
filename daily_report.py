"""KeibaAI: daily pre-race predictions vs official payout ledger."""
import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
KINDS = {"win": "単勝（本命1頭）", "pair": "馬連（50%以上）", "wide": "ワイド（70%以上）"}

def stamp(value):
    d = datetime.fromisoformat(value)
    if d.tzinfo is None:
        raise ValueError("timestamp has no timezone")
    return d

def probability(p):
    return isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and 0 <= p <= 1

def pair_key(s):
    parts = str(s).split("-")
    if len(parts) != 2 or not all(p.isdigit() and int(p)>0 for p in parts):
        raise ValueError("bad pair")
    a,b = sorted(map(int,parts))
    if a == b:
        raise ValueError("duplicate horse")
    return f"{a}-{b}"

def empty():
    return {"n":0, "hit":0, "stake":0, "return":0, "races":0, "hit_races":0}

def collect(state, races, day):
    keys = {f"{r['date']}|{r['venue']}|{int(r['race'])}" for r in races if r.get("date") == day}
    rows = []
    skipped = defaultdict(int)
    for k,f in sorted(state["forecasts"].items()):
        if not k.startswith(day+"|"):
            continue
        keys.add(k)
        try:
            if not stamp(f["at"]) < stamp(f["start"]):
                skipped["発走前保存なし"] += 1
                continue
            win = f["win"]
            if not win or not all(str(n).isdigit() and int(n)>0 and probability(p) for n,p in win.items()) or abs(sum(win.values())-1)>0.005:
                raise ValueError("invalid win")
            # Only official payout rows with verified final starters are eligible.
            outcome = state["outcomes"].get(k, {})
            active = {int(n) for n in f.get("final_active", [])}
            winners = [x.split(":")[1] for x in outcome if x.startswith("win:")]
            if len(active)<3 or len(winners)!=1 or int(winners[0]) not in active:
                skipped["結果未確定・出走馬未確認・同着等"] += 1
                continue
            top = max(win, key=win.get)
            choices = {"win":[str(top)], "pair":[], "wide":[]}
            for kind, limit in (("pair",.5),("wide",.7)):
                choices[kind] = sorted({pair_key(x["pair"]) for x in f[kind] if probability(x["p"]) and x["p"]>=limit})
            scored = {}
            for kind, tickets in choices.items():
                # An absent payout category is unknown, not a miss.
                settled = {q.split(":",1)[1]:p for q,p in outcome.items()
                           if q.startswith(kind+":") and isinstance(p,int) and p>0}
                if not settled:
                    continue
                valid = [t for t in tickets if all(int(n) in active for n in t.split("-"))]
                if valid:
                    amounts = [settled.get(t,0) for t in valid]
                    scored[kind] = (len(valid), sum(p>0 for p in amounts), sum(amounts))
            rows.append((k, scored))
        except (KeyError, ValueError, TypeError, AttributeError):
            skipped["予測・結果形式不正"] += 1
    def aggregate(selected):
        res = {k:empty() for k in KINDS}
        for _, scored in selected:
            for kind,(n,h,ret) in scored.items():
                d=res[kind]
                d["n"]+=n; d["hit"]+=h; d["stake"]+=100*n; d["return"]+=ret
                d["races"]+=1; d["hit_races"]+=int(h>0)
        return res
    venues=sorted({k.split("|")[1] for k in keys})
    return {"date":day,"total_races":len(keys),"saved":sum(k.startswith(day+"|") for k in state["forecasts"]),
            "settled":len(rows),"skipped":dict(skipped),"stats":aggregate(rows),
            "venues":{v:aggregate([(k,s) for k,s in rows if k.split("|")[1]==v]) for v in venues}}

def pct(a,b):
    return f"{100*a/b:.1f}%" if b else "対象なし"

def format_report(r):
    lines=[f"【KeibaAI V2｜{r['date']} 日別成績】",
           f"当日掲載・保存 {r['total_races']}R / 予想保存 {r['saved']}R / 結果照合 {r['settled']}R",
           "発走前の最終保存予想のみ・仮想購入各100円"]
    for k,l in KINDS.items():
        d=r["stats"][k]
        lines += [f"■ {l}：{d['hit']}/{d['n']}点 的中率 {pct(d['hit'],d['n'])}",
                  f"  レース的中 {d['hit_races']}/{d['races']}R｜仮想回収率 {pct(d['return'],d['stake'])}｜収支 {d['return']-d['stake']:+,}円"]
    lines += ["■ 競馬場別（単勝本命）"]
    for v,s in r["venues"].items():
        d=s["win"]
        lines.append(f"{v}：{d['hit']}/{d['n']}R（{pct(d['hit'],d['n'])}）")
    if not r["venues"]:
        lines.append("掲載レースなし（休催・取得失敗の区別は未確認）")
    lines.append(f"未保存 {max(0,r['total_races']-r['saved'])}R / 照合除外・未確定 {r['saved']-r['settled']}R")
    if r["settled"] < r["total_races"]:
        lines.append("未照合レースあり：暫定集計")
    lines.append("取消馬を含む券・未確認結果は除外。実購入の収支ではありません。")
    learning=r.get("adaptive_learning")
    if learning:
        lines.append("■ 自動学習：保存 "+str(learning.get("saved_snapshots",0))+"R / 照合 "+str(learning.get("settled_snapshots",0))+"R")
        lines.append("  全体 "+str(learning.get("global_validation",{}).get("status",learning.get("status","未確認")))+" / 専用モデル "+str(len(learning.get("venues",{})))+"場")
        lines.append("  WAIT=蓄積中 / ADOPT=採用 / KEEP=継続 / BASELINE=基本モデル")
    review=r.get("ability_review",{})
    if review.get("all"):
        g=review["all"]; s=g.get("stats",{})
        lines.append("■ 新能力査定："+str(g.get("status"))+" / 保存 "+str(g.get("saved",0))+"R / 照合 "+str(s.get("n",0))+"R")
        if s.get("n"):
            for label,kind in [("単勝","win"),("馬連","pair"),("ワイド","wide"),("三連複","trio")]:
                lines.append("  "+label+"（最多確率1点） "+f"{100*s['base'][kind]:.1f}% → {100*s['candidate'][kind]:.1f}%")
        lines.append("  専用候補 "+str(sum(k!="all" for k in review))+" / 採用 "+str(sum(v.get("status")=="ADOPT" for v in review.values())))
    cmp=r.get("raceflow_comparison",{})
    if cmp:
        lines.append("■ 展開モデル旧→新：保存 "+str(cmp.get("saved",0))+"R / 照合 "+str(cmp.get("n",0))+"R")
        if cmp.get("n"):
            for label,k in [("単勝","win"),("馬連","pair"),("ワイド","wide"),("三連複","trio")]:
                lines.append("  "+label+"（最多確率1点） "+f"{cmp['old'][k]*100:.1f}% → {cmp['new'][k]*100:.1f}%")
    _u=r.get("performance_upgrade")
    if _u:
        lines.append(f"■ 改善モデル：{_u['status']}／保存{_u['saved']}R・照合{_u['n']}R／{_u['days']}日（前日まで）")
        if _u.get("base") and _u.get("candidate"):
            for _k,_n in (("win","単勝"),("pair","馬連"),("wide","ワイド")):
                lines.append(f"  {_n}最多1点：{_u['base'][_k]['hit']:.1%}→{_u['candidate'][_k]['hit']:.1%}")
        lines.append("校正："+"/".join(_u["calibration"]["base"][_k]["status"] for _k in ("win","pair","wide"))+"（単/連/ワイド）")
    return "\n".join(lines)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",default=".phase6-state/ledger.json")
    p.add_argument("--races",default="data/races.json")
    p.add_argument("--send",action="store_true")
    p.add_argument("--date")
    a=p.parse_args()
    now=datetime.now(JST)
    day=a.date or now.date().isoformat()
    datetime.strptime(day,"%Y-%m-%d")
    state_path=Path(a.state)
    state=json.loads(state_path.read_text(encoding="utf-8"))
    races=json.loads(Path(a.races).read_text(encoding="utf-8"))
    report=collect(state,races,day)
    report['market_audit'] = _keiba_market_data(state_path, day)
    report['place_evaluation'] = _keiba_place_data(state_path, day)
    # KeibaAI performance evidence v1
    try:
        _p=state_path.parent/"performance-personality-v1.json"
        _d=json.loads(_p.read_text(encoding="utf-8"))
        if _d.get("decision_day")==day:
            report["performance_upgrade"]={**_d["review"],"saved":len(_d["records"]),"calibration":_d["calibration"]}
    except (OSError,ValueError,KeyError,TypeError):
        pass
    # RaceFlow2 comparison report
    try:
        stats=json.loads(Path("data/stats.json").read_text(encoding="utf-8"))
        if stats.get("updated_at","")[:10]==day:report["raceflow_comparison"]=stats.get("raceflow_comparison",{})
    except (OSError,ValueError,TypeError):pass
    # Ability review daily report
    try:
        stats=json.loads(Path("data/stats.json").read_text(encoding="utf-8"))
        if stats.get("updated_at","")[:10]==day:report["ability_review"]=stats.get("ability_review",{})
    except (OSError,ValueError,TypeError):pass
    # Adaptive learning daily status v1
    try:
        latest=json.loads(Path("data/stats.json").read_text(encoding="utf-8"))
        if latest.get("updated_at","")[:10]==day and "adaptive_learning" in latest:
            report["adaptive_learning"]=latest["adaptive_learning"]
    except (OSError,ValueError,TypeError):
        pass
    report_text=format_report(report)
    print(report_text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a",encoding="utf-8") as fp:
            fp.write("### 日別成績\n\n"+report_text.replace("\n","  \n")+"\n")
    out=Path("data/daily-reports")/(day+".json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    if not a.send:
        return
    if day != now.date().isoformat() or now.hour < 22:
        print("通知は当日22時以降のみ。")
        return
    marker=state_path.parent/"daily-report-sent"/(day+".json")
    if marker.exists():
        print("当日分は通知済み")
        return
    webhook=os.environ.get("DISCORD_WEBHOOK_URL","").strip()
    if not webhook.startswith(("https://discord.com/api/webhooks/","https://discordapp.com/api/webhooks/")):
        raise SystemExit("DISCORD_WEBHOOK_URL が未設定または不正")
    content=format_report(report)
    if len(content)>1950:
        content=content[:1900]+"\n（競馬場別表示の一部を省略）"
    body=json.dumps({"content":content,"allowed_mentions":{"parse":[]}},ensure_ascii=False).encode()
    req=Request(webhook,data=body,headers={"Content-Type":"application/json","User-Agent":"KeibaAI-daily-report"},method="POST")
    try:
        with urlopen(req,timeout=30) as res:
            if not 200<=res.status<300:
                raise RuntimeError("notification rejected")
    except (HTTPError,URLError,TimeoutError) as e:
        # Never expose the secret URL in logs.
        raise SystemExit(f"Discord通知失敗: {type(e).__name__}") from None
    marker.parent.mkdir(parents=True,exist_ok=True)
    marker.write_text(json.dumps({"sent_at":now.isoformat()}),encoding="utf-8")
    print("Discord通知完了")

# KeibaAI V3 daily inclusion v1
_keiba_v3_old_format = format_report
def format_report(*args, **kwargs):
    text = _keiba_v3_old_format(*args, **kwargs)
    try:
        from keiba_v3 import report
        from pathlib import Path
        import json
        x = json.loads(Path('data/stats.json').read_text(encoding='utf8'))
        if x.get('keiba_v3'):text += '\n' + report(x)
    except Exception:pass
    return text

# KeibaAI place daily v1
from keiba_place_report import load as _keiba_place_data, insert as _keiba_place_insert
_keiba_place_old_format = format_report
def format_report(r):
    return _keiba_place_insert(_keiba_place_old_format(r), r)

# KeibaAI favorite audit daily v1
from keiba_market_report import load as _keiba_market_data, insert as _keiba_market_insert
_keiba_market_old_format = format_report
def format_report(r):
    return _keiba_market_insert(_keiba_market_old_format(r), r)

# KeibaAI ultra daily v5
_keiba_ultra_old_report = format_report
def format_report(*args, **kwargs):
    out = _keiba_ultra_old_report(*args, **kwargs)
    try:
        import json
        from pathlib import Path
        s=json.loads(Path('data/stats.json').read_text(encoding='utf8')).get('elite',{})
        c=s.get('policy',{}).get('champion',{})
        if not c:return out
        lines=['■ ULTRA 実測採用判定 '+c['status']+' / '+c['selected'],
               '同一レース '+str(c['n'])+'/'+str(c['need'])+'R / '+str(c['days'])+'/'+str(c['need_days'])+'日']
        rc=s.get('research',{}).get('policy',{}).get('global',{})
        if rc:lines.append('研究候補 '+rc['status']+' / '+rc['selected']+' / 最大比較 '+str(rc['n'])+'R')
        ul=s.get('ultra',{})
        if ul:lines.append('追加木モデル学習 '+str(ul.get('tree_train',0))+'R / レース別エラー '+str(len(ul.get('race_errors',[])))+'件')
        roi=s.get('quality_today',{}).get('roi',{}).get('published',{})
        for k,lab in [('win','単勝'),('place','複勝'),('pair','馬連'),('wide','ワイド')]:
            q=s['today'][k];a=roi.get(k,{})
            line=lab+' '+str(q['hit'])+'/'+str(q['n'])+'点'+(' '+format(q['hit']/q['n']*100,'.1f')+'%' if q['n'] else ' 未照合')
            if a.get('n'):line+=' / 仮想回収率 '+format(a['return_yen']/a['n'],'.1f')+'%（'+str(a['n'])+'点）'
            lines.append(line)
        return out+'\n'+'\n'.join(lines)
    except Exception:return out

# KeibaAI verified A/S report v1
_as_original_collect = collect
def collect(state,races,day):
    out=_as_original_collect(state,races,day)
    try:
        from keiba_as_extract import summarize
        out['as_extract']=summarize(state,day)
    except Exception:pass
    return out
_as_original_report = format_report
def format_report(*args,**kwargs):
    out=_as_original_report(*args,**kwargs)
    r=args[0] if args else kwargs.get('r',{})
    q=r.get('as_extract',{})
    if not q:return out
    lines=[]
    for g in ('S','A'):
        lines.append('■ 検証済み信頼度 '+g+'（ELITE ULTRA）')
        for k,lab in [('win','単勝'),('place','複勝'),('pair','馬連'),('wide','ワイド')]:
            x=q['today'][g][k];a=q['all'][g][k]
            fmt=lambda z: str(z['hit'])+'/'+str(z['n'])+'点 '+format(z['hit']/z['n']*100,'.1f')+'%' if z['n'] else '未照合'
            lines.append(lab+' 本日 '+fmt(x)+' / 累計 '+fmt(a)+' / 本日未照合 '+str(x['saved']-x['n']))
    # Put the new section near the beginning, before the existing notification truncation.
    return '\n'.join(out.splitlines()[:1]+lines+out.splitlines()[1:])

# KeibaAI Kelly virtual report v3
_kelly_old_collect = collect
def collect(state,races,day):
    out=_kelly_old_collect(state,races,day)
    try:
        from keiba_kelly_shadow import summarize
        out['kelly_shadow']=summarize(state,day)
    except Exception:pass
    return out
_kelly_old_format = format_report
def format_report(*args,**kwargs):
    out=_kelly_old_format(*args,**kwargs)
    r=args[0] if args else kwargs.get('r',{})
    groups=r.get('kelly_shadow',{}).get('by_kind',{})
    if not groups:return out
    lines=['■ ケリー仮想累計（的中/照合）']
    for kind,label in [('win','単勝'),('place','複勝'),('pair','馬連'),('exacta','馬単'),('wide','ワイド'),('trio','三連複'),('trifecta','三連単')]:
        parts=[]
        for g in ('S','A'):
            q=groups[kind][g]
            v=f"指数{q['balance_index']:.1f}" if q['simulated'] else '未検証'
            parts.append(f"{g} {q['hits']}/{q['settled']} {v}")
        lines.append(label+'：'+' / '.join(parts))
    return '\n'.join(out.splitlines()[:1]+lines+out.splitlines()[1:])

# KeibaAI live value daily report v1
_live_value_collect=collect
def collect(state,races,day):
    out=_live_value_collect(state,races,day)
    try:
        from keiba_live_value import summarize,ROOT
        out['live_value']=summarize(state,state.get(ROOT,{}),day)
    except Exception:pass
    return out
_live_value_format=format_report
def format_report(*args,**kwargs):
    out=_live_value_format(*args,**kwargs)
    r=args[0] if args else kwargs.get('r',{})
    groups=r.get('live_value',{}).get('today')
    if not groups:return out
    lines=['■ 期待値抽出（発走前の初回1位・仮想均等）']
    for kind,label in [('win','単勝'),('place','複勝'),('pair','馬連'),('exacta','馬単'),('wide','ワイド'),('trio','三連複'),('trifecta','三連単')]:
        q=groups[kind];rate=f"{q['return_rate']:.1%}" if q['settled'] else '未照合'
        lines.append(f"{label}：{q['hits']}/{q['settled']}点 仮想回収 {rate}（保存{q['saved']}）")
    return '\n'.join(out.splitlines()[:1]+lines+out.splitlines()[1:])

# KeibaAI extended research daily report v1
_extended_collect=collect
def collect(state,races,day):
    out=_extended_collect(state,races,day)
    root=state.get('extended_research_v1',{});data=[r for k,r in root.get('records',{}).items() if k[:10]==day]
    checked=[r for r in data if r.get('result')]
    out['extended_research']={'saved':len(data),'settled':len(checked),'candidate_hit':sum(r['candidate'] in r['result']['win'] for r in checked),'baseline_hit':sum(r['baseline'] in r['result']['win'] for r in checked)}
    return out
_extended_format=format_report
def format_report(*args,**kwargs):
    out=_extended_format(*args,**kwargs);r=args[0] if args else kwargs.get('r',{});a=r.get('extended_research')
    if not a:return out
    line=f"■ 展開参考モデル（単勝・同一レース）保存{a['saved']}R／照合{a['settled']}R：参考{a['candidate_hit']}／現行{a['baseline_hit']} 的中（未採用）"
    return '\n'.join(out.splitlines()[:1]+[line]+out.splitlines()[1:])

# KeibaAI observed motion daily report v1
_motion_collect=collect
def collect(state,races,day):
    out=_motion_collect(state,races,day);root=state.get('motion_research_v1',{});data=[r for k,r in root.get('records',{}).items() if k[:10]==day];checked=[r for r in data if r.get('result')]
    out['motion_research']={'saved':len(data),'settled':len(checked),'candidate_hit':sum(r['candidate'] in r['result']['win'] for r in checked),'baseline_hit':sum(r['baseline'] in r['result']['win'] for r in checked)}
    return out
_motion_format=format_report
def format_report(*args,**kwargs):
    out=_motion_format(*args,**kwargs);r=args[0] if args else kwargs.get('r',{});a=r.get('motion_research')
    if not a:return out
    line=f"■ 実績学習型展開（参考・単勝）保存{a['saved']}R／照合{a['settled']}R：新{a['candidate_hit']}／現行{a['baseline_hit']} 的中"
    return '\n'.join(out.splitlines()[:1]+[line]+out.splitlines()[1:])


# KeibaAI master daily report v1
_master_original_collect=collect
def collect(state,races,day):
    result=_master_original_collect(state,races,day)
    try:
        from keiba_master_accuracy import evaluate
        from datetime import date,timedelta
        _,_,a=evaluate(state.get('master_accuracy_v1',{}).get('records',{}),state,(date.fromisoformat(day)+timedelta(days=1)).isoformat())
        result['master_accuracy']=a
    except Exception as exc:print('Master daily report fallback:',type(exc).__name__)
    return result
_master_original_format=format_report
def format_report(result):
    s=_master_original_format(result);a=result.get('master_accuracy',{}).get('grades',{})
    if a:
        s+='\n■ 精度特化モデル・A/S累計（発走前保存のみ）'
        for k,label in [('win','単勝'),('place','複勝'),('pair','馬連'),('exacta','馬単'),('wide','ワイド'),('trio','三連複'),('trifecta','三連単')]:
            if k in a:
                s+='\n'+label+' '+ ' / '.join(g+' '+str(a[k][g]['n'])+'R '+(f"{a[k][g]['rate']:.1%}" if a[k][g]['rate'] is not None else '未照合') for g in ('A','S'))
    return s

if __name__=="__main__":
    main()
