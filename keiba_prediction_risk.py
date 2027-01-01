"""Read-only prediction risk diagnostics, not evidence of racing misconduct.
No wager actions, forecast changes, or additional network requests.
"""
import json, math, os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unicodedata import normalize

JST=timezone(timedelta(hours=9))
VERSION='prediction-risk-v1'
def num(x):
    try:
        if isinstance(x,bool): return None
        x=float(x)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError,OverflowError): return None
def norm(x):return normalize('NFKC',str(x or '')).strip()
def stamp(x):
    try:
        t=datetime.fromisoformat(x)
        return t if t.tzinfo is not None else None
    except (TypeError,ValueError):return None
def rid(r):return f"{r['date']}|{r['venue']}|{int(r['race'])}"
def active(r):return {str(int(h['no'])) for h in r['horses'] if not h.get('cancelled')}
def start(r):
    t=norm(r.get('time')).replace(':','').zfill(4)
    return stamp(r['date']+'T'+t[:2]+':'+t[2:]+'+09:00') if len(t)==4 and t.isdigit() else None
def read(path,default):
    try:
        x=json.loads(path.read_text(encoding='utf8'))
        return x if isinstance(x,dict) else default
    except (OSError,ValueError):return default
def save(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8');os.replace(tmp,path)
def probability(p,ids):
    if not isinstance(p,dict) or set(p)!=ids:return None
    q={n:num(v) for n,v in p.items()}
    if any(v is None or not 0<=v<=1 for v in q.values()) or abs(sum(q.values())-1)>.01:return None
    return q
def market(cache,key,ids,now,st):
    if cache.get('day')!=now.astimezone(JST).date().isoformat():return None
    ts=num(cache.get('fetched'));attempt=num(cache.get('attempt'))
    if ts is None or attempt is None or attempt>ts or not 0<=now.timestamp()-ts<=360 or not ts<st.timestamp():return None
    z=cache.get('rows',{}).get(key,{})
    if set(z)!=ids:return None
    o={n:num(v) for n,v in z.items()}
    if any(v is None or v<1 for v in o.values()):return None
    q={n:1/v for n,v in o.items()};total=sum(q.values())
    return {'at':ts,'p':{n:v/total for n,v in q.items()},'odds':o}
def ident(h,role):
    n=norm(h.get(role+'名'));a=norm(h.get(role+'所属'))
    return (n,a) if n not in ('','不明','未定','-') else None
def historical_pop(rows):
    # Result archive popularity is descriptive, never as-if pre-start odds.
    for col in ('単勝人気','人気','単勝人気順'):
        vs=[num(h.get(col)) for h in rows]
        if all(v is not None and v.is_integer() for v in vs) and sorted(vs)==list(range(1,len(rows)+1)):return vs
    for col in ('単勝オッズ','単勝倍率'):
        vs=[num(h.get(col)) for h in rows]
        if all(v is not None and v>=1 for v in vs) and len(set(vs))==len(vs):
            order={v:i+1 for i,v in enumerate(sorted(vs))}
            return [order[v] for v in vs]
    return None
def historical(history,day):
    from keiba_elite_ultra import group_source,rank
    # Recent 365 days only; the independent 29-year model is not rewritten or mistaken for raw results.
    cutoff=(datetime.strptime(day,'%Y%m%d')-timedelta(days=365)).strftime('%Y%m%d')
    groups=group_source(history,day)
    counts=defaultdict(lambda:[0,0,0]);jocks=defaultdict(lambda:[0,0,0,0.]);pairs=defaultdict(lambda:[0,0,0])
    dates=set();race_count=0
    for d,races in groups.items():
        if not cutoff<=d<day:continue
        for k,_,rows in races:
            ranks=[rank(h) for h in rows];n=len(rows);pop=historical_pop(rows);dates.add(d);race_count+=1
            if pop:
                i=pop.index(1)
                for v in (k[1],'全場'):
                    z=counts[v];z[0]+=1;z[1]+=ranks[i]==1;z[2]+=ranks[i]>(2 if n<=7 else 3)
            for i,h in enumerate(rows):
                j=ident(h,'騎手');tr=ident(h,'調教師')
                if j:
                    z=jocks[j];z[0]+=1;z[1]+=ranks[i]==1
                    if pop:z[2]+=1;z[3]+=(pop[i]-ranks[i])/(n-1)
                    if tr:
                        z=pairs[(j,tr)];z[0]+=1;z[1]+=ranks[i]==1;z[2]+=ranks[i]<=(2 if n<=7 else 3)
    return counts,jocks,pairs,{'races':race_count,'days':len(dates),'from':min(dates) if dates else None,'to':max(dates) if dates else None}
def metrics(ledger,day):
    # Frozen ELITE forecasts with independently recorded final runners and unique winner, prior dates only.
    stats=defaultdict(lambda:[0,0,0.,0.,0.])
    records=ledger.get('elite_pro_v2',{}).get('records',{})
    for key,e in records.items():
        try:
            if key[:10]>=day or not e.get('result'):continue
            at,st=stamp(e['at']),stamp(e['start'])
            if not at or not st or not at<st or st.astimezone(JST).date().isoformat()!=key[:10]:continue
            ids=set(map(str,e['active']));final=set(map(str,ledger['forecasts'][key]['final_active']))
            if ids!=final or len(ids)<3:continue
            q=probability(e.get('live_win'),ids);win=e['result']['win']
            if not q or len(win)!=1 or win[0] not in ids:continue
            top=max(sorted(ids),key=q.get);v=key.split('|')[1];model=e['model'];z=stats[(v,model,e.get('research_version'))]
            z[0]+=1;z[1]+=top==win[0];z[2]+=q[top];z[3]+=sum((p-(n==win[0]))**2 for n,p in q.items());z[4]+=-math.log(max(1e-12,q[win[0]]))
        except (KeyError,ValueError,TypeError,AttributeError):continue
    return stats
def detail(r,now,cache,old,counts,jocks,pairs,quality,raw):
    ids=active(r);st=start(r);key=rid(r);flags=[];gaps=[]
    result={'version':VERSION,'at':now.isoformat(),'start':st.isoformat() if st else None,'level':'未確認','flags':flags,'gaps':gaps}
    if r.get('completed') or not st or now>=st:return result,None
    if len(ids)<3:gaps.append('有効出走馬不足');return result,None
    e=r.get('elite',{});at=stamp(e.get('at'));q=probability(e.get('live_win'),ids) if at and timedelta(0)<=now-at<=timedelta(minutes=15) and at<st else None
    if not q:gaps.append('新しいELITE発走前予測なし')
    elif len(ids)>=5:
        top=sorted(q.values(),reverse=True)
        if top[0]<.25 and top[0]-top[1]<.05:flags.append({'code':'competitive','text':'ELITEの上位勝率が接近し、勝ち馬候補が分散'})
    cov=num(r.get('coverage'))
    if cov is None:gaps.append('能力データ充足率なし')
    elif cov<.75:flags.append({'code':'coverage','text':'能力データ充足率75%未満'})
    if q and e.get('low_coverage') and not any(x['code']=='coverage' for x in flags):flags.append({'code':'coverage','text':'ELITEの能力根拠不足'})
    m=market(cache,key,ids,now,st)
    if not m:gaps.append('新しい全頭単勝オッズなし')
    move=None;prev=old.get(key)
    if m:
        if prev and prev.get('at')==m['at']:prev=prev.get('previous')
        result['odds_at']=datetime.fromtimestamp(m['at'],JST).isoformat()
        if prev and set(prev.get('p',{}))==ids:
            dt=m['at']-prev.get('at',0)
            if 120<=dt<=1800:
                moves={n:m['p'][n]-prev['p'][n] for n in ids};size=max(abs(x) for x in moves.values())
                result['market_move']={'max_change':size,'minutes':round(dt/60,1)}
                if size>=.10:flags.append({'code':'movement','text':'単勝市場の正規化シェアが10ポイント以上変動'})
                move=True
        if not move:gaps.append('比較できる別時刻のオッズ不足')
        if q:
            tv=.5*sum(abs(q[n]-m['p'][n]) for n in ids);result['market_difference']=tv
            if tv>=.25:flags.append({'code':'market','text':'ELITE予測と単勝市場の確率分布の乖離が大きい'})
        pub=r.get('master_accuracy',{});pwin=pub.get('published',{}).get('win',{});pat=stamp(pub.get('at'))
        if pat and timedelta(0)<=now-pat<=timedelta(minutes=15) and pat<st and set(map(str,pub.get('active',[])))==ids and str(pwin.get('choice')) in ids:
            n=str(pwin['choice']);p=num(pwin.get('p'))
            if p is not None and 0<=p<=1:
                result['master_market_gap']=p-m['p'][n]
                if abs(p-m['p'][n])>=.25 and not any(x['code']=='market' for x in flags):flags.append({'code':'market','text':'MASTER本命の推定勝率と市場シェアに25ポイント以上の差'})
    z=counts.get(r['venue'])
    if z and z[0]>=30:result['favorite_history']={'n':z[0],'win_rate':z[1]/z[0],'outside_place_rate':z[2]/z[0]}
    else:gaps.append('当地の過去確定人気データ不足')
    z=quality.get((r['venue'],e.get('model'),e.get('research_version'))) if q else None
    if z and z[0]>=30:
        result['venue_accuracy']={'n':z[0],'hit_rate':z[1]/z[0],'mean_top_p':z[2]/z[0],'brier':z[3]/z[0],'logloss':z[4]/z[0]}
        if (z[2]-z[1])/z[0]>=.15:flags.append({'code':'calibration','text':'当地の同ELITEモデルで過去の本命勝率が推定より15ポイント以上低い'})
    else:gaps.append('当地の同モデル発走前予測の照合30件未満')
    riders=[]
    for no in sorted(ids,key=int):
        h=raw.get((key,no),{});j=ident(h,'騎手');tr=ident(h,'調教師')
        a=jocks.get(j);b=pairs.get((j,tr))
        if a and a[0]>=30 or b and b[0]>=20:
            riders.append({'no':no,'jockey_n':a[0] if a else 0,'jockey_win':a[1]/a[0] if a and a[0]>=30 else None,
                           'popularity_n':a[2] if a else 0,'popularity_residual':a[3]/a[2] if a and a[2]>=30 else None,
                           'pair_n':b[0] if b else 0,'pair_win':b[1]/b[0] if b and b[0]>=20 else None,'pair_place':b[2]/b[0] if b and b[0]>=20 else None})
    result['rider_history']=riders
    if not riders:gaps.append('騎手・調教師ペアの過去照合不足')
    # Observed large deviations are heuristic alerts, not a validated probability or allegation.
    result['level']='強注意' if len(flags)>=2 else '注意' if flags else '未確認' if gaps else '警告なし'
    return result,m
def retrospective(r,ledger):
    try:
        key=rid(r);e=ledger['elite_pro_v2']['records'][key]
        ids=set(map(str,e['active']));f=ledger['forecasts'][key]
        if set(map(str,f['final_active']))!=ids:return None
        at,st=stamp(e['at']),stamp(e['start'])
        if not at or not st or not at<st or st.astimezone(JST).date().isoformat()!=key[:10]:return None
        q=probability(e.get('live_win'),ids);wins=e['result']['win']
        if not q or len(wins)!=1 or wins[0] not in ids:return None
        winner=wins[0];top=max(sorted(ids),key=q.get)
        return {'winner_probability':q[winner],'top_probability':q[top],'top_hit':top==winner,
                'unexpected':q[winner]<.05,'at':e['at'],'model':e['model']}
    except (KeyError,ValueError,TypeError,AttributeError):return None

def run(races,current,history,state_path,now=None):
    now=now or datetime.now(JST);day=now.astimezone(JST).date().isoformat();p=Path(state_path);statefile=p.parent/'prediction-risk-v1.json'
    state=read(statefile,{});old=state.get('snapshots',{}) if state.get('day')==day else {}
    counts,jocks,pairs,meta=historical(history,day.replace('-',''))
    ledger=read(p,{});quality=metrics(ledger,day)
    raw={}
    for h in current[0]:
        try:
            d=h['競走年月日'];key=f"{d[:4]}-{d[4:6]}-{d[6:]}|{h['競馬場']}|{int(h['レース番号'])}";raw[(key,str(int(h['馬番'])))]=h
        except (KeyError,TypeError,ValueError):continue
    cache=read(p.parent/'preview-odds-cache.json',{}) if os.getenv('NAR_USE_AUTHORIZED')=='yes' else {}
    totals={k:0 for k in ('強注意','注意','未確認','警告なし')};alerts=[];snapshots=dict(old)
    for r in races:
        if r.get('date')!=day:continue
        if r.get('completed'):
            review=retrospective(r,ledger)
            if review:r['prediction_risk_review']=review
            continue
        st=start(r)
        if st and now>=st:continue
        entry,m=detail(r,now,cache,old,counts,jocks,pairs,quality,raw)
        r['prediction_risk']=entry;totals[entry['level']]+=1
        if entry['level'] in ('注意','強注意','未確認'):
            alerts.append({'venue':r['venue'],'race':r['race'],'start':entry['start'],'level':entry['level'],'flags':entry['flags'],'gaps':entry['gaps']})
        if m and (not old.get(rid(r)) or m['at']>old[rid(r)]['at']):
            # Keep previous distinct snapshot available on repeated executions with same retrieval timestamp.
            current_m=m
            if old.get(rid(r)):current_m={**m,'previous':{k:v for k,v in old[rid(r)].items() if k!='previous'}}
            snapshots[rid(r)]=current_m
    save(statefile,{'version':VERSION,'day':day,'snapshots':snapshots})
    return {'version':VERSION,'day':day,'at':now.isoformat(),'history':meta,'counts':totals,'alerts':alerts}
