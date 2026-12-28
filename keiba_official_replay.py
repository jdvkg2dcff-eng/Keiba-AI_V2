"""Chronological retrospective validation, kept separate from saved live forecasts."""
import hashlib, inspect, math, time
from collections import defaultdict
from datetime import datetime,timedelta

VERSION='official-replay-v1'
LIMIT=96
DAYS=90
TRIALS=20000
SECONDS=45
VIDEO=('paddock','warmup')
def merge(races,now):
    """Do not load supplemental/manual/video feeds. Existing official features stay."""
    for r in races:
        for field in ('observation_status','vision_scoring_status'):
            r.pop(field,None)
        for h in r.get('horses',[]):
            for container in ('condition','observations','unscored_observations','feature_provenance','vision_scores'):
                obj=h.get(container)
                if isinstance(obj,dict):
                    for f in VIDEO:obj.pop(f,None)
    print('Video observations disabled; official data retained.',flush=True)

def run(state, history, now, build, enhance, simulate):
    from update import key,rank
    clock=time.monotonic()
    # New model/source revisions get separate buckets; never rewrite existing records.
    fingerprint=hashlib.sha256((VERSION+''.join(inspect.getsource(f) for f in (build,enhance,simulate))).encode()).hexdigest()[:16]
    root=state.setdefault('official_replay_v1',{})
    bucket=root.setdefault(fingerprint,{})
    records=bucket.setdefault('records',{})
    attempts=bucket.setdefault('attempted_dates',{})
    byday=defaultdict(dict); meta=defaultdict(dict)
    for hs,rs in history:
        for h in hs:
            k=key(h); ident=(k,int(h['馬番']))
            prev=byday[k[0]].get(ident)
            if prev is None or rank(h):byday[k[0]][ident]=h
        for m in rs:
            k=key(m)
            meta[k[0]][k]=m
    today=now.strftime('%Y%m%d')
    earliest=(now-timedelta(days=DAYS)).strftime('%Y%m%d')
    days=sorted(d for d in meta if earliest<=d<today)
    all_days=sorted(d for d in byday if d<today)
    def race_id(k):return f'{k[0][:4]}-{k[0][4:6]}-{k[0][6:]}|{k[1]}|{k[2]}'
    pending={}; excluded=0; missing_history=0; total=0; ready=0
    for d in days:
        groups=defaultdict(list)
        for (k,no),h in byday[d].items():groups[k].append(h)
        for k,m in sorted(meta[d].items()):
            if '帯広' in k[1] or 'ばんえい' in k[1]:continue
            rows=groups[k]; active=[h for h in rows if rank(h)]
            ranks=[rank(h) for h in active]
            # Exclude ties, incomplete results, disqualified/fall/non-finish (unless explicit scratch).
            if len(active)<3 or sorted(ranks)!=list(range(1,len(active)+1)) or any(not rank(h) and not any(x in str(h.get('着順','')) for x in ('取消','除外')) for h in rows):
                excluded+=1;continue
            total+=1
            if not any(x<d for x in all_days):missing_history+=1;continue
            rid=race_id(k);ready+=1
            if rid not in records:pending.setdefault(d,[]).append((k,m,active))
    added=0; processed_days=0; failed=0
    # Recent dates first, resume on next run, leave room for daily publishing.
    for d in sorted(pending,key=lambda d:(attempts.get(d,0),-int(d))):
        if added>=LIMIT or time.monotonic()-clock>=SECONDS or processed_days>=2:break
        processed_days+=1
        attempts[d]=attempts.get(d,0)+1
        chosen=sorted(pending[d],key=lambda x:bucket.get('deferred',{}).get(race_id(x[0]),0))[:LIMIT-added]
        prior=[(list(byday[x].values()),list(meta[x].values())) for x in all_days if x<d and x in meta]
        if not prior:continue
        # Whitelist only known race-entry data; do not expose target-day outcome,
        # end-of-day aggregates, final odds, weights, timings or corner passages.
        hcols=('競走年月日','競馬場','レース番号','馬番','枠番','馬名','生年月日','父馬名','母馬名','騎手名','調教師所属','調教師名','性別','年齢','負担重量')
        mcols=('競走年月日','競馬場','レース番号','レース名','距離','馬場','発走時刻','頭数','芝ダート区分','条件','1着賞金(円)')
        hs=[];rs=[];answers={}
        for k,m,active in chosen:
            rs.append({x:m.get(x,'') for x in mcols})
            for h in active:
                z={x:h.get(x,'') for x in hcols};z.update({'着順':'','タイム':'','馬体重':'','馬体重増減':''});hs.append(z)
            answers[race_id(k)]=[str(h['馬番']) for h in sorted(active,key=rank)]
        replay_now=datetime.strptime(d,'%Y%m%d').replace(tzinfo=now.tzinfo)+timedelta(days=1)
        try:
            races=build((hs,rs),prior,replay_now)
            enhance(races,(hs,rs),prior,replay_now)
        except Exception as e:
            print('Historical batch deferred:',type(e).__name__,flush=True);failed+=len(chosen);continue
        for r in races:
            if time.monotonic()-clock>=SECONDS or added>=LIMIT:break
            rid=f"{r['date']}|{r['venue']}|{r['race']}"
            truth=answers.get(rid)
            if not truth or rid in records:continue
            # Do not validate pure neutral assumptions when historical runners are missing.
            if sum(bool(h.get('details',{}).get('priorRuns') or 'recent' in h.get('ratings',{})) for h in r['horses'])<math.ceil(len(r['horses'])/2):
                missing_history+=1;deferred=bucket.setdefault('deferred',{});deferred[rid]=deferred.get(rid,0)+1;continue
            for h in r['horses']:
                h.get('ratings',{}).pop('bias',None)
                for f in VIDEO:h.get('condition',{}).pop(f,None)
            try:
                seed=int.from_bytes(hashlib.sha256(rid.encode()).digest()[:4],'big')
                f=simulate(r,1.,TRIALS,seed)
                if not f:continue
                p=f['win'];winner=truth[0]
                if set(p)!=set(truth):continue
                pair=frozenset(truth[:2]);wide=frozenset(truth[:3])
                # Top simulated probability one ticket each; threshold-qualified wide is tracked separately.
                picks={}
                wp=max(p,key=p.get);picks['win']={'p':p[wp],'hit':wp==winner}
                for kind,target in [('pair',pair),('wide',wide)]:
                    choices=f.get(kind,[])
                    if choices:
                        best=max(choices,key=lambda x:x['p']);nums=frozenset(str(best['pair']).split('-'))
                        picks[kind]={'p':best['p'],'hit':len(nums)==2 and nums<=target}
                records[rid]={'brier':sum((v-(no==winner))**2 for no,v in p.items()),'uniform_brier':1-1/len(p),'logloss':-math.log(max(1e-9,p[winner])),'hit':wp==winner,'picks':picks}
                added+=1
            except (ValueError,TypeError,KeyError,ArithmeticError) as e:
                failed+=1;print('Historical race deferred:',rid,type(e).__name__,flush=True)
    def avg(xs):return sum(xs)/len(xs) if xs else None
    def stats(items):
        out={}
        for kind in ('win','pair','wide','wide70'):
            rows=[x['picks'][kind if kind!='wide70' else 'wide'] for x in items if (kind if kind!='wide70' else 'wide') in x.get('picks',{})]
            if kind=='wide70':rows=[x for x in rows if x['p']>=.7]
            out[kind]={'n':len(rows),'hits':sum(x['hit'] for x in rows),'rate':avg([int(x['hit']) for x in rows]),'mean_probability':avg([x['p'] for x in rows])}
        return out
    items=list(records.values()); venues=defaultdict(list)
    for rid,x in records.items():venues[rid.split('|')[1]].append(x)
    current_done=sum(race_id(k) in records for d in days for k in meta[d])
    out={'version':VERSION,'model':fingerprint,'n':len(items),'added':added,'available':ready,'remaining':max(0,ready-current_done),'excluded':excluded,'history_missing_or_deferred':missing_history,'errors':failed,'trials':TRIALS,'cap':LIMIT,'days':len({k.split('|')[0] for k in records}),'brier':avg([x['brier'] for x in items]),'uniform_brier':avg([x['uniform_brier'] for x in items]),'top1':avg([int(x['hit']) for x in items]),'tickets':stats(items),'venues':{v:stats(x) for v,x in sorted(venues.items())},'note':'過去90日・発走前に保存した予測ではない参考再構成。前日以前の履歴のみ、確定出走馬・当日馬場使用、当日馬体重・結果・オッズ不使用。A/S実測信頼度や実績学習には混ぜない。'}
    print('Historical validation:',added,'new /',len(items),'saved /',out['remaining'],'remaining',flush=True)
    return out
