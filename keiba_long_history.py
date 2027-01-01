"""Offline chronological class-history audit. No live prediction or ledger writes."""
import argparse, collections, datetime as dt, hashlib, json, math, os, re, time, zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

WINDOWS = {'1年':12, '3年':36, '5年':60, '全期間・新しい情報重視':None}
START = '199801'
def today(): return dt.datetime.now(ZoneInfo('Asia/Tokyo')).date()
def months(end):
    y,m=1998,1
    while f'{y:04d}{m:02d}' < end:
        yield f'{y:04d}{m:02d}'
        y,m=(y+1,1) if m==12 else (y,m+1)
def mi(s): return int(s[:4])*12+int(s[4:6])-1
def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_bytes(data); tmp.replace(path)
def read_month(raw, stamp):
    from update import read
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[Path(n).name.lower() for n in z.namelist()]
        if names.count(stamp+'_horselist.csv')!=1 or names.count(stamp+'_racelist.csv')!=1:
            raise ValueError('not a monthly race ZIP for specified month')
    hh,rr=read(raw)
    required={'競走年月日','競馬場','レース番号'}
    for rows,fields in ((hh,required|{'馬番','着順','馬名','生年月日'}),(rr,required|{'頭数','レース名'})):
        if not rows or not fields<=rows[0].keys(): raise ValueError('unsupported CSV schema')
        if any(not re.fullmatch(r'\d{8}',str(x.get('競走年月日',''))) for x in rows):
            raise ValueError('unsupported date format')
    h=[x for x in hh if x['競走年月日'].startswith(stamp)]
    r=[x for x in rr if x['競走年月日'].startswith(stamp)]
    if not h or not r: raise ValueError('no matching month')
    return h,r
def ingest(path, raw, stamp):
    if path.exists(): return False
    h,r=read_month(raw,stamp)
    if not any(str(x.get('着順','')).strip()=='1' for x in h): raise ValueError('no completed winners')
    atomic(path,raw)
    return True
def import_existing(root, sources, end):
    for source in sources:
        if not source.exists(): continue
        for p in sorted(source.glob('*.zip')):
            # Closed monthly race files only; never confuse daily or odds ZIPs.
            m=re.fullmatch(r'(\d{6})(?:_\d+_race)?\.zip',p.name,re.I)
            if not m or not START<=m[1]<end or not 1<=int(m[1][4:])<=12: continue
            dest=root/'raw'/(m[1]+'.zip')
            if dest.exists(): continue
            try:
                if p.stat().st_size>100_000_000: raise ValueError('ZIP too large')
                if ingest(dest,p.read_bytes(),m[1]):print('Imported',m[1],flush=True)
            except Exception as e: print('Skipped',p.name,type(e).__name__,str(e)[:120],flush=True)
def fetch_one(root, end):
    if os.getenv('NAR_USE_AUTHORIZED')!='yes' or os.getenv('KEIBA_ARCHIVE_AUTO')!='yes':
        print('Automatic archive download OFF; existing local files only');return
    from update import fetch
    ledger=root/'attempt.json'; day=today().isoformat()
    state=json.loads(ledger.read_text()) if ledger.exists() else {}
    if state.get('day')==day: print('Already attempted today');return
    misses=state.get('misses',{})
    target=next((m for m in reversed(list(months(end))) if not (root/'raw'/(m+'.zip')).exists() and (m not in misses or (dt.date.fromisoformat(day)-dt.date.fromisoformat(misses[m])).days>=30)),None)
    if target is None:return
    # Persist attempt before request. No retry in same day; no auth bypass.
    atomic(ledger,json.dumps({'day':day,'misses':misses}).encode())
    try:
        time.sleep(125)
        raw=fetch({'type':'monthly','k_year':int(target[:4]),'k_month':int(target[4:])})
        ingest(root/'raw'/(target+'.zip'),raw,target)
        misses.pop(target,None); print('Downloaded archive',target,flush=True)
    except Exception as e:
        misses[target]=day; print('Unavailable archive',target,type(e).__name__,str(e)[:120],flush=True)
    atomic(ledger,json.dumps({'day':day,'misses':misses}).encode())

class Model:
    def __init__(self): self.stats=collections.defaultdict(dict);self.memo={}
    def learn(self,p,t,month,c):
        b=c.baseline(p,t); k=c.transition(p,t)
        if k is None or b is None:return
        for key in (k,c.pool_key(k)):
            if key is None:continue
            d=self.stats[key];n,s=d.get(month,(0,0.));d[month]=(n+1,s+max(-35,min(35,t['y']-b)))
    def estimate(self,key,month,window,pool=False):
        if key is None:return None
        k=(key,window,pool)
        if k in self.memo:return self.memo[k]
        n=0; s=0.; effective=0.
        for m,(cnt,total) in self.stats.get(key,{}).items():
            age=month-m
            if age<0 or (window is not None and age>=window):continue
            w=1. if window is not None else 2**(-age/36)
            n+=cnt; effective+=cnt*w;s+=total*w
        val=max(-20,min(20,s/(effective+(50 if pool else 30)))) if n>=(40 if pool else 20) and effective>=(40 if pool else 20) else None
        self.memo[k]=val;return val
    def predict(self,p,t,month,window,c):
        k=c.transition(p,t)
        v=self.estimate(k,month,window)
        return v if v is not None else self.estimate(c.pool_key(k) if k else None,month,window,True)

def audit(root, cutoff):
    import class_groups as c
    model=Model(); past=collections.defaultdict(lambda:collections.deque(maxlen=5))
    end=cutoff.strftime('%Y%m'); files=sorted((root/'raw').glob('*.zip'))
    results=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0.,0.]))
    coverage=collections.defaultdict(int); counts=collections.Counter(); valid=[]; skipped={}; holdout=cutoff-dt.timedelta(days=60)
    for path in files:
        stamp=path.stem
        if not re.fullmatch(r'\d{6}',stamp) or stamp>=end:continue
        try: days=c.records([read_month(path.read_bytes(),stamp)])
        except Exception as e: skipped[stamp]=type(e).__name__;continue
        if not days: skipped[stamp]='no usable class races';continue
        valid.append(stamp)
        for day,races in sorted(days.items()):
            if day>=cutoff.strftime('%Y%m%d'):continue
            d=dt.datetime.strptime(day,'%Y%m%d').date(); month=mi(day)
            stage=[];model.memo.clear()
            for race in races:
                if '帯広' in race[0]['venue'] or 'ばんえい' in race[0]['venue']:continue
                base=[]; scores={k:[] for k in WINDOWS}; changed={k:False for k in WINDOWS}
                for t in race:
                    ps=list(past.get(t['ident'],())) if t['ident'] else []
                    # Current race result not used until all predictions on its date have finished.
                    old=[(p,c.baseline(p,t)) for p in ps];old=[(p,b) for p,b in old if b is not None]
                    b=sum(x[1] for x in old)/len(old) if old else 50.
                    recent=sum(p['y'] for p in ps)/len(ps) if ps else 50.
                    base.append(.35*b+.65*recent)
                    for name,window in WINDOWS.items():
                        vals=[]
                        for p,x in old:
                            delta=model.predict(p,t,month,window,c)
                            if delta is not None:changed[name]=True
                            vals.append(c.clip(x+(delta or 0.)))
                        scores[name].append(.35*(sum(vals)/len(vals) if vals else b)+.65*recent)
                    if t['ident']:stage.append((t,ps[-1] if ps else None))
                venue=race[0]['venue'];counts[venue]+=1
                if d>=holdout and any(changed.values()):
                    w=next(i for i,t in enumerate(race) if t['rank']==1)
                    for group in ('全場',venue):
                        coverage[group]+=1
                        for name,vec in [('基本',base),*scores.items()]:
                            a=results[group][name]
                            for j,x in enumerate(c.metrics(vec,w)):a[j]+=x
                # All candidates evaluated on exact same races incl. fallback.
            for t,p in stage:
                if p:model.learn(p,t,month,c)
                past[t['ident']].append(t)
        print('Audited',stamp,flush=True)
    out={}
    available=set(valid); end_idx=mi(end)
    complete={k: all(m in available for m in months(end) if span is None or end_idx-mi(m)<=span+2)
              for k,span in WINDOWS.items()}
    for venue,n in coverage.items():
        vals={k:{'top1':round(v[0]/n,6),'logloss':round(v[1]/n,6),'brier':round(v[2]/n,6)} for k,v in results[venue].items()}
        b=vals['基本']; candidates=[k for k,v in vals.items() if k!='基本' and complete[k] and n>=60 and v['logloss']<b['logloss']-.005 and v['brier']<=b['brier'] and v['top1']>=b['top1']]
        out[venue]={'races':n,'metrics':vals,'shadow_candidates':candidates,'status':'WAIT' if n<60 else 'SHADOW_ONLY'}
    wanted=list(months(end));missing=[m for m in wanted if m not in valid]
    return {'cutoff':cutoff.isoformat(),'evaluation_from':holdout.isoformat(),'months_loaded':len(valid),'months_expected':len(wanted),'months_missing':missing,'usable_months':valid,'skipped':skipped,'class_races':dict(counts),'window_coverage_complete':complete,'comparison':out,'note':'過去結果の時系列再現。実運用のA/S・ケリー検証とは別。未取得期間あり得る。自動採用なし。'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=Path('.keiba-history'));p.add_argument('--source',type=Path,action='append',default=[]);p.add_argument('--fetch-one',action='store_true');p.add_argument('--cutoff',type=dt.date.fromisoformat);a=p.parse_args()
    cutoff=a.cutoff or today().replace(day=1)
    if cutoff>today().replace(day=1) or cutoff.day!=1:raise ValueError('cutoff must be closed month boundary')
    root=a.archive;root.mkdir(parents=True,exist_ok=True);end=cutoff.strftime('%Y%m')
    import_existing(root,[Path('.race-cache'),*a.source],end)
    if a.fetch_one:fetch_one(root,end)
    result=audit(root,cutoff);atomic(root/'report.json',json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False).encode())
    summary=f"## 長期履歴・クラス検証（参考）\n取得・解析月数 {result['months_loaded']}/{result['months_expected']} ｜ 未確認月数 {len(result['months_missing'])}\n\n"
    summary+='|競馬場|比較レース数|基本|1年|3年|5年|全期間（減衰）|\n|---|---:|---:|---:|---:|---:|---:|\n'
    for v,r in sorted(result['comparison'].items()):
        summary+='|'+v+'|'+str(r['races'])+'|'+'|'.join(f"{r['metrics'][k]['top1']:.1%}" for k in ('基本',*WINDOWS))+'|\n'
    summary+='\n過去結果の再現検証（単勝最上位）。本番採用・利益保証なし。詳細指標と欠損月は report.json。\n'
    print(summary)
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf-8') as f:f.write(summary)
if __name__=='__main__':main()
