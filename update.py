"""NAR ZIP -> existing KeibaAI 4.2 JSON. No current-race results used as features."""
import argparse,csv,io,json,os,re,urllib.request,urllib.parse,zipfile,time
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from collections import defaultdict
URL='https://www.keiba.go.jp/KeibaWeb/DataDownload/RaceDataDownload'
TZ=ZoneInfo('Asia/Tokyo')
def fetch(params):
    req=urllib.request.Request(URL+'?'+urllib.parse.urlencode(params),headers={'User-Agent':'KeibaAI data importer'})
    with urllib.request.urlopen(req,timeout=120) as r: data=r.read(100_000_001)
    if len(data)>100_000_000 or not zipfile.is_zipfile(io.BytesIO(data)): raise ValueError('Official ZIP unavailable')
    return data
def read(data):
    h=[]; r=[]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(i.file_size for i in z.infolist())>500_000_000: raise ValueError('ZIP too large')
        for n in z.namelist():
            if not n.lower().endswith(('horselist.csv','racelist.csv')): continue
            b=z.read(n)
            try: s=b.decode('utf-8-sig')
            except UnicodeDecodeError: s=b.decode('cp932')
            rows=list(csv.DictReader(io.StringIO(s)))
            (h if n.lower().endswith('horselist.csv') else r).extend(rows)
    if not h or not r: raise ValueError('Missing horse or race CSV')
    return h,r
def key(x): return (x['競走年月日'],x['競馬場'],int(x['レース番号']))
def identity(x): return (x['馬名'],x['生年月日'],x.get('父馬名',''),x.get('母馬名',''))
def num(x):
    try: return float(x)
    except (ValueError,TypeError): return None
def rank(x):
    s=x.get('着順',''); return int(s) if s.isdigit() and int(s)>0 else None
def rate(x):
    if not re.fullmatch(r'\d+-\d+-\d+-\d+',x or ''): return None
    a,b,c,d=map(int,x.split('-')); n=a+b+c+d
    return round(100*(a+.6*b+.3*c+2.5)/(n+5),2) if n else None
def mean(xs): return round(sum(xs)/len(xs),2) if xs else None
def build(current,history,now):
    hs,rs=current; meta={key(r):r for r in rs}; hist=defaultdict(list); jockey=defaultdict(list); seen=set()
    for hh,rr in history:
        mm={key(r):r for r in rr}
        for h in hh:
            k=key(h); ident=(k,h['馬番']); p=rank(h)
            if ident in seen or not p or k not in mm: continue
            seen.add(ident); m=mm[k]; n=num(m.get('頭数'))
            if not n or n<=1 or p>n: continue
            item=(k[0],h,m,100*(n-p)/(n-1)); hist[identity(h)].append(item); jockey[h.get('騎手名','')].append(item)
    for a in list(hist.values())+list(jockey.values()): a.sort(key=lambda x:x[0],reverse=True)
    groups={}
    for h in hs:
        k=key(h); d,v,r=k
        if '帯広' in v or 'ばんえい' in v: continue
        m=meta[k]; date=datetime.strptime(d,'%Y%m%d').date().isoformat(); t=m.get('発走時刻','').replace(':','').zfill(4)
        try: start=datetime.fromisoformat(date+'T'+t[:2]+':'+t[2:]).replace(tzinfo=TZ)
        except ValueError: start=None
        completed=any(str(h.get(c) or '').strip() and not re.fullmatch(r'0+(?:[.]0+)?', str(h.get(c) or '').strip()) for c in ('着順','タイム')) and not re.search('取消|除外',h.get('着順',''))
        g=groups.setdefault(k,dict(date=date,venue=v,race=r,name=m.get('レース名'),distance=m.get('距離'),going=m.get('馬場'),time=m.get('発走時刻'),source='NAR公式ZIP・自動取得／暫定モデル',updated_at=now.isoformat(),horses=[],completed=bool(start is None or start<=now)))
        g['completed'] |= completed
        past=[x for x in hist[identity(h)] if x[0]<d]; recent=past[:5]; ratings={}; condition={}
        if recent:
            ratings['recent']=round(sum(x[3]*(5-i) for i,x in enumerate(recent))/sum(5-i for i in range(len(recent))),2)
        for field,match in [('distance',lambda x:x[2].get('距離')==m.get('距離')),('going',lambda x:x[2].get('馬場')==m.get('馬場'))]:
            val=mean([x[3] for x in past if match(x)][:20]);
            if val is not None: ratings[field]=val
        js=[x[3] for x in jockey[h.get('騎手名','')] if x[0]<d][:100]
        if js: ratings['jockey']=mean(js)
        if start and start>now and not completed:
            for field,col in [('distance','うち当距離成績'),('jockey','騎手成績')]:
                val=rate(h.get(col));
                if field not in ratings and val is not None: ratings[field]=val
        bw=num(h.get('馬体重')); good=[num(x[1].get('馬体重')) for x in recent if rank(x[1])<=3]; good=[x for x in good if x and x>0]
        if bw and bw>0 and good:
            avg=sum(good)/len(good); condition['body']=round(max(0,min(100,80-500*abs(bw-avg)/avg)),2)
        rest=(datetime.strptime(d,'%Y%m%d')-datetime.strptime(recent[0][0],'%Y%m%d')).days if recent else None
        g['horses'].append(dict(no=int(h['馬番']),name=h['馬名'],ratings=ratings,condition=condition,cancelled=bool(re.search('取消|除外',h.get('着順',''))),details=dict(weight=bw,change=num(h.get('馬体重増減')),rest=rest,priorRuns=len(recent))))
    return [g for g in groups.values() if len(g['horses'])>=3]

# KeibaAI verified daily download retry v1
def fetch_daily_verified(now):
    import time
    import urllib.error
    import zipfile
    from datetime import datetime, timezone
    from email.utils import parsedate_to_datetime
    wanted=now.strftime('%Y%m%d')
    for attempt in range(3):
        try:
            raw=fetch({'type':'daily'})
            _, races=read(raw)
            dates={x['競走年月日'] for x in races}
            if dates!={wanted}:
                raise ValueError('Daily ZIP date mismatch')
            print('Daily ZIP verified:',wanted,flush=True)
            return raw
        except urllib.error.HTTPError as e:
            if e.code not in (408,429,500,502,503,504) or attempt==2:
                raise
            delay=max(30*(attempt+1),60 if e.code==429 else 0)
            ra=e.headers.get('Retry-After') if e.headers else None
            if ra:
                try:
                    wait=float(ra) if ra.isdigit() else (parsedate_to_datetime(ra)-datetime.now(timezone.utc)).total_seconds()
                    delay=max(delay,wait)
                except (ValueError,TypeError,OverflowError):
                    pass
            if delay>120:
                raise RuntimeError('Source requests a longer backoff; retry on a later workflow') from None
            print('Daily ZIP retry:',e.code,'after',round(delay),'seconds',flush=True)
        except (urllib.error.URLError,TimeoutError,ConnectionError,ValueError,zipfile.BadZipFile) as e:
            if attempt==2:
                raise
            delay=30*(attempt+1)
            print('Daily ZIP retry:',type(e).__name__,'after',delay,'seconds',flush=True)
        time.sleep(delay)
    raise RuntimeError('Daily download unavailable')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--daily-zip'); p.add_argument('--history-zip',action='append',default=[]); p.add_argument('--history-dir',default='.race-cache'); p.add_argument('--months',type=int,default=12); p.add_argument('--out',default='data/races.json'); p.add_argument('--state',default='.phase6-state/ledger.json'); a=p.parse_args(); now=datetime.now(TZ)
    if not a.daily_zip and os.getenv('NAR_USE_AUTHORIZED')!='yes': raise SystemExit('Set NAR_USE_AUTHORIZED=yes only after confirming automated access and intended data use are permitted.')
    raw_daily=Path(a.daily_zip).read_bytes() if a.daily_zip else fetch_daily_verified(now); current=read(raw_daily); dates={x['競走年月日'] for x in current[1]}
    if not a.daily_zip and dates!={now.strftime('%Y%m%d')}: raise ValueError('Daily ZIP date mismatch')
    history=[read(Path(x).read_bytes()) for x in a.history_zip]
    if not a.daily_zip:
        cache=Path(a.history_dir); cache.mkdir(parents=True,exist_ok=True); month=now.replace(day=1)
        downloads=0
        for i in range(a.months):
            stamp=month.strftime('%Y%m'); path=cache/(stamp+('-'+now.strftime('%Y%m%d') if i==0 else '')+'.zip')
            if not path.exists():
                if downloads>=2:
                    month=(month-timedelta(days=1)).replace(day=1); continue
                downloads+=1
                try:
                    print('Fetching history',stamp,flush=True); time.sleep(125); raw=fetch({'type':'monthly','k_year':month.year,'k_month':month.month}); read(raw); path.write_bytes(raw)
                except (OSError, ValueError, zipfile.BadZipFile) as e:
                    print('History unavailable',stamp,type(e).__name__,flush=True); month=(month-timedelta(days=1)).replace(day=1); continue
            history.append(read(path.read_bytes())); print('History loaded',stamp,flush=True); month=(month-timedelta(days=1)).replace(day=1)
    data=build(current,history+[current],now)
    if not data: raise ValueError('No races; existing output preserved')
    from auto_preview import prefetch_official_odds, official_odds_status
    # Refresh the existing shared cache BEFORE the production forecast.
    if not a.daily_zip:
        prefetch_official_odds(data,a.state,datetime.now(TZ))
    from phase6 import process
    summary=process(data,current,history+[current],now,raw_daily,a.history_dir,a.state)
    try:
        summary['official_odds']=official_odds_status(data,a.state,datetime.now(TZ))
        print('OFFICIAL ODDS:',json.dumps(summary['official_odds'],ensure_ascii=False),flush=True)
    except Exception as exc:
        print('OFFICIAL ODDS status warning:',type(exc).__name__,flush=True)
    try:
        from keiba_prediction_risk import run as prediction_risk
        summary['prediction_risk']=prediction_risk(data,current,history+[current],a.state)
        print('PREDICTION RISK:',summary['prediction_risk']['counts'],flush=True)
    except Exception as exc:
        for r in data:r.pop('prediction_risk',None)
        summary['prediction_risk']={'error':type(exc).__name__}
        print('PREDICTION RISK unavailable:',type(exc).__name__,flush=True)
    path=Path(a.out);  path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8'); temp.replace(path)
    path.with_name('stats.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(len(data),'races;',sum(len(g['horses']) for g in data),'runners;',sum(bool(h['ratings']) for g in data for h in g['horses']),'with ratings')
if __name__=='__main__': main()
