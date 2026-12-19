"""Offline race-feature validation for KeibaAI. No network, betting, or deployment.

Run in repository checkout with authorized cached NAR ZIPs:
  python KeibaAI_venue_validation.py --history-dir .race-cache --days 14
This compares a fixed baseline against a shadow candidate, not live forecasts.
"""
import argparse, csv, io, json, math, re, zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean
from datetime import datetime

WEIGHTS=dict(recent=25,sp=10,klass=10,time=8,distance=10,jockey=8,pace=8,going=9,bias=5,gate=4,weight=3)
FEATURES=('pace','jockey','klass','bias','distance','going')
def num(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError): return None
def text(x): return str(x or '').strip()
def key(r): return (text(r.get('競走年月日')),text(r.get('競馬場')),int(r['レース番号']))
def identity(h): return tuple(text(h.get(k)) for k in ('馬名','生年月日','父馬名','母馬名'))
def read_paths(paths):
    horses={}; races={}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                name=i.filename.lower()
                if not name.endswith(('horselist.csv','racelist.csv')): continue
                if i.file_size>200_000_000: raise ValueError('CSV too large')
                b=z.read(i)
                try:s=b.decode('utf-8-sig')
                except UnicodeDecodeError:s=b.decode('cp932')
                for row in csv.DictReader(io.StringIO(s)):
                    try:
                        k=key(row)
                        datetime.strptime(k[0],'%Y%m%d')
                        if not k[1] or k[2]<1:continue
                        if name.endswith('horselist.csv'):
                            n=int(row['馬番'])
                            if n>0:horses[k,n]=row
                        else:races[k]=row
                    except (KeyError,ValueError,TypeError):continue
    groups=defaultdict(list)
    for (k,n),h in horses.items():
        if k in races and num(h.get('着順')) and num(h.get('着順'))>0:groups[k].append(h)
    result={}
    for k,hs in groups.items():
        ranks=[num(h['着順']) for h in hs]
        if len(hs)>=3 and len(set(ranks))==len(ranks) and set(ranks)==set(range(1,len(hs)+1)):
            result[k]=(races[k],sorted(hs,key=lambda h:int(h['馬番'])))
    return result
def smooth(xs,n=8,prior=50):
    return (sum(xs)+n*prior)/(len(xs)+n) if xs else None
def clip(x):return max(0,min(100,x))
def early(h,m,n):
    s=next((text(m.get('コーナー通過順'+str(i))) for i in range(1,9) if text(m.get('コーナー通過順'+str(i)))), '')
    a=re.findall(r'\d+',s); no=text(h.get('馬番'))
    if len(a)!=n or len(set(a))!=n or no not in a:return None
    return a.index(no)/(n-1)
def style(p):return None if p is None else ('front' if p<=.33 else 'close' if p>=.67 else 'stalk')
def field(h,m,n):
    p=num(h['着順']); prize=num(m.get('1着賞金(円)'))
    return dict(y=100*(n-p)/(n-1),venue=text(h.get('競馬場')),distance=num(m.get('距離')),going=text(m.get('馬場')),surface=text(m.get('芝ダート区分')),jockey=text(h.get('騎手名')),prize=prize,early=early(h,m,n),gate=num(h.get('枠番')),n=n,weight=num(h.get('馬体重')),time=num(h.get('タイム')))
def near(x,y):return x is not None and y is not None and abs(x-y)<=200
def same_surface(x,y):return bool(x and y and x==y)
def values(xs,fn):return [x['y'] for x in xs if fn(x)]
def mean_or(xs):return mean(xs) if xs else None
def features(h,m,venue,history,jockey,track,field_styles,n):
    hist=history.get(identity(h),[]); past=hist[-5:][::-1]
    dist=num(m.get('距離')); going=text(m.get('馬場')); surface=text(m.get('芝ダート区分')); j=text(h.get('騎手名')); prize=num(m.get('1着賞金(円)')); gate=num(h.get('枠番'))
    base={}
    if past:base['recent']=sum(x['y']*(5-i) for i,x in enumerate(past))/sum(5-i for i in range(len(past)))
    def setv(d,k,v):
        if v is not None:d[k]=clip(v)
    local=[x for x in hist if x['venue']==venue and same_surface(x['surface'],surface)]
    distant=[x for x in hist if same_surface(x['surface'],surface)]
    setv(base,'distance',smooth(values(distant,lambda x:x['distance']==dist),5))
    setv(base,'going',smooth(values(distant,lambda x:bool(going) and x['going']==going),5))
    js=jockey.get(j,[]) if j else []
    setv(base,'jockey',smooth([x['y'] for x in js[-100:]],10))
    setv(base,'klass',mean_or([clip(x['y']+10*math.log(x['prize']/prize)) for x in past if prize and x['prize'] and prize>0 and x['prize']>0]))
    ep=mean_or([x['early'] for x in past if x['early'] is not None]); st=style(ep)
    if st:setv(base,'pace',smooth(values(distant,lambda x:style(x['early'])==st),5))
    tr=track.get((venue,surface),[])
    if gate:setv(base,'gate',smooth(values(tr,lambda x:x['gate']==gate and x['distance']==dist),10))
    # Time and weight are not used: retrospective CSV does not prove publication before start.
    new=base.copy()
    # Local/near distance with pooled shrinkage, then going in same track/surface.
    def blend(local_values,pool_values,k):
        pooled=smooth(pool_values,10)
        if local_values:setv(new,k,smooth(local_values,8,pooled if pooled is not None else 50))
        elif pooled is not None:setv(new,k,pooled)
    blend(values(local,lambda x:near(x['distance'],dist)),values(distant,lambda x:near(x['distance'],dist)),'distance')
    blend(values(local,lambda x:x['going']==going and near(x['distance'],dist) and bool(going)),values(distant,lambda x:x['going']==going and bool(going)),'going')
    blend(values(js,lambda x:x['venue']==venue and same_surface(x['surface'],surface) and near(x['distance'],dist)),[x['y'] for x in js[-200:] if same_surface(x['surface'],surface)],'jockey')
    # Relative prize is only a class proxy; local/surface evidence is preferred.
    if prize and prize>0:
        c=[clip(x['y']+10*math.log(x['prize']/prize)) for x in distant[-20:] if x['prize'] and x['prize']>0]
        lc=[clip(x['y']+10*math.log(x['prize']/prize)) for x in local[-12:] if x['prize'] and x['prize']>0]
        blend(lc,c,'klass')
    # Historical track-style performance conditioned on distance and field size.
    # Actual current-race corner positions are never read.
    if st:
        peer=[x for x in tr if near(x['distance'],dist) and abs(x['n']-n)<=3 and style(x['early'])==st]
        personal=values(local,lambda x:near(x['distance'],dist) and style(x['early'])==st)
        p=smooth([x['y'] for x in peer],20)
        if personal or p is not None:setv(new,'pace',smooth(personal,8,p if p is not None else 50) if personal else p)
        # Proxy only: historical track tendency, NOT same-day bias.
        if len(peer)>=20:setv(new,'bias',p)
    return base,new
def probs(rows):
    # Fixed shared surrogate for comparing features; not the production Monte Carlo.
    z=[sum(w*d.get(k,50) for k,w in WEIGHTS.items())/100/12 for d in rows]
    es=[math.exp(x-max(z)) for x in z];return [x/sum(es) for x in es]
def metrics(p,y):
    return (int(max(range(len(p)),key=p.__getitem__)==y),-math.log(max(p[y],1e-12)),sum((v-int(i==y))**2 for i,v in enumerate(p)))
def evaluate(data,days):
    history=defaultdict(list); jockey=defaultdict(list); track=defaultdict(list)
    byday=defaultdict(list)
    for k,items in data.items():byday[k[0]].append((k,items))
    dates=sorted(byday); test=set(dates[-days:]); results=defaultdict(list); coverage=defaultdict(lambda:defaultdict(lambda:[0,0,0]))
    for date in dates:
        staged=[]
        for k,(m,hs) in sorted(byday[date]):
            n=len(hs); winner=next(i for i,h in enumerate(hs) if num(h['着順'])==1)
            if date in test:
                pairs=[features(h,m,k[1],history,jockey,track,[],n) for h in hs]
                a,b=map(list,zip(*pairs))
                results[k[1]].append((metrics(probs(a),winner),metrics(probs(b),winner)))
                for name in FEATURES:
                    c=coverage[k[1]][name]
                    c[0]+=sum(name in x for x in a);c[1]+=sum(name in x for x in b);c[2]+=n
            for h in hs:staged.append((identity(h),field(h,m,n)))
        # No same-day outcomes enter any evaluation, even for later races.
        for ident,o in staged:
            if ident[0]:history[ident].append(o)
            if o['jockey']:jockey[o['jockey']].append(o)
            if o['surface']:track[o['venue'],o['surface']].append(o)
    report={}
    for v,rs in sorted(results.items()):
        b,c=zip(*rs)
        def summary(x):return dict(top1=mean(r[0] for r in x),logloss=mean(r[1] for r in x),brier=mean(r[2] for r in x))
        report[v]=dict(races=len(rs),baseline=summary(b),candidate=summary(c),feature_coverage={k:{'baseline':a/t,'candidate':b/t} for k,(a,b,t) in coverage[v].items()},status='SHADOW_ONLY')
    return {'dates_available':len(dates),'test_dates':sorted(test),'prior_dates':len(dates)-len(test),'venues':report,'notes':['固定配点の比較用近似モデルであり本番AIではない','当日バイアスは発走前時刻の証明がないため不使用。候補biasは過去傾向のみ','確定馬場・出走馬による再構成、取消・同着・不完全着順除外','的中率向上は実証されるまで未確認。実購入や予測公開への自動反映なし']}
def main():
    p=argparse.ArgumentParser();p.add_argument('--history-dir',default='.race-cache');p.add_argument('--days',type=int,default=14);p.add_argument('--out',default='venue_validation.json');a=p.parse_args()
    paths=sorted(Path(a.history_dir).glob('*.zip'))
    if not paths:raise SystemExit('No authorized historical ZIP files found; supply --history-dir')
    data=read_paths(paths)
    if a.days<1 or len({k[0] for k in data})<=a.days:raise SystemExit('Need more historical dates than test dates')
    r=evaluate(data,a.days);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(r,ensure_ascii=False,indent=2));print('Saved:',out)
if __name__=='__main__':main()
