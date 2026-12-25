"""Prospective performance challenger and calibration. Existing forecasts remain unchanged."""
import copy, hashlib, json, math, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from keiba_v3_traits import traits, build_courses, scenario_adjust
import keiba_v3_features as extras

VERSION='performance-v1'
KINDS=('win','pair','wide')
MARKS=('◎','○','▲','△','☆')
W=dict(recent=25,sp=10,klass=10,time=8,distance=10,jockey=8,pace=8,going=9,bias=5,gate=4,weight=3)
C=dict(body=30,paddock=30,rest=20,warmup=15,transport=5)
def clip(v,lo=0.,hi=100.):return max(lo,min(hi,float(v)))
def num(x):
    try:
        z=float(x); return z if math.isfinite(z) else None
    except (ValueError,TypeError):return None
def ts(x):
    d=datetime.fromisoformat(x)
    if d.tzinfo is None:raise ValueError('timezone')
    return d
def rid(r):return f"{r['date']}|{r['venue']}|{r['race']}"
def read(p,default):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default
def save(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(p)
def weighted(d,w):
    return sum(float(v)*clip(d[k] if num(d.get(k)) is not None else 50) for k,v in w.items())/sum(w.values())
def mean(xs):return sum(xs)/len(xs) if xs else 0.
def shrink(xs,prior=50.,mass=8):return (sum(xs)+mass*prior)/(len(xs)+mass)
def canon(k):return '-'.join(sorted(str(k).split('-'),key=int))
def class_label(m):
    name=str(m.get('レース名') or m.get('競走名') or m.get('競走条件') or '')
    import unicodedata
    name=unicodedata.normalize('NFKC',name).upper()
    a=set(re.findall(r'[ABC]\s*\d+',name))
    return next(iter(a)).replace(' ','') if len(a)==1 else None
def group_band(m):
    v=class_label(m);return v[0] if v else '?'
def early(h,m):
    for i in range(1,9):
        s=m.get('コーナー通過順'+str(i))
        if s:
            a=re.findall(r'\d+',str(s));n=str(h['馬番'])
            if len(a)>=3 and n in a:return a.index(n)/(len(a)-1)
    return None
def role(x):
    return 'front' if x<=.33 else 'close' if x>=.67 else 'stalk'
def bucket(d):return int(round(d/200)) if d else None
def prize(m):
    x=num(m.get('1着賞金(円)'));return x if x and x>0 else None

class History:
    def __init__(self,history,day):
        from update import key,identity,rank
        self.identity=identity
        hist=defaultdict(list);jock=defaultdict(list);clock=defaultdict(list);fields=defaultdict(dict)
        seen=set()
        for hh,rr in history:
            mm={key(m):m for m in rr}
            for h in hh:
                k=key(h);p=rank(h);m=mm.get(k);no=str(h.get('馬番'))
                if k[0]>=day or not p or not m or (k,no) in seen:continue
                n=num(m.get('頭数'));d=num(m.get('距離'));t=num(h.get('タイム'))
                if not n or n<3 or p>n:continue
                seen.add((k,no));e=early(h,m);v=d/(t/10) if d and t and 10<=t/10<=400 else None
                vals=dict(k=k,day=k[0],venue=k[1],no=no,y=100*(n-p)/(n-1),rank=p,dist=d,going=m.get('馬場'),style=role(e) if e is not None else None,early=e,prize=prize(m),cls=class_label(m),band=group_band(m),speed=v,horse=identity(h),jockey=str(h.get('騎手名') or ''),surface=m.get('芝ダート区分'),name=str(h.get('馬名') or ''))
                gate=num(h.get('枠番'));vals['gate_group']='inner' if gate and gate<=4 else 'outer' if gate else None
                vals.update(extras.obs(h,m));hist[vals['horse']].append(vals);fields[k][no]=vals
                if vals['jockey']:jock[vals['jockey']].append(vals)
                if v:clock[(k[1],d,vals['going'],vals['surface'])].append(v)
        # Signed time margins use only past races; build from complete matched top-two speeds.
        for rows in fields.values():
            a=[x for x in rows.values() if x['rank']==1 and x['speed']]
            b=[x for x in rows.values() if x['rank']==2 and x['speed']]
            if len(a)!=1 or len(b)!=1:continue
            win=a[0];second=b[0]
            if second['speed']>win['speed']:continue
            for x in rows.values():
                if x['speed'] and x['speed']<=win['speed'] and x['dist']==win['dist']:
                    gap=(1000/second['speed']-1000/win['speed']) if x['rank']==1 else (1000/win['speed']-1000/x['speed'])
                    x['margin']=clip(gap,-8,5)
        self.clock={k:(float(np.mean(v)),max(.2,float(np.std(v))),len(v)) for k,v in clock.items() if len(v)>=20}
        # Transfer effect from consecutive observed same-horse runs, not universal class ordering.
        transfers=defaultdict(list)
        for a in hist.values():
            a.sort(key=lambda x:x['day'])
            for p,t in zip(a,a[1:]):
                if p['day']>=t['day'] or p['venue']==t['venue'] or p['band']=='?' or t['band']=='?':continue
                transfers[(p['venue'],t['venue'],p['band'],t['band'])].append(clip(t['y']-p['y'],-35,35))
            a.reverse()
        for a in jock.values():a.sort(key=lambda x:x['day'],reverse=True)
        self.hist=hist;self.jock=jock;self.transfers=transfers;self.course_pools=build_courses(hist);self.extra_ref=extras.build(hist,fields)
    def features(self,r,m,src,h):
        a=self.hist.get(self.identity(src),[]);p=a[:5];d=num(m.get('距離'));g=m.get('馬場');surface=m.get('芝ダート区分');v=r['venue'];target=prize(m);band=group_band(m)
        q=copy.deepcopy(h);z=q['ratings']; evidence={}; notes=[]
        def old(k):return num(z.get(k)) if num(z.get(k)) is not None else 50
        if p:
            vals=[]
            for i,x in enumerate(p):
                mscore=50+45*math.tanh(x['margin']/2) if 'margin' in x else None
                y=.6*x['y']+.4*mscore if mscore is not None else x['y']
                vals.extend([y]*(5-i))
            z['recent']=clip(.5*old('recent')+.5*mean(vals))
            evidence['recent_runs']=len(p);evidence['margin_runs']=sum('margin'in x for x in p)
            notes.append(f"近{len(p)}走、着差取得{evidence['margin_runs']}走。")
            klass=[];trans=0
            for x in p:
                if x['venue']==v and x['prize'] and target:
                    klass.append(clip(x['y']+10*math.log(x['prize']/target)))
                elif x['venue']!=v:
                    a2=self.transfers.get((x['venue'],v,x['band'],band),[])
                    if len(a2)>=30:
                        klass.append(clip(x['y']+shrink(a2,0,40)));trans+=1
            if klass:z['klass']=clip(.5*old('klass')+.5*mean(klass))
            evidence['class_runs']=len(klass);evidence['transfer_runs']=trans
            notes.append('前走 '+p[0]['venue']+' '+(p[0]['cls'] or 'クラス不明')+'→今回 '+(class_label(m) or 'クラス不明')+'。移籍補正'+(f'{trans}走' if trans else 'は実績不足時適用なし')+'。')
            if p[0]['venue']==v and p[0]['prize'] and target:notes.append(f"前走の1着賞金は今回の{p[0]['prize']/target:.2f}倍（同場の格の参考指標）。")
        else:notes.append('過去走データ不足。')
        speed=[]
        for x in p:
            ref=self.clock.get((x['venue'],x['dist'],x['going'],x['surface']))
            if ref and x['speed'] and x['surface']==surface:
                speed.append(clip(50+15*(x['speed']-ref[0])/ref[1]))
        if speed:
            for k in ('sp','time'):z[k]=clip(.5*old(k)+.5*mean(speed))
        evidence['clock_runs']=len(speed)
        same=[x['y'] for x in a[:20] if d and x['dist'] and abs(x['dist']-d)<=200 and x['surface']==surface]
        if same:z['distance']=clip(.5*old('distance')+.5*shrink(same,mass=5))
        evidence['distance_runs']=len(same)
        going=[x['y'] for x in a[:25] if g in ('良','稍重','重','不良') and x['going']==g and x['surface']==surface]
        if going:z['going']=clip(.5*old('going')+.5*shrink(going,mass=5))
        evidence['going_runs']=len(going)
        notes.append(f"馬場：{g or '未取得'}、同馬場の過去走{len(going)}件"+(f"、着順百分位の平均{mean(going):.0f}/100。" if going else '（適性未確認）。'))
        name=str(src.get('騎手名') or '')
        j=self.jock.get(name,[])[:500]
        cond=[x['y'] for x in j if x['venue']==v and d and x['dist'] and abs(x['dist']-d)<=200 and x['surface']==surface]
        style=h.get('style')
        js=[x['y'] for x in j if x['venue']==v and style and x['style']==style and x['surface']==surface]
        if len(cond)>=10:z['jockey']=clip(.5*old('jockey')+.3*shrink(cond,mass=20)+.2*shrink(js,mass=20))
        evidence['jockey_runs']=len(cond);evidence['jockey_style_runs']=len(js)
        notes.append(f"騎手：{name or '未取得'}、同場・近似距離{len(cond)}走"+(f"、着順百分位{mean(cond):.0f}/100。" if cond else '（条件別評価不足）。')+f' 同場同脚質{len(js)}走。')
        styles=[x['early'] for x in a[:8] if x['early'] is not None]
        if styles:
            e=shrink(styles,.5,2);q['style']=role(e)
        evidence['style_runs']=len(styles);evidence['style']=q.get('style')
        if len(cond)>=10:notes.append('騎手条件別：'+('好走傾向' if shrink(cond,mass=20)>=57 else '慎重評価' if shrink(cond,mass=20)<=43 else '平均的')+'（着順百分位を縮小評価）。')
        if len(going)>=3:notes.append('今日の馬場適性：'+('過去の好走傾向' if shrink(going,mass=5)>=57 else '過去の苦戦傾向' if shrink(going,mass=5)<=43 else '大きな偏りなし')+'。')
        bias=r.get('bias_info') or {};effect=(bias.get('effects') or {}).get(q.get('style'))
        if bias.get('races',0)>=3 and num(effect) is not None:notes.append(f'今日の同脚質バイアス：{100*effect:+.1f}pt（暫定推定）。')
        notes.append('脚質（過去位置からの推定）：'+{'front':'逃げ・先行寄り','stalk':'好位・中団寄り','close':'差し・追込寄り'}.get(q.get('style'),'未判定')+f'（位置取り履歴{len(styles)}走）。')
        q['_traits'],individual,comments=traits(a,q,src,r,{**m,'_personality_band':band},self.course_pools)
        evidence['individual']=individual;notes.extend(comments)
        q['_extra'],effects,details,comments=extras.extra(a,src,r,m,self.extra_ref)
        evidence['extra']=details;notes.extend(comments)
        # No actual video source has been verified. Do not count existing proxies in this candidate.
        for field in ('paddock','warmup'):q.get('condition',{}).pop(field,None)
        # Keep evidence notes factual (candidate-specific scores not equated with result probabilities).
        return q,evidence,notes

