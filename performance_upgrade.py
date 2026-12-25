"""Prospective performance challenger and calibration. Existing forecasts remain unchanged."""
import copy, hashlib, json, math, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from personality_traits import traits, build_courses, scenario_adjust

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
                hist[vals['horse']].append(vals);fields[k][no]=vals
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
        self.hist=hist;self.jock=jock;self.transfers=transfers;self.course_pools=build_courses(hist)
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
        # Keep evidence notes factual (candidate-specific scores not equated with result probabilities).
        return q,evidence,notes

def forecasts(r,hs,n,seed,scale=1.0):
    from raceflow import flow_times
    m=len(hs);base_weights=r.get('_adaptive_weights') or r.get('adaptive_weights') or W
    # Retain adaptive weights while mixing in the user's requested fixed preference.
    norm=sum(float(v) for v in base_weights.values())
    weights={k:.75*100*float(base_weights.get(k,0))/norm+.25*v for k,v in W.items()} if norm>0 else W
    scores=np.array([weighted(h['ratings'],weights)+.12*(weighted(h.get('condition',{}),C)-50) for h in hs])
    missing=np.array([sum(num(h['ratings'].get(k)) is None for k in W) for h in hs])
    noise=(9+.65*missing+.25*np.array([sum(num(h.get('condition',{}).get(k)) is None for k in C) for h in hs]))*float(scale)
    styles=np.array([-3 if h.get('style')=='front' else 3 if h.get('style')=='close' else 0 for h in hs])
    lead=int(np.sum(styles<0));unknown=sum(h.get('style') not in ('front','stalk','close') for h in hs)
    # Explicit scenario mixture; conservative uncertain pace when roles missing.
    high=clip(.16+.15*max(0,lead-1)+.025*unknown,.12,.75)
    slow=clip(.32-.10*max(0,lead-1)+.02*unknown,.08,.50)
    middle=1-high-slow
    if middle<.10:slow-=.10-middle;middle=.10
    rng=np.random.default_rng(seed);wins=np.zeros(m,dtype=np.int64);pair=np.zeros((m,m),dtype=np.int64);wide=pair.copy()
    blocks=rng.multinomial(n,[slow,middle,high])
    profiles=[copy.deepcopy(h.get('raceflow_profile',{})) for h in hs]
    for idx,pace in enumerate(('slow','middle','high')):
        # Allow racing interactions and extra fatigue risk under disputed lead.
        pr=copy.deepcopy(profiles)
        if pace=='high':
            for i,h in enumerate(hs):
                if h.get('style')=='front':pr[i]['stamina']=clip(pr[i].get('stamina',1)*1.12,.8,1.2)
        for j in range(0,int(blocks[idx]),10000):
            b=min(int(blocks[idx])-j,10000)
            cost=flow_times(scores+np.array([scenario_adjust(h,pace,lead) for h in hs]),noise,styles,rng,b,r.get('distance',1400),pace=pace,profiles=pr)
            top=np.argsort(cost,axis=1)[:,:3];wins+=np.bincount(top[:,0],minlength=m)
            for a,c in ((0,1),(0,2),(1,2)):
                x=np.minimum(top[:,a],top[:,c]);y=np.maximum(top[:,a],top[:,c])
                z=np.bincount(x*m+y,minlength=m*m).reshape(m,m);wide+=z
                if c==1:pair+=z
    nos=[str(h['no']) for h in hs]
    return {'win':{k:int(wins[i])/n for i,k in enumerate(nos)},'pair':{canon(nos[i]+'-'+nos[j]):int(pair[i,j])/n for i in range(m) for j in range(i+1,m)},'wide':{canon(nos[i]+'-'+nos[j]):int(wide[i,j])/n for i in range(m) for j in range(i+1,m)}}, {'front':lead,'unknown':unknown,'slow':slow,'middle':middle,'high':high}

def compact(f):
    return {'win':{str(k):float(v) for k,v in f['win'].items()},**{k:{canon(x['pair']):float(x['p']) for x in f[k]} for k in ('pair','wide')}}
def top(p,kind):return sorted(p[kind].items(),key=lambda x:(-x[1],tuple(map(int,x[0].split('-')))))[0]
def actuals(f,o):
    from reliability import settled
    active={str(x) for x in f.get('final_active',[])}
    if len(active)<3 or active!=set(f['win']):raise ValueError('active')
    return settled(o,active)
def valid_dist(p,active):
    pairs={canon(a+'-'+b) for a in active for b in active if int(a)<int(b)}
    return set(p['win'])==active and set(p['pair'])==pairs and set(p['wide'])==pairs and all(all(math.isfinite(x) and 0<=x<=1 for x in p[k].values()) and abs(sum(p[k].values())-s)<.01 for k,s in [('win',1),('pair',1),('wide',3)])
def reconcile(records,ledger,today):
    rows=[]
    for k,z in records.items():
        try:
            day=k.split('|')[0];f=ledger['forecasts'][k]
            if day>=today or z['at']!=f['at'] or not ts(z['at'])<=ts(z['saved_at'])<ts(f['start']):continue
            a=actuals(f,ledger['outcomes'][k]);active=set(f['win'])
            if not all(valid_dist(z[v],active) for v in ('base','candidate')):continue
            rows.append({'day':day,'key':k,'base':z['base'],'candidate':z['candidate'],'outcome':{k:list(v) for k,v in a.items()}})
        except (KeyError,ValueError,TypeError,AttributeError,OverflowError):continue
    return sorted(rows,key=lambda x:(x['day'],x['key']))
def metrics(rows,v):
    result={}
    for k in KINDS:
        acc=[];brier=[];loss=[]
        for r in rows:
            d=r[v][k];a=r['outcome'][k];choice,p=top(r[v],k);hit=choice in a
            acc.append(int(hit));brier.append(mean([(q-int(c in a))**2 for c,q in d.items()]))
            # Top-pick binary logloss separately, every race one weight.
            q=clip(p,1e-6,1-1e-6);loss.append(-math.log(q if hit else 1-q))
        result[k]={'hit':mean(acc),'brier':mean(brier),'loss':mean(loss),'n':len(rows)}
    return result
def compare(rows):
    # Fixed predeclared challenger, evaluated only on elapsed prospective days.
    n=len(rows);days=len({r['day'] for r in rows})
    out={'status':'WAIT','n':n,'days':days,'min_n':100,'min_days':5}
    if rows:
        b=metrics(rows,'base');c=metrics(rows,'candidate');out.update(base=b,candidate=c)
        if n>=100 and days>=5:
            ok=all(c[k]['brier']<=b[k]['brier'] and c[k]['hit']>=b[k]['hit'] for k in KINDS) and c['wide']['loss']<b['wide']['loss']-.005
            out['status']='ADOPT' if ok else 'BASELINE'
    return out
def transform(p,a,b):
    q=clip(p,1e-5,1-1e-5);t=clip(a+b*math.log(q/(1-q)),-20,20)
    return 1/(1+math.exp(-t))
def calibration(rows,v,k):
    data=[(r['day'],top(r[v],k)[1],int(top(r[v],k)[0] in r['outcome'][k])) for r in rows]
    days=sorted({x[0] for x in data})
    out={'status':'WAIT','n':len(data)}
    if len(days)<5:return out
    cut=days[-max(2,math.ceil(len(days)*.25))];tr=[x for x in data if x[0]<cut];te=[x for x in data if x[0]>=cut]
    out.update(train=len(tr),test=len(te))
    if len(tr)<60 or len(te)<30:return out
    def score(ds,a,b):
        return mean([(transform(p,a,b)-y)**2 for _,p,y in ds])
    a,b=min(((a,b) for a in (-.8,-.4,0,.4,.8) for b in (.5,.75,1,1.25)),key=lambda ab:score(tr,*ab)+.003*(ab[0]**2+(ab[1]-1)**2))
    old=score(te,0,1);new=score(te,a,b)
    out.update(baseline=old,candidate=new)
    if new<old-.001:out.update(status='ADOPT',a=a,b=b)
    else:out['status']='BASELINE'
    return out

def publish_notes(r,p,evidence,notes,pace):
    # Rank marks are from the relevant forecast, not from raw ability ratings.
    def marks(d):return {k:MARKS[i] for i,(k,v) in enumerate(sorted(d.items(),key=lambda x:(-x[1],int(x[0])))[:len(MARKS)])}
    return { 'marks':marks(p['win']), 'evidence':evidence, 'notes':notes, 'pace':pace,
        'going':r.get('going') or '未取得','bias':r.get('bias_info',{}).get('races',0),'bias_effects':r.get('bias_info',{}).get('effects',{}) }

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        summary=original(races,current,history,now,raw,history_dir,state_path)
        try:
            lp=Path(state_path);ledger=read(lp,{});fp=lp.parent/'performance-personality-v1.json'
            state=read(fp,{'version':VERSION,'records':{}})
            if state.get('version')!=VERSION:raise ValueError('state version')
            records=state['records'];today=now.date().isoformat()
            # Decisions frozen per day, only prior days and matched saved forecasts.
            if state.get('decision_day')!=today:
                rows=reconcile(records,ledger,today);review=compare(rows)
                # Baseline calibration can also use independently timestamped historical logs of the existing engine.
                base_rows={r['key']:r for r in rows}
                for k,f in ledger.get('forecasts',{}).items():
                    try:
                        day=k.split('|')[0]
                        if k in base_rows or day>=today or f.get('engine_version')!='raceflow-v2':continue
                        if not ts(f['at'])<=ts(f['reliability_saved_at'])<ts(f['start']):continue
                        a=actuals(f,ledger['outcomes'][k]);p=compact(f)
                        if not valid_dist(p,set(f['win'])):continue
                        base_rows[k]={'key':k,'day':day,'base':p,'outcome':{k:list(v) for k,v in a.items()}}
                    except (KeyError,TypeError,ValueError,AttributeError):continue
                bases=sorted(base_rows.values(),key=lambda x:(x['day'],x['key']))
                cal={v:{k:calibration(bases if v=='base' else rows,v,k) for k in KINDS} for v in ('base','candidate')}
                state.update(decision_day=today,review=review,calibration=cal)
            review=state['review'];cal=state['calibration']
            from update import key
            hh,rr=current;meta={key(m):m for m in rr};src={(key(h),str(h['馬番'])):h for h in hh}
            pending=[]
            for r in races:
                k=rid(r);f=ledger.get('forecasts',{}).get(k,{})
                if r.get('completed') or r['date']!=today or f.get('at')!=now.isoformat() or f.get('engine_version')!='raceflow-v2':continue
                if ts(f['start'])<=datetime.now(now.tzinfo):continue
                pending.append((r,k,f))
            hist=History(history,now.strftime('%Y%m%d')) if pending else None
            for r,k,f in pending:
                try:
                    rk=(r['date'].replace('-',''),r['venue'],int(r['race']));m=meta[rk]
                    hs=[];evidence={};notes={}
                    for h in r['horses']:
                        if h.get('cancelled'):continue
                        q,e,n=hist.features(r,m,src[(rk,str(h['no']))],h)
                        hs.append(q);evidence[str(h['no'])]=e;notes[str(h['no'])]=n
                    if len(hs)<3 or set(str(h['no']) for h in hs)!=set(f['win']):continue
                    base=compact(f);seed=int.from_bytes(hashlib.sha256((k+VERSION+'-personality-v1').encode()).digest()[:4],'big')
                    candidate,pace=forecasts(r,hs,100000,seed,f.get('scale',1))
                    for no,e in evidence.items():
                        role_=e.get('style')
                        if role_=='front':notes[no].append('展開：先行争いによる消耗に注意。' if pace['high']>=.4 else '展開：スローなら前残りの余地。')
                        elif role_=='close':notes[no].append('展開：ハイペースなら差しが届く余地。' if pace['high']>=.4 else '展開：前が残るペースでは届かないリスク。')
                        elif role_=='stalk':notes[no].append('展開：好位で流れに乗る想定。馬群の詰まりには注意。')
                        else:notes[no].append('展開：脚質が不明のため有利不利は断定しない。')
                    saved=datetime.now(now.tzinfo)
                    if saved>=ts(f['start']) or not all(valid_dist(z,set(f['win'])) for z in (base,candidate)):continue
                    records[k]={'at':f['at'],'saved_at':saved.isoformat(),'base':base,'candidate':candidate}
                    # Prospective candidate only displayed once it passes; existing forecast and reports unchanged.
                    selected='candidate' if review['status']=='ADOPT' else 'base'
                    p={'base':base,'candidate':candidate}[selected]
                    picks={}
                    for kind in KINDS:
                        choice,prob=top(p,kind);c=cal[selected][kind]
                        picks[kind]={'key':choice,'p':prob,'calibrated':transform(prob,c['a'],c['b']) if c['status']=='ADOPT' else None,'calibration':c['status']}
                    r['performance_upgrade']={'version':VERSION,'personality_version':'personality-v1','at':f['at'],'active':sorted(base['win']),'status':review['status'],'review_n':review['n'],'variant':selected,'picks':picks,'base_marks':publish_notes(r,base,evidence,notes,pace)['marks'],**publish_notes(r,p,evidence,notes,pace)}
                    # Mark/comment all currently published high-grade picks without changing their grade or probability.
                    preview=r.get('auto_preview')
                    if isinstance(preview,dict) and preview.get('at')==f['at']:
                        base_marks=publish_notes(r,base,evidence,notes,pace)['marks']
                        for cat in ('horses','bets','outsiders'):
                            for x in preview.get(cat,[]):
                                ns=str(x.get('key','')).split('-')
                                x['marks']=[base_marks.get(no,'')+no for no in ns]
                                if x.get('grade') in ('A','S') or (x.get('repeat_grade') or {}).get('grade') in ('A','S'):
                                    x['reason']={'pace':pace,'going':r.get('going') or '未取得','bias_races':r.get('bias_info',{}).get('races',0),
                                        'horses':[{'no':no,'notes':notes.get(no,[])} for no in ns]}
                except (ValueError,KeyError,TypeError,AttributeError,OverflowError) as e:
                    print('PERFORMANCE race skipped',k,type(e).__name__,flush=True)
            state['records']=dict(sorted(records.items(),key=lambda x:x[1]['at'])[-1600:])
            save(fp,state)
            summary['performance_upgrade']={**review,'saved':len(state['records']),'calibration':cal,'note':'個性モデルの新規検証。既存予測・集計維持、旧検証データ保持。通過時のみ別欄採用。'}
            print('PERFORMANCE',json.dumps(summary['performance_upgrade'],ensure_ascii=False),flush=True)
        except Exception as e:
            print('PERFORMANCE fallback',type(e).__name__,str(e)[:150],flush=True)
            summary['performance_upgrade']={'status':'ERROR','note':'従来モデル維持'}
        return summary
    return process
