"""KeibaAI: official historical learning + exact coherent finish probabilities.
Only pre-day raw history for training; prospective entries stored separately.
"""
import json, math, re, os, hashlib
from collections import defaultdict,deque
from datetime import datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from keiba_elite_ultra_class import classify,nominal,time_sec,ident,key,norm,num

JST=ZoneInfo('Asia/Tokyo')
VERSION='elite-ultra-v5'
KINDS=('win','place','pair','wide')
NAMES=('近走着順','前走着順','近走着差','標準化時計','相手強度','距離実績','馬場実績','騎手実績','枠実績','同場クラス変化','賞金格変化','休養','脚質と先行争い','対戦相手との直接比較','過去走数','馬齢','斤量差','近走上昇','時計取得数','転入','近走欠損','過去勝率','過去3着内率','安定性','当地実績','同距離馬場実績','過去対戦相手の強さ','前走からの距離変更','脚質の安定性','同場同級実績','斤量変化')
F=len(NAMES)
# Fixed prior for cold-start only; trainable conditional ranking coefficients.
PRIOR=np.array([.68,.25,.50,.68,.55,.22,.20,.24,.12,.26,.24,.05,.14,.30,.16,-.04,.10,.15,.05,-.04,-.30,.10,.12,.04,.14,.15,.18,-.06,.04,.12,.05])
EARLY=np.array([.85,.30,.10,.50,.20,.22,.15,.22,.07,.15,.10,0,.08,0,.05,0,.04,0,0,0,-.15,.08,.10,.03,.10,.10,.08,-.04,.03,.08,.02])
def nval(x,default=None):
    v=num(x)
    return v if v is not None else default
def clip(x,a=-2.,b=2.):return float(max(a,min(b,x)))
def mean(a,default=0.):return sum(a)/len(a) if a else default
def shrink(a,mass=4):return sum(a)/(len(a)+mass)
def rank(h):
    s=norm(h.get('着順'))
    return int(s) if s.isdigit() and int(s)>0 else None
def scratch(h):return any(x in norm(h.get('着順')) for x in ('取消','除外'))
def rid(k):return f'{k[0][:4]}-{k[0][4:6]}-{k[0][6:]}|{k[1]}|{k[2]}'
def horseid(h):return ident(h)
def starttime(d,m):
    t=norm(m.get('発走時刻')).replace(':','').zfill(4)
    if not re.fullmatch(r'\d{4}',t):return None
    try:return datetime.fromisoformat(d+'T'+t[:2]+':'+t[2:]).replace(tzinfo=JST)
    except ValueError:return None
def atomic(p,x):
    tmp=p.with_suffix('.elite.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8');os.replace(tmp,p)
def speed(h,m):
    t=time_sec(h.get('タイム'));d=nval(m.get('距離'))
    return d/t if t and d and 5<d/t<25 else None
def course(m):
    return (m.get('競馬場'),m.get('芝ダート区分'),nval(m.get('距離')),m.get('馬場'))
def earlypos(h,m):
    for i in range(1,9):
        s=m.get('コーナー通過順'+str(i))
        if not s:continue
        a=re.findall(r'\d+',str(s));no=str(int(h['馬番']))
        if len(a)>=3 and no in a:return 1-2*a.index(no)/(len(a)-1)
    return None

class Book:
    def __init__(self):
        self.boost_rows=[];self.hist=defaultdict(lambda:deque(maxlen=32));self.elo={};self.jockey=defaultdict(lambda:deque(maxlen=150));self.gates=defaultdict(lambda:deque(maxlen=250));self.clock=defaultdict(lambda:deque(maxlen=500))
    def project(self,rows,m,d):
        v=norm(m.get('競馬場'));dist=nval(m.get('距離'));going=m.get('馬場');c=classify(m);ids=[horseid(h) for h in rows];rivals=set(ids)-{None};past=[list(self.hist.get(i,[])) if i else [] for i in ids]
        styles=[mean([x['early'] for x in p[:5] if x['early'] is not None]) for p in past]
        pressure=sum(s>.30 for s in styles)
        loads=[nval(h.get('負担重量')) for h in rows];loads=[x/10 if x>100 else x for x in loads if x and 30<=x<=900];avgload=mean(loads,55)
        xs=[];notes=[]
        for h,i,p,st in zip(rows,ids,past,styles):
            a=p[:5];weights=[5-j for j in range(len(a))]
            recent=sum(x['y']*w for x,w in zip(a,weights))/(sum(weights)+2)
            margins=[x['margin'] for x in a if x['margin'] is not None];speeds=[x['z'] for x in a if x['z'] is not None]
            old=a[0] if a else None
            delta,desc=nominal(old['class'],c) if old else (None,'過去走なし')
            pr=c.get('prize');pr0=old['class'].get('prize') if old and old['venue']==v else None
            prize=clip(math.log(pr0/pr)) if pr and pr0 else 0
            rest=(datetime.strptime(d,'%Y%m%d')-datetime.strptime(old['day'],'%Y%m%d')).days if old else 0
            direct=[]
            for x in p[:12]:
                direct.extend(x['versus'][j] for j in rivals-{i} if j in x['versus'])
            j=norm(h.get('騎手名'));gate=nval(h.get('枠番'));gk=(v,dist,gate);jrows=list(self.jockey.get((v,j),[]))
            wt=nval(h.get('負担重量'));wt=wt/10 if wt and wt>100 else wt
            age=nval(h.get('齢') or h.get('年齢'));age=age if age and 2<=age<=20 else None
            vals=[recent,old['y'] if old else 0,shrink(margins,2),shrink(speeds,2),
                self.elo.get(i,0) if i else 0,
                shrink([x['y'] for x in p if dist and x['dist'] and abs(x['dist']-dist)<=200],5),
                shrink([x['y'] for x in p if going and x['going']==going],5),
                shrink(jrows,20),shrink(list(self.gates.get(gk,[])),30),
                delta or 0,prize,clip((30-rest)/45) if old else 0,
                st*clip((2-pressure)/2,-1,1),shrink(direct,3),min(len(p),5)/5,
                clip((age-5)/3) if age else 0,clip((avgload-wt)/3) if wt and 30<=wt<=90 else 0,
                (mean([x['y'] for x in a[:2]])-mean([x['y'] for x in a[2:]])) if len(a)>=4 else 0,
                len(speeds)/5,int(bool(old and old['venue']!=v)),int(not old),
                shrink([float(x['rank']==1) for x in p],6),shrink([float(x['rank']<=3) for x in p],6),
                1-float(np.std([x['y'] for x in a])) if len(a)>=3 else 0,
                shrink([x['y'] for x in p if x['venue']==v],5),
                shrink([x['y'] for x in p if dist and x['dist'] and abs(x['dist']-dist)<=200 and going and x['going']==going],5),
                shrink([x['field_strength'] for x in a],3),
                -abs(clip((dist-old['dist'])/600)) if old and dist and old['dist'] else 0,
                1-float(np.std([x['early'] for x in a if x['early'] is not None])) if sum(x['early'] is not None for x in a)>=3 else 0,
                shrink([x['y'] for x in p if x['venue']==v and x['class']['label']==c['label']],4),
                clip((old['load']-wt)/3) if old and old['load'] and wt and 30<=wt<=90 else 0]
            xs.append([clip(x) for x in vals])
            notes.append({'extra':extra_features(h,p,st,j,gate,len(rows)),'runs':len(p),'speed_runs':len(speeds),'class_previous':old['class']['label'] if old else None,'class_now':c['label'],'class_change':desc,'jockey_runs':len(jrows),'direct_runs':len(direct),'going_runs':sum(x['going']==going for x in p),'style':('逃げ・先行' if st>.30 else '差し・追込' if st<-.30 else '中団') if any(x['early'] is not None for x in a) else '不明'})
        return np.array(xs,dtype=float),notes
    def observe(self,rows,m,d):
        # Compute relative performance using pre-day ratings, update only at end of day.
        n=len(rows);ids=[horseid(h) for h in rows];old=[self.elo.get(i,0) if i else 0 for i in ids];pos=[rank(h) for h in rows];c=classify(m);ck=course(m);ref=list(self.clock.get(ck,[]));sd=max(.22,float(np.std(ref))) if len(ref)>=20 else None;mu=mean(ref);vs=[speed(h,m) for h in rows];winner=vs[pos.index(1)];res=[]
        for k,(h,i,p,v) in enumerate(zip(rows,ids,pos,vs)):
            y=1-2*(p-1)/(n-1)
            actual=mean([1. if p<q else 0. for z,q in enumerate(pos) if z!=k])
            expect=mean([1/(1+math.exp(clip(old[z]-old[k],-10,10))) for z in range(n) if z!=k])
            adj=.22*(actual-expect)*2
            winner_time=time_sec(rows[pos.index(1)].get('タイム'));ht=time_sec(h.get('タイム'));margin=clip(-(ht-winner_time)/2) if ht and winner_time else None
            z=clip((v-mu)/sd) if v and sd else None
            versus={j:(1. if p<pos[z0] else -1.) for z0,j in enumerate(ids) if j and j!=i}
            obs=dict(y=y,margin=margin,z=z,early=earlypos(h,m),class_=None,day=d,venue=norm(m.get('競馬場')),dist=nval(m.get('距離')),going=m.get('馬場'),versus=versus)
            obs['body']=body(h);obs['jockey']=norm(h.get('騎手名'));obs['class']=c;obs['rank']=p;obs['field_strength']=mean([old[z] for z in range(n) if z!=k]);load=nval(h.get('負担重量'));obs['load']=load/10 if load and load>100 else load
            res.append((i,adj,obs,(norm(m.get('競馬場')),norm(h.get('騎手名'))),(norm(m.get('競馬場')),nval(m.get('距離')),nval(h.get('枠番'))),ck,v))
        return res
    def apply(self,rows):
        for i,adj,obs,j,g,ck,v in rows:
            if i:self.elo[i]=clip(self.elo.get(i,0)+adj);self.hist[i].appendleft(obs)
            if j[1]:self.jockey[j].append(obs['y'])
            if g[2]:self.gates[g].append(obs['y'])
            if v:self.clock[ck].append(v)

def group_source(history,day):
    meta={};groups=defaultdict(dict)
    for hs,rs in history:
        for m in rs:
            try:k=key(m)
            except (TypeError,ValueError,KeyError):continue
            if k[0]<day and (k not in meta or sum(bool(m.get('コーナー通過順'+str(j))) for j in range(1,9))>=sum(bool(meta[k].get('コーナー通過順'+str(j))) for j in range(1,9))):meta[k]=m
        for h in hs:
            try:k=key(h);no=int(h['馬番'])
            except (TypeError,ValueError,KeyError):continue
            if k[0]>=day:continue
            old=groups[k].get(no)
            if old is None or (rank(h) and not rank(old)):groups[k][no]=h
    byday=defaultdict(list)
    for k,rows in groups.items():
        if k not in meta or '帯広' in k[1] or 'ばんえい' in k[1]:continue
        active=[h for h in rows.values() if not scratch(h)]
        declared=nval(meta[k].get('頭数'))
        if declared and int(declared) not in (len(active),len(rows)):continue
        if not 5<=len(active)<=24 or sorted(rank(h) or 0 for h in active)!=list(range(1,len(active)+1)):continue
        byday[k[0]].append((k,meta[k],sorted(active,key=lambda h:int(h['馬番']))))
    return byday

def dataset(history,day,collect=True):
    byday=group_source(history,day);book=Book();examples=[]
    cutoff=(datetime.strptime(day,'%Y%m%d')-timedelta(days=180)).strftime('%Y%m%d')
    for d in sorted(byday):
        pending=[]
        for k,m,rows in sorted(byday[d],key=lambda x:x[0]):
            if collect and d>=cutoff:
                x,notes=book.project(rows,m,d)
                if sum(n['runs']>0 for n in notes)>=len(rows)/2:
                    order=sorted(range(len(rows)),key=lambda j:rank(rows[j]))
                    examples.append((d,k[1],x,order));book.boost_rows.append((d,k[1],x,order,[n['extra'] for n in notes]))
            pending.extend(book.observe(rows,m,d))
        book.apply(pending)
    return book,examples

def arrays(rows):
    maxn=max(len(r[2]) for r in rows);x=np.zeros((len(rows),maxn,F));mask=np.zeros((len(rows),maxn),bool);y=np.zeros((len(rows),3),int)
    for i,(_,_,z,order) in enumerate(rows):
        x[i,:len(z)]=z;mask[i,:len(z)]=True;y[i]=order[:3]
    return x,mask,y
# Race-relative features, nonlinear interactions and explicit missingness.
# Fitting is numpy-only and requires no paid API or additional package.
def design(x,kind):
    x=np.asarray(x,float)
    if kind=='linear':return x
    # Relative performance within this field, and nonlinear form/context interactions.
    pairs=((0,25),(4,26),(3,28),(0,29),(0,2),(0,4),(3,4),(0,5),(0,6),(0,7),(0,9),(3,9),(0,10),(0,12),(4,13),(5,6),(11,17),(14,18),(0,20))
    extra=np.column_stack([x[:,i]*x[:,j] for i,j in pairs]+[x[:,i]**2 for i in (0,2,3,4,11,12,15,16)])
    return np.column_stack((x,extra))
def fit(rows,kind='linear',anchor=None,ridge=.035):
    z=[(d,v,design(x,kind),order) for d,v,x,order in rows]
    maxn=max(len(r[2]) for r in z);dim=z[0][2].shape[1]
    x=np.zeros((len(z),maxn,dim));mask=np.zeros((len(z),maxn),bool);y=np.zeros((len(z),3),int)
    for i,(_,_,a,order) in enumerate(z):
        x[i,:len(a)]=a;mask[i,:len(a)]=True;y[i]=order[:3]
    prior=np.pad(PRIOR,(0,dim-F)) if anchor is None else np.asarray(anchor,dtype=float);w=prior.copy();a=np.zeros(dim);b=np.zeros(dim);ix=np.arange(len(z));xx=x.reshape(-1,dim)
    for t in range(1,61):
        u=np.einsum("ij,j->i",xx,w).reshape(mask.shape);alive=mask.copy();grad=np.zeros_like(u)
        for j in range(3):
            zz=np.where(alive,u,-1e9);v=np.exp(zz-zz.max(axis=1,keepdims=True))*alive;p=v/v.sum(axis=1,keepdims=True)
            grad+=p;grad[ix,y[:,j]]-=1;alive[ix,y[:,j]]=False
        reg=np.r_[np.full(F,ridge),np.full(dim-F,.12)]
        g=np.einsum("ij,i->j",xx,grad.ravel())/(3*len(z))+reg*(w-prior)
        a=.9*a+.1*g;b=.999*b+.001*g*g;w-=.025*(a/(1-.9**t))/(np.sqrt(b/(1-.999**t))+1e-8)
    return w.tolist()
def logits(x,model):
    if model['kind']=='ensemble':
        return .5*logits(x,model['linear'])+.5*logits(x,model['nonlinear'])
    return design(x,model['kind'])@np.asarray(model['coef'])
def weights(x,model):
    # Softmax temperature selected on tuning days, not acceptance or target day.
    u=np.clip(logits(x,model)/model.get('temperature',1.),-12,12);a=np.exp(u-u.max());return a/a.sum()
def spec(coef,kind='linear',temp=1.):
    return {'kind':kind,'coef':list(map(float,coef)),'temperature':temp}
def rankloss(p,order):
    remaining=1.;loss=0.
    for i in order[:3]:
        loss-=math.log(max(1e-12,p[i]/max(remaining,1e-12)));remaining-=p[i]
    return loss/3
def probs(p,nos):
    # Exact top-three permutations, not Monte Carlo sampling noise.
    n=len(p);ij=~np.eye(n,dtype=bool)
    ordered=np.where(ij,p[:,None]*p[None,:]/np.maximum(1-p[:,None],1e-15),0.)
    valid=ij[:,:,None]&ij[:,None,:]&ij[None,:,:]
    triple=np.where(valid,ordered[:,:,None]*p[None,None,:]/np.maximum(1-p[:,None,None]-p[None,:,None],1e-15),0.)
    pair=ordered+ordered.T
    wide=triple.sum(axis=2)+triple.sum(axis=1)+triple.sum(axis=0)
    wide=wide+wide.T
    place=pair.sum(axis=1) if n<=7 else (triple.sum(axis=(1,2))+triple.sum(axis=(0,2))+triple.sum(axis=(0,1)))
    return {'win':dict(zip(nos,map(float,p))),'place':dict(zip(nos,map(float,place))),
            'pair':{f'{min(int(nos[i]),int(nos[j]))}-{max(int(nos[i]),int(nos[j]))}':float(pair[i,j]) for i in range(n) for j in range(i+1,n)},
            'wide':{f'{min(int(nos[i]),int(nos[j]))}-{max(int(nos[i]),int(nos[j]))}':float(wide[i,j]) for i in range(n) for j in range(i+1,n)}}
def picks(q):
    return {k:{'choice':max(q[k],key=q[k].get),'p':q[k][max(q[k],key=q[k].get)]} for k in KINDS}
def outcome(order,nos):
    top=[nos[j] for j in order[:3]]
    canon=lambda a,b:f'{min(int(a),int(b))}-{max(int(a),int(b))}'
    return {'win':[top[0]],'place':top[:2 if len(nos)<=7 else 3],'pair':[canon(*top[:2])],'wide':[canon(top[a],top[b]) for a,b in ((0,1),(0,2),(1,2))]}
def eval_rows(rows,m):
    stats={k:0 for k in KINDS};loss=0.;rank_loss=0.;brier=0.;dayloss=defaultdict(list);venue=defaultdict(lambda:{'n':0,'hit':0,'loss':0.})
    for d,v,x,order in rows:
        p=weights(x,m);ll=-math.log(max(1e-12,p[order[0]]));loss+=ll;rank_loss+=rankloss(p,order)
        yy=np.zeros(len(p));yy[order[0]]=1;brier+=float(np.sum((p-yy)**2))
        nos=[str(i+1) for i in range(len(x))];q=picks(probs(p,nos));out=outcome(order,nos)
        for k in KINDS:stats[k]+=q[k]['choice'] in out[k]
        dayloss[d].append(ll);a=venue[v];a['n']+=1;a['hit']+=q['win']['choice'] in out['win'];a['loss']+=ll
    n=len(rows)
    return {'n':n,'rates':{k:stats[k]/n for k in KINDS},'logloss':loss/n,'rank_logloss':rank_loss/n,'brier':brier/n,'days':len(dayloss),'venue':{k:{'n':v['n'],'win':v['hit']/v['n'],'logloss':v['loss']/v['n']} for k,v in venue.items()}}
def temp_tune(rows,m):
    def obj(t):
        z={**m,'temperature':t};values=[.55*(-math.log(max(1e-12,(p:=weights(x,z))[order[0]])))+.45*rankloss(p,order) for d,v,x,order in rows]
        return mean(values)
    t=min((.65,.8,.9,1.,1.15,1.3,1.5,1.8,2.2),key=obj)
    return {**m,'temperature':t}
def score(s):return .55*s['logloss']+.45*s['rank_logloss']
def train(rows):
    ds=sorted({r[0] for r in rows});base=spec(PRIOR)
    res={'status':'DATA不足（基準モデル・参考）','n':len(rows),'days':len(ds),'model':'prior','spec':base,'models':{'prior':base},'validation':None}
    if len(rows)<450 or len(ds)<15:return res
    cut1=ds[max(1,int(len(ds)*.60))];cut2=ds[max(2,int(len(ds)*.80))]
    tr=[r for r in rows if r[0]<cut1];tu=[r for r in rows if cut1<=r[0]<cut2];te=[r for r in rows if r[0]>=cut2]
    if len(tr)<220 or min(len(tu),len(te))<80 or len({r[0] for r in te})<3:return res
    lin=spec(fit(tr,'linear'));non=spec(fit(tr,'nonlinear'),'nonlinear')
    models={'prior':base,'early':spec(EARLY),'linear':lin,'nonlinear':non,'ensemble':{'kind':'ensemble','linear':lin,'nonlinear':non,'temperature':1.}}
    # Fit only on train. Tune temperature and select candidate only on tuning.
    models={k:temp_tune(tu,v) for k,v in models.items()}
    tuning={k:eval_rows(tu,v) for k,v in models.items()}
    candidate=min(models,key=lambda k:score(tuning[k]))
    # Acceptance is a predeclared gate against fixed prior, not another tournament.
    test={k:eval_rows(te,v) for k,v in models.items()}
    a,b=test[candidate],test['prior']
    passed=candidate=='prior' or (score(a)<=score(b)-.005 and a['rates']['win']>=b['rates']['win']-.025 and a['rates']['wide']>=b['rates']['wide']-.025)
    chosen=candidate if passed else 'prior'
    return {'status':'時系列評価通過（実測別）' if passed else '評価基準未達・基準モデルへ退避','model':chosen,'spec':models[chosen],'models':models,'n':len(rows),'days':len(ds),'validation':{'train':len(tr),'tune':len(tu),'test':len(te),'train_end':cut1,'test_from':cut2,'candidate':candidate,'passed':passed,'tuning':tuning,'models':test,'temperature':{k:v['temperature'] for k,v in models.items()}}}
def calibration(records,kind,p,model,day,venue):
    # Only independently frozen prospective forecasts, prior dates; no replay ratings.
    sample=[];band=min(9,int(p*10))
    for k,r in records.items():
        if k[:10]>=day or r.get('model')!=model or not verified(r):continue
        pick=r.get('picks',{}).get(kind)
        if not pick or min(9,int(pick['p']*10))!=band:continue
        if venue and k.split('|')[1]!=venue:continue
        sample.append((k[:10],int(pick['choice'] in r['result'][kind])))
    n=len(sample);h=sum(v for d,v in sample);days=len({d for d,v in sample})
    if not n:return {'grade':'WAIT','n':0,'days':0,'rate':None,'lower':None}
    rate=h/n;z=1.96;lo=(rate+z*z/(2*n)-z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)
    if days>=5:
        g=defaultdict(list)
        for d,v in sample:g[d].append(v)
        se=math.sqrt(days/(days-1)*sum((sum(a)-len(a)*rate)**2 for a in g.values()))/n;lo=max(0,min(lo,rate-2.5*se))
    grade='WAIT' if n<40 or days<5 else 'S' if lo>=.80 and p>=.80 else 'A' if lo>=.70 and p>=.70 else 'B' if lo>=.55 else 'C'
    return {'grade':grade,'n':n,'days':days,'rate':rate,'lower':lo}

def guard(records,day,family):
    # Compare frozen challenger and old engine on exactly the same prior races.
    rows=[]
    for k,r in records.items():
        if k[:10]>=day or r.get('candidate_model',r.get('model'))!=family or not r.get('result'):continue
        a=r.get('candidate',r.get('picks',{}));b=r.get('baseline',{})
        if any(kind not in a or kind not in b for kind in KINDS):continue
        diff=mean([int(a[kind]['choice'] in r['result'][kind])-int(b[kind] in r['result'][kind]) for kind in KINDS])
        rows.append((k[:10],diff))
    n=len(rows);days=len({d for d,v in rows})
    if n<100 or days<7:return {'active':False,'n':n,'days':days,'delta':None}
    delta=mean([v for d,v in rows]);g=defaultdict(list)
    for d,v in rows:g[d].append(v)
    se=math.sqrt(days/(days-1)*sum((sum(v)-len(v)*delta)**2 for v in g.values()))/n
    return {'active':bool(delta<-.05 and delta+2*se<0),'n':n,'days':days,'delta':delta}
def original_probabilities(f,nos):
    try:
        q={'win':{str(k):float(v) for k,v in f['win'].items()}}
        if set(q['win'])!=set(nos):return None
        for k in ('pair','wide'):q[k]={x['pair']:float(x['p']) for x in f[k]}
        if abs(sum(q['win'].values())-1)>.015 or abs(sum(q['pair'].values())-1)>.015 or abs(sum(q['wide'].values())-3)>.03:return None
        kind='pair' if len(nos)<=7 else 'wide';q['place']={n:sum(p for a,p in q[kind].items() if n in a.split('-'))/(1 if kind=='pair' else 2) for n in nos}
        if any(not math.isfinite(p) or p<0 or p>1.00001 for v in q.values() for p in v.values()):return None
        return q
    except (KeyError,TypeError,ValueError,ArithmeticError):return None
# Prospective validation: paired same-race observations and chronological split.
MIN_RACES=1000
MIN_DAYS=20
FAMILIES=('prior','early','linear','nonlinear','ensemble')

def verified(r):
    try:
        a=datetime.fromisoformat(r['at']);b=datetime.fromisoformat(r['start'])
        if not a.tzinfo or not b.tzinfo or not a<b:return False
        active=set(r['active']);t=r['result']
        win=t['win'];pair=t['pair'];wide=t['wide'];top=set(n for x in wide for n in x.split('-'))
        return len(active)>=5 and len(win)==1 and len(pair)==1 and len(wide)==3 and len(top)==3 and top<=active and win[0] in pair[0].split('-') and set(pair[0].split('-'))<=top and set(wide)=={f'{min(int(a),int(b))}-{max(int(a),int(b))}' for a in top for b in top if a!=b} and set(t['place'])==(set(pair[0].split('-')) if len(active)<=7 else top)
    except (TypeError,ValueError,KeyError,AttributeError):return False

def valid_model(z,r):
    try:
        p=z['win'];pk=z['picks'];nos=set(r['active'])
        return set(p)==nos and all(math.isfinite(v) and 0<=v<=1 for v in p.values()) and abs(sum(p.values())-1)<.015 and all(k in pk and len(pk[k]['choice'].split('-'))==(1 if k in ('win','place') else 2) and len(set(pk[k]['choice'].split('-')))==(1 if k in ('win','place') else 2) and set(pk[k]['choice'].split('-'))<=nos for k in KINDS)
    except (TypeError,KeyError,ValueError,AttributeError):return False

def model_rows(r):
    models=dict(r.get('challengers',{}))
    models['published']={'picks':r.get('picks',{}),'win':r.get('live_win')}
    if r.get('baseline_win'):
        models['legacy']={'picks':r.get('baseline_picks') or {k:{'choice':v} for k,v in r.get('baseline',{}).items()},'win':r['baseline_win']}
    return {k:z for k,z in models.items() if valid_model(z,r)}

def metrics(z,truth):
    p=z['win'];w=truth['win'][0]
    return [int(z['picks'][k]['choice'] in truth[k]) for k in KINDS],-math.log(max(1e-12,p[w])),sum((v-(k==w))**2 for k,v in p.items())

def paired(records,day):
    rows=[]
    for k,r in records.items():
        if k[:10]>=day or not verified(r):continue
        a=model_rows(r)
        if not all(m in a for m in (*FAMILIES,'legacy')):continue
        rows.append((k[:10],{m:metrics(a[m],r['result']) for m in (*FAMILIES,'legacy')}))
    return rows

def cluster_lower(rows):
    n=len(rows);mu=mean([v for _,v in rows]);g=defaultdict(list)
    for d,v in rows:g[d].append(v)
    days=len(g)
    if days<2:return None
    se=math.sqrt(days/(days-1)*sum((sum(a)-len(a)*mu)**2 for a in g.values()))/n
    return mu-2.5*se

def compare_rows(rows,m):
    n=len(rows)
    return {'n':n,'rates':{k:mean([float(z[m][0][i]) for _,z in rows]) for i,k in enumerate(KINDS)},'logloss':mean([z[m][1] for _,z in rows]),'brier':mean([z[m][2] for _,z in rows])}

def champion(records,day):
    rows=paired(records,day);days=sorted({d for d,z in rows})
    result={'status':'COLLECT','n':len(rows),'days':len(days),'need':MIN_RACES,'need_days':MIN_DAYS,'remaining':max(0,MIN_RACES-len(rows)),'selected':'legacy','reason':'同一レースの全候補と従来予測の発走前保存を蓄積中'}
    if len(rows)<MIN_RACES or len(days)<MIN_DAYS:return result
    cut=days[int(.65*len(days))]
    tr=[r for r in rows if r[0]<cut];te=[r for r in rows if r[0]>=cut]
    result.update(selection_n=len(tr),test_n=len(te),test_from=cut)
    if len(tr)<500 or len(te)<250 or len({d for d,z in te})<7:
        result['reason']='時系列の選定・評価期間の照合数不足';return result
    def rank_model(m):
        x=compare_rows(tr,m)
        return (x['logloss']+.5*x['brier']-.5*mean(list(x['rates'].values())),m)
    m=min(FAMILIES,key=rank_model);a=compare_rows(te,m);b=compare_rows(te,'legacy')
    hd=[(d,mean([x-y for x,y in zip(z[m][0],z['legacy'][0])])) for d,z in te]
    ld=[(d,z['legacy'][1]-z[m][1]) for d,z in te]
    hl=cluster_lower(hd);ll=cluster_lower(ld)
    result.update(candidate=m,candidate_test=a,legacy_test=b,delta_hit=mean([v for d,v in hd]),delta_logloss=mean([v for d,v in ld]),hit_lower=hl,loss_lower=ll)
    ok=hl is not None and ll is not None and hl>0 and ll>0 and a['brier']<=b['brier'] and all(a['rates'][k]>=b['rates'][k]-.02 for k in KINDS)
    result.update(status='ADOPT' if ok else 'KEEP',selected=m if ok else 'legacy',reason='後半の同一レース比較で的中率・確率損失の改善基準を通過' if ok else '後半の比較で改善基準未達。従来予測を維持')
    return result

def payout_map(raw):
    out={}
    if not raw:return out
    import csv,io,zipfile,unicodedata
    def clean(s):return unicodedata.normalize('NFKC',str(s)).strip().replace(' ','')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.lower().endswith('payback.csv'):continue
            b=z.read(name)
            try:s=b.decode('utf-8-sig')
            except UnicodeDecodeError:s=b.decode('cp932')
            for row in csv.DictReader(io.StringIO(s)):
                x={clean(k):clean(v) for k,v in row.items() if k is not None};d=x.get('競走年月日','')
                if not re.fullmatch(r'\d{8}',d) or not x.get('レース番号','').isdigit():continue
                k=f"{d[:4]}-{d[4:6]}-{d[6:]}|{x.get('競馬場')}|{int(x['レース番号'])}"
                vals={}
                for i in range(1,4):
                    a=next((x[n] for n in (f'複勝組番{i}',f'複勝組番{i}馬番',f'複勝馬番{i}') if n in x),'')
                    p=next((x[n] for n in (f'複勝払戻金{i}(円)',f'複勝払戻金{i}',f'複勝払戻金(円){i}') if n in x),'')
                    if a.isdigit() and p.isdigit() and int(a)>0 and int(p)>0:vals[str(int(a))]=int(p)
                if vals:out[k]=vals
    return out

def get_payouts(r,o,place):
    out={}
    for k in KINDS:
        vals=place if k=='place' else {a.split(':',1)[1]:v for a,v in o.items() if a.startswith(k+':')}
        if vals and set(vals)==set(r['result'][k]) and all(isinstance(v,int) and v>0 for v in vals.values()):out[k]=vals
    return out

def quality_summary(records,day=None):
    groups={};bands={};roi={}
    for key,r in records.items():
        if (day and key[:10]!=day) or not verified(r):continue
        z=model_rows(r)
        if 'published' not in z:continue
        meta=r.get('meta',{})
        for dim,val in [('venue',key.split('|')[1]),('distance',meta.get('distance')),('class',meta.get('class')),('going',meta.get('going'))]:
            val=str(val or '未保存');a=groups.setdefault(dim,{}).setdefault(val,{'n':0,'hits':dict.fromkeys(KINDS,0)})
            a['n']+=1
            for k in KINDS:a['hits'][k]+=int(r['picks'][k]['choice'] in r['result'][k])
        for name,m in z.items():
            a=roi.setdefault(name,{k:{'n':0,'hit':0,'return_yen':0} for k in KINDS})
            for k in KINDS:
                pick=m['picks'][k];v=r.get('payouts',{}).get(k)
                if v and set(v)==set(r['result'][k]):
                    a[k]['n']+=1;a[k]['hit']+=int(pick['choice'] in v);a[k]['return_yen']+=v.get(pick['choice'],0)
                p=pick.get('p')
                if name!='published' or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1:continue
                label=str(min(9,int(p*10))*10);b=bands.setdefault(k,{}).setdefault(label,{'n':0,'hit':0,'p_sum':0.,'brier_sum':0.})
                hit=int(pick['choice'] in r['result'][k]);b['n']+=1;b['hit']+=hit;b['p_sum']+=p;b['brier_sum']+=(p-hit)**2
    return {'groups':groups,'bands':bands,'roi':roi}


# New challengers are separate algorithms; no retrospective odds or simulated results.
RESEARCH=('research_pace','research_local','research_market','research_blend','research_tree','research_pace_v2')
def softmax(u):
    a=np.exp(np.clip(u,-20,20)-np.max(np.clip(u,-20,20)));return a/a.sum()
def mix_probs(p,x,nos,strength=.6):
    # Shared scenario changes all horses together. Three equally weighted stress scenarios,
    # not measured probabilities of real pace; mix full joint outcomes, not separate tickets.
    st=x[:,12];uncertain=np.clip(1-x[:,14],0,1)
    effect=np.clip(st-st.mean(),-1,1)
    qs=[probs(softmax(np.log(np.maximum(p,1e-12))+a*strength*effect),nos) for a in (-1.,0.,1.)]
    # Low data -> diffuse a little, without inventing individual speed information.
    eps=min(.12,.12*float(np.mean(uncertain)))
    uniform=probs(np.full(len(nos),1/len(nos)),nos)
    return {k:{n:(1-eps)*mean([q[k][n] for q in qs])+eps*uniform[k][n] for n in qs[0][k]} for k in KINDS}

def market_vector(cache,rid_,nos,now,start):
    # Existing authorized feed only; must be recent, same day, exact field, before start.
    try:
        at=datetime.fromtimestamp(float(cache['fetched']),JST)
        if cache['day']!=rid_[:10] or not 0<=(now-at).total_seconds()<=900 or at>=start:return None
        row=cache['rows'][rid_]
        if set(row)!=set(nos):return None
        a=np.array([float(row[n]) for n in nos])
        if not np.all(np.isfinite(a)) or np.any(a<1):return None
        raw=1/a;return raw/raw.sum(),at.isoformat()
    except (KeyError,ValueError,TypeError,OverflowError,OSError):return None

def local_fit(rows,global_model):
    # Train on the SAME early window as the pooled model; shrink locally toward pooled coefficients.
    d=sorted({z[0] for z in rows})
    if len(rows)<220 or len(d)<10:return None
    a=fit(rows,'linear',anchor=global_model['coef'],ridge=.15)
    return spec(a,'linear',global_model.get('temperature',1.))

def research_models(examples,policy):
    if not policy.get('validation') or 'linear' not in policy.get('models',{}):return {}
    end=policy['validation']['train_end']
    # Only the earlier historical fit segment, not the tune or holdout.
    by=defaultdict(list)
    for row in examples:
        if row[0]<end:by[row[1]].append(row)
    return {v:m for v,rs in by.items() if (m:=local_fit(rs,policy['models']['linear'])) is not None}

def research_gate(records,day,venue=None):
    # Monthly frozen evaluation. Select using only days before the final completed month;
    # then evaluate one chosen challenger on that month, with identical races per comparison.
    end=day[:7]+'-01'
    cut=(datetime.fromisoformat(end)-timedelta(days=1)).date().isoformat()[:7]+'-01'
    need=300 if venue else 1000; need_days=12 if venue else 20; test_need=100 if venue else 250
    rows={m:[] for m in RESEARCH}
    for k,r in records.items():
        if k[:10]>=end or not verified(r) or (venue and k.split('|')[1]!=venue):continue
        z=model_rows(r);base=z.get('final_control')
        if not base:continue
        b=metrics(base,r['result'])
        for m in RESEARCH:
            if m in z:rows[m].append((k[:10],{m:metrics(z[m],r['result']),'final_control':b}))
    counts={m:len(a) for m,a in rows.items()}
    info={'status':'COLLECT','selected':'final_control','need':need,'need_days':need_days,'counts':counts,'n':max(counts.values(),default=0),'test_from':cut,'test_end':end,'reason':'新候補の実測比較を蓄積中'}
    options=[]
    for m,a in rows.items():
        tr=[r for r in a if r[0]<cut]
        if len(tr)<need-test_need or len({d for d,z in tr})<need_days-5:continue
        ca,ba=compare_rows(tr,m),compare_rows(tr,'final_control')
        # Differences rather than raw rates: candidate subsets may differ.
        delta=(ba['logloss']-ca['logloss'])+.5*(ba['brier']-ca['brier'])+.5*mean([ca['rates'][k]-ba['rates'][k] for k in KINDS])
        options.append((delta,m))
    if not options:return info
    delta,m=max(options);a=rows[m];tr=[r for r in a if r[0]<cut];te=[r for r in a if r[0]>=cut]
    info.update(candidate=m,selection_n=len(tr),test_n=len(te),n=len(a))
    if len(a)<need or len(te)<test_need or len({d for d,z in a})<need_days or len({d for d,z in te})<5:
        info['reason']='候補選定済み・独立した月次評価の件数不足';return info
    ca,ba=compare_rows(te,m),compare_rows(te,'final_control')
    hd=[(d,mean([x-y for x,y in zip(z[m][0],z['final_control'][0])])) for d,z in te];ld=[(d,z['final_control'][1]-z[m][1]) for d,z in te]
    hl,ll=cluster_lower(hd),cluster_lower(ld)
    ok=delta>0 and hl is not None and ll is not None and hl>0 and ll>0 and ca['brier']<=ba['brier'] and all(ca['rates'][k]>=ba['rates'][k]-.02 for k in KINDS)
    info.update(status='ADOPT' if ok else 'KEEP',selected=m if ok else 'final_control',delta_hit=mean([v for d,v in hd]),delta_logloss=mean([v for d,v in ld]),hit_lower=hl,loss_lower=ll,candidate_test=ca,control_test=ba,reason='独立月次評価通過' if ok else '独立月次評価で改善未確認')
    return info

def research_snapshot(q,x,nos,venue,policy,local,cache,s,before,st,enable_market=True):
    # Preserve control and add challenger predictions for same race.
    out={'final_control':q}
    p=np.array([q['win'][n] for n in nos])
    out['research_pace']=mix_probs(p,x,nos)
    if venue in local:out['research_local']=probs(weights(x,local[venue]),nos)
    market=market_vector(cache,s,nos,before,st) if enable_market else None
    if market is not None:
        mp,at=market
        out['research_market']=probs(mp,nos)
        # Fixed equal log-probability blend; only prospective evidence can promote it.
        out['research_blend']=probs(softmax(.5*np.log(np.maximum(p,1e-12))+.5*np.log(np.maximum(mp,1e-12))),nos)
        return out,at
    return out,None


# Dependency-free race-normalized gradient boosting. Trees are JSON data, not pickles.
# Only earlier historical training dates; two-stage rank loss shared by the field.
EXTRA_DIM=10
def body(h):
    w=nval(h.get('馬体重'))
    return w if w is not None and 250<=w<=750 else None

def extra_features(h,p,style,jockey,gate,n):
    bw=body(h);wh=[v['body'] for v in p[:8] if v.get('body') is not None]
    med=float(np.median(wh)) if wh else None
    diff=nval(h.get('馬体重増減'));diff=diff if diff is not None and abs(diff)<=100 else None
    early=[v['early'] for v in p[:5] if v.get('early') is not None]
    return [clip((bw-med)/30) if bw is not None and med is not None else 0.,
            clip(abs(bw-med)/30) if bw is not None and med is not None else 0.,
            float(bw is not None and med is not None),clip(diff/15) if diff is not None else 0.,
            float(diff is not None),style,len(early)/5,
            float(bool(p and p[0].get('jockey') and p[0]['jockey']==jockey)),
            clip((gate-4.5)/4) if gate else 0.,clip((n-10)/5)]

def boosted_design(x,extra):
    a=np.column_stack((x,np.asarray(extra,float)))
    # Relative-to-competitor contrasts; train and infer with exact same field transformation.
    return np.column_stack((a,a-a.mean(axis=0), a[:,[0,3,4,7,9,12,13,21,22,24]]-a[:,[0,3,4,7,9,12,13,21,22,24]].max(axis=0)))

def tree_eval(node,X):
    if 'v' in node:return np.full(len(X),node['v'])
    left=X[:,node['f']]<=node['t'];out=np.empty(len(X))
    out[left]=tree_eval(node['l'],X[left]);out[~left]=tree_eval(node['r'],X[~left]);return out

def boost_predict(x,extra,model):
    X=boosted_design(x,extra)
    if not np.all(np.isfinite(X)):raise ValueError('nonfinite boosted feature')
    u=logits(x,model['base'])/model['base'].get('temperature',1.)
    for t in model['trees']:u+=tree_eval(t,X)
    return softmax(u)

def fit_boost(rows,base,iterations=28):
    # Cap train time/memory on scheduled runners; keep whole newest races.
    rows=rows[-6000:]
    if len(rows)<220 or len({r[0] for r in rows})<10:return None
    xs=[boosted_design(r[2],r[4]) for r in rows];X=np.concatenate(xs)
    if not np.all(np.isfinite(X)):raise ValueError('nonfinite train data')
    n=len(rows);maxn=max(map(len,xs));mask=np.zeros((n,maxn),bool);orders=np.zeros((n,3),int)
    for i,r in enumerate(rows):
        mask[i,:len(r[2])]=True;orders[i]=r[3][:3]
    index=np.arange(n);u=np.zeros(mask.shape)
    u[mask]=np.concatenate([logits(r[2],base)/base.get('temperature',1.) for r in rows])
    # Histogram splits, shallow trees and strong L2 shrinkage limit overfitting.
    cuts=[np.unique(np.quantile(X[:,j],np.linspace(.1,.9,9))) for j in range(X.shape[1])]
    bins=np.column_stack([np.searchsorted(c,X[:,j],side='left') for j,c in enumerate(cuts)]).astype(np.int16)
    reg=25.;minleaf=max(40,min(100,len(X)//50));trees=[]
    def node(ids,g,h,depth):
        G=float(g[ids].sum());H=float(h[ids].sum());leaf={'v':clip(.15*G/(H+reg),-.25,.25)}
        if depth==0 or len(ids)<2*minleaf:return leaf
        best=(0.,None,None)
        parent=G*G/(H+reg)
        for j,c in enumerate(cuts):
            if not len(c):continue
            b=bins[ids,j];nn=np.cumsum(np.bincount(b,minlength=len(c)+1))[:-1]
            gl=np.cumsum(np.bincount(b,weights=g[ids],minlength=len(c)+1))[:-1]
            hl=np.cumsum(np.bincount(b,weights=h[ids],minlength=len(c)+1))[:-1]
            gain=gl*gl/(hl+reg)+(G-gl)**2/(H-hl+reg)-parent
            gain[(nn<minleaf)|(len(ids)-nn<minleaf)]=-np.inf
            i=int(np.argmax(gain))
            if gain[i]>best[0]:best=(float(gain[i]),j,i)
        if best[1] is None or best[0]<.05:return leaf
        _,j,i=best;left=bins[ids,j]<=i
        return {'f':j,'t':float(cuts[j][i]),'l':node(ids[left],g,h,depth-1),'r':node(ids[~left],g,h,depth-1)}
    for _ in range(iterations):
        g=np.zeros(mask.shape);h=np.zeros(mask.shape);alive=mask.copy()
        for j,w in enumerate((.55,.30,.15)):
            z=np.where(alive,u,-1e9);p=np.exp(z-z.max(axis=1,keepdims=True))*alive;p/=p.sum(axis=1,keepdims=True)
            g-=w*p;g[index,orders[:,j]]+=w;h+=w*p*(1-p)
            alive[index,orders[:,j]]=False
        t=node(np.arange(len(X)),g[mask],h[mask],2);u[mask]+=tree_eval(t,X);trees.append(t)
    return {'base':base,'trees':trees,'n':n,'days':len({r[0] for r in rows})}

def boost_report(rows,model):
    n=len(rows);a={k:0 for k in KINDS};b={k:0 for k in KINDS};loss=base_loss=0.
    if not n:return None
    for _,_,x,order,extra in rows:
        nos=[str(i+1) for i in range(len(x))];truth=outcome(order,nos)
        p=boost_predict(x,extra,model);q=weights(x,model['base'])
        loss-=math.log(max(1e-12,p[order[0]]));base_loss-=math.log(max(1e-12,q[order[0]]))
        p1,p2=picks(probs(p,nos)),picks(probs(q,nos))
        for k in KINDS:a[k]+=p1[k]['choice'] in truth[k];b[k]+=p2[k]['choice'] in truth[k]
    return {'n':n,'candidate':{k:a[k]/n for k in KINDS},'base':{k:b[k]/n for k in KINDS},'logloss':loss/n,'base_logloss':base_loss/n}

def prepare_boost(rows,policy):
    v=policy.get('validation')
    if not v or 'linear' not in policy.get('models',{}):return None,None
    train_rows=[r for r in rows if r[0]<v['train_end']]
    test_rows=[r for r in rows if r[0]>=v['test_from']]
    model=fit_boost(train_rows,policy['models']['linear'])
    if model is None:return None,None
    return model,boost_report(test_rows[-2000:],model)

def pace_v2(p,x,notes,nos):
    # Actual PRIOR first-corner position, independent of projected pressure feature.
    style=np.asarray([n['extra'][5] for n in notes]);known=np.asarray([n['extra'][6]>0 for n in notes])
    if known.sum()<len(nos)/2:return None
    # Center known early-position scores only; missing styles get neutral effect.
    s=np.where(known,style-float(style[known].mean()),0)
    pressure=sum(bool(k and z>.3) for k,z in zip(known,style))/max(1,known.sum())
    # Scenario weights are declared stress hypotheses, not fitted live pace probabilities.
    w=np.asarray([.25+.30*(.35-pressure),.50,.25-.30*(.35-pressure)]);w=np.clip(w,.10,.70);w/=w.sum()
    qs=[probs(softmax(np.log(np.maximum(p,1e-12))+t*.7*s),nos) for t in (1.,0.,-1.)]
    return {k:{n:float(sum(wi*q[k][n] for wi,q in zip(w,qs))) for n in qs[0][k]} for k in KINDS},[float(v) for v in w]

def progress_counts(records,venue=None):
    out=dict.fromkeys(RESEARCH,0)
    for k,r in records.items():
        if not verified(r) or (venue and k.split('|')[1]!=venue):continue
        z=model_rows(r)
        if 'final_control' in z:
            for m in RESEARCH:out[m]+=int(m in z)
    return out

def contextual_check(records,kind,p,model,day,venue,dist,cls):
    # This is a negative guard, not a way to award a high grade from a tiny sample.
    a=[]
    for k,r in records.items():
        if k[:10]>=day or k.split('|')[1]!=venue or r.get('model')!=model or not verified(r):continue
        meta=r.get('meta',{});d=nval(meta.get('distance'));c=meta.get('class')
        if not d or not dist or abs(d-dist)>200 or c!=cls:continue
        pick=r.get('picks',{}).get(kind)
        if not pick or not isinstance(pick.get('p'),(int,float)) or not math.isfinite(pick['p']) or abs(pick['p']-p)>.10:continue
        a.append((k[:10],int(pick['choice'] in r['result'][kind])))
    n=len(a);days=len({d for d,y in a});rate=mean([y for d,y in a]) if n else None
    # Wilson upper bound: only flag if even optimistic bound misses target band.
    upper=None
    if n:
        z=1.96;upper=(rate+z*z/(2*n)+z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)
    return {'n':n,'days':days,'rate':rate,'upper':upper,'weak':bool(n>=25 and days>=5 and upper is not None and upper<min(.8,p))}


def main(races,current,history,now,state_path,clock=None,raw_zip=None):
    clock=clock or (lambda:datetime.now(JST))
    path=Path(state_path);state=json.loads(path.read_text(encoding='utf8'))
    root=state.setdefault('elite_pro_v2',{'records':{},'policy':{}});recs=root['records'];day=now.astimezone(JST).strftime('%Y%m%d');iso=now.astimezone(JST).date().isoformat()
    # State remains inside existing backed-up ledger; existing forecasts untouched.
    need_fit=root.get('policy',{}).get('day')!=day or root.get('research_fit_day')!=day or root.get('ultra_fit_day')!=day or root.get('accuracy_direct_day')!=day
    book,examples=dataset(history,day,need_fit)
    if root.get('policy',{}).get('day')!=day:
        try:root['policy']={'day':day,**train(examples)};root.pop('ultra_base_training_error',None)
        except Exception as exc:
            root['ultra_base_training_error']=type(exc).__name__
            previous=root.get('policy',{})
            if 'spec' in previous and 'models' in previous:root['policy']={**previous,'day':day,'status':'前回の学習モデルを維持（今回学習エラー）'}
            else:root['policy']={'day':day,**train([])}
            root['policy'].pop('champion',None)
    policy=root['policy']
    # Accuracy First v3 direct place candidate
    from keiba_place_direct import prepare as _direct_prepare, independent_candidate as _direct_pick
    if root.get('accuracy_direct_day')!=day:
        try:
            def _fixed_prior_place(x):
                ns=[str(i+1) for i in range(len(x))]
                z=probs(weights(x,spec(PRIOR)),ns)['place']
                return [z[n] for n in ns]
            root['accuracy_direct_model'],root['accuracy_direct_info']=_direct_prepare(examples,day,_fixed_prior_place)
        except Exception as exc:
            root['accuracy_direct_model']=None
            root['accuracy_direct_info']={'status':'ERROR','error':type(exc).__name__}
        root['accuracy_direct_day']=day
    if root.get('research_fit_day')!=day:
        try:root['research_local_models']=research_models(examples,policy)
        except Exception as exc:print('Ultra local fit unavailable:',type(exc).__name__,flush=True)
        root['research_fit_day']=day
    local=root.get('research_local_models',{})
    if root.get('ultra_fit_day')!=day:
        try:
            boost,boost_validation=prepare_boost(book.boost_rows,policy)
            root['ultra_boost']=boost;root['ultra_boost_validation']=boost_validation;root['ultra_fit_day']=day;root.pop('ultra_training_error',None)
        except Exception as exc:
            # Preserve existing records and old working model; no false successful fit.
            root['ultra_training_error']=type(exc).__name__;root['ultra_fit_day']=day
    boost=root.get('ultra_boost')
    try:market_cache=json.loads((path.parent/'preview-odds-cache.json').read_text())
    except (OSError,ValueError):market_cache={}
    # Reuse the existing official adapter only if the repository explicitly authorizes automated access.
    if os.getenv('NAR_USE_AUTHORIZED')=='yes' and any(r.get('date')==iso and not r.get('completed') for r in races):
        try:
            if market_cache.get('day')!=iso or clock().timestamp()-float(market_cache.get('fetched',0))>900:
                from auto_preview import market as existing_market
                market_cache=existing_market(path.parent/'preview-odds-cache.json',iso)
        except Exception as exc:print('Research market unavailable:',type(exc).__name__,flush=True)
    hs,rs=current;meta={};raw=defaultdict(dict)
    for m in rs:
        try:meta[key(m)]=m
        except (TypeError,ValueError,KeyError):continue
    for h in hs:
        try:raw[key(h)][str(int(h['馬番']))]=h
        except (TypeError,ValueError,KeyError):continue
    # Settle using actual persisted final starter list + official payout outcome records.
    forecasts=state.get('forecasts',{});outs=state.get('outcomes',{})
    try:places=payout_map(raw_zip)
    except (ValueError,OSError,UnicodeError,RuntimeError):places={}
    except Exception as e:
        print('Elite payout parsing:',type(e).__name__,flush=True);places={}
    for k,r in list(state.get('elite_v1',{}).get('records',{}).items())+list(recs.items()):
        f=forecasts.get(k,{});o=outs.get(k,{})
        if not o:continue
        if f.get('final_active') and set(map(str,f['final_active']))!=set(r['active']):
            r['result']=None;r.pop('payouts',None);continue
        if set(map(str,f.get('final_active',[])))!=set(r['active']):continue
        try:
            if not datetime.fromisoformat(r['at'])<datetime.fromisoformat(r['start']):continue
        except (ValueError,KeyError,TypeError):continue
        win=[a[4:] for a in o if a.startswith('win:')];pair=[a[5:] for a in o if a.startswith('pair:')];wide=[a[5:] for a in o if a.startswith('wide:')]
        top=set(n for a in wide for n in a.split('-'))
        if len(win)!=1 or len(pair)!=1 or len(wide)!=3 or len(top)!=3 or not set(pair[0].split('-'))<=top or win[0] not in pair[0].split('-') or not top<=set(r['active']) or set(wide)!={f'{min(int(a),int(b))}-{max(int(a),int(b))}' for a in top for b in top if a!=b}:continue
        r['result']={'win':win,'pair':pair,'wide':wide,'place':pair[0].split('-') if len(r['active'])<=7 else sorted(top)}
        if verified(r):r.setdefault('payouts',{}).update(get_payouts(r,o,places.get(k,{})))
    if 'champion' not in policy:policy['champion']=champion(recs,iso)
    ch=policy['champion']
    month=iso[:7]
    if root.get('research_policy_month')!=month:
        root['research_policy']={'global':research_gate(recs,iso),'venues':{v:research_gate(recs,iso,v) for v in sorted({k.split('|')[1] for k in recs}|{r['venue'] for r in races})}};root['research_policy_month']=month
    research_policy=root['research_policy']
    live=0;race_errors=[]
    for r in races:
        try:
            if r.get('date')!=iso:continue
            k=(day,r['venue'],int(r['race']));s=rid(k);m=meta.get(k);prev=recs.get(s)
            if prev and prev.get('probabilities') and (r.get('completed') or set(prev['active'])=={str(h['no']) for h in r['horses'] if not h.get('cancelled')}):r['elite']=prev
            if not m or r.get('completed'):continue
            st=starttime(iso,m);before=clock()
            if not st or before>=st:continue
            horses=[h for h in r['horses'] if not h.get('cancelled')];nos=[str(h['no']) for h in horses]
            if not 5<=len(nos)<=24 or len(set(nos))!=len(nos) or any(n not in raw[k] for n in nos):continue
            rows=[raw[k][n] for n in nos]
            if any(rank(h) or time_sec(h.get('タイム')) or scratch(h) for h in rows):continue
            x,notes=book.project(rows,m,day)
            low_coverage=sum(n['runs']>0 for n in notes)<len(nos)/2
            q=probs(weights(x,policy['spec']),nos);candidate=picks(q);top={k:dict(v) for k,v in candidate.items()};f=forecasts.get(s,{});baseline={};chosen=policy['model']
            oldq=None
            try:
                at=datetime.fromisoformat(f['at'])
                if now-timedelta(seconds=1)<=at<=before<st:oldq=original_probabilities(f,nos)
            except (KeyError,TypeError,ValueError):pass
            if oldq:
                baseline={k:p['choice'] for k,p in picks(oldq).items()}
                if ch['selected']=='legacy':q=oldq;top=picks(q);chosen='current_guard'
            if ch['selected'] in policy['models']:
                chosen=ch['selected'];q=probs(weights(x,policy['models'][chosen]),nos);top=picks(q)
            elif ch['selected']=='legacy' and not oldq:
                chosen='reference_'+policy['model']
            elif ch['selected']!='legacy' and ch['selected'] not in policy['models']:
                if oldq:q=oldq;top=picks(q);chosen='current_guard'
                else:chosen='reference_'+policy['model']
            # Keep the original FINAL prediction as independent control even when research is adopted.
            research,odds_at=research_snapshot(q,x,nos,r['venue'],policy,local,market_cache,s,before,st)
            pace=pace_v2(np.array([q['win'][n] for n in nos]),x,notes,nos)
            if pace is not None:research['research_pace_v2']=pace[0]
            if boost is not None:
                try:research['research_tree']=probs(boost_predict(x,[n['extra'] for n in notes],boost),nos)
                except (ValueError,TypeError,KeyError,ArithmeticError) as exc:print('Ultra tree unavailable:',type(exc).__name__,flush=True)
            assigned=research_policy['venues'].get(r['venue'],{})
            decision=assigned if assigned.get('status')=='ADOPT' else research_policy['global']
            selected=decision['selected']
            if selected in research and selected!='final_control' and not low_coverage:
                chosen=selected;q=research[selected];top=picks(q)
            for kind,p in top.items():
                z=calibration(recs,kind,p['p'],chosen,iso,r['venue'])
                if z['n']<40 or z['days']<5:z=calibration(recs,kind,p['p'],chosen,iso,None);scope='全場'
                else:scope=r['venue']
                if low_coverage or chosen.startswith('reference_'):z['grade']='WAIT';z['limited']='過去走または比較元の充足不足・参考予測'
                if z['grade'] in ('S','A') and scope=='全場':z['grade']='B';z['limited']='当地の実測根拠不足'
                if z['grade'] in ('S','A') and (sum(n['runs']>=3 for n in notes)<.8*len(notes)):
                    z['grade']='B';z['limited']='過去走の充足不足'
                if z['grade'] in ('S','A'):
                    context=contextual_check(recs,kind,p['p'],chosen,iso,r['venue'],nval(m.get('距離')),classify(m).get('label'));z['context']=context
                    if context['weak']:z['grade']='B';z['limited']='同場・近距離・同クラスの実測が低い'
                    if (before-now).total_seconds()>900:z['grade']='B';z['limited']='今回の取得から15分超過'
                p.update(z,scope=scope)
            done=clock()
            if done>=st:continue
            challengers={}
            for name,mod in policy['models'].items():
                pp=probs(weights(x,mod),nos);challengers[name]={'picks':picks(pp),'win':pp['win']}
            for name,pp in research.items():challengers[name]={'picks':picks(pp),'win':pp['win']}
            done=clock()
            if done>=st:continue
            z={'source_at':now.isoformat(),'pace_scenarios':pace[1] if pace is not None else None,'research_version':VERSION,'research_selected':selected,'market_at':odds_at,'low_coverage':low_coverage,'meta':{'venue':r['venue'],'distance':nval(m.get('距離')),'class':classify(m).get('label'),'going':m.get('馬場')},'publication':ch['status'],'baseline_picks':picks(oldq) if oldq else {},'challengers':challengers,'live_win':q['win'],'baseline_win':oldq['win'] if oldq else None,'at':done.isoformat(),'start':st.isoformat(),'active':nos,'model':chosen,'candidate_model':policy['model'],'candidate':candidate,'picks':top,'probabilities':q,'evidence':dict(zip(nos,notes)),'baseline':baseline,'result':None}
            # Store prospective place-only shadow and pre-race diagnostic context separately.
            try:
                if not low_coverage:
                    direct=_direct_pick(x,nos,root.get('accuracy_direct_model'))
                    if direct:z['accuracy_direct_pick']=direct
                coverage=sum(n['runs']>=3 for n in notes)/len(notes)
                transfers=float(np.mean(x[:,19]>0))
                front=sum(n['style']=='逃げ・先行' for n in notes)
                z['accuracy_context']={'coverage':'充足' if coverage>=.8 else '不足','transfer':'多' if transfers>=.25 else '少','pace':'先行候補3頭以上' if front>=3 else '先行候補2頭以下'}
            except Exception as exc:
                print('Accuracy direct candidate unavailable:',type(exc).__name__,flush=True)
            # Recheck actual completion time before publishing additional candidate.
            done=clock()
            if done>=st:continue
            z['at']=done.isoformat()
            recs[s]=z;r['elite']=z;live+=1
        except Exception as exc:
            race_errors.append({'venue':str(r.get('venue','')),'race':str(r.get('race','')),'error':type(exc).__name__});print('Ultra race skipped:',type(exc).__name__,flush=True)
    for k,r in recs.items():
        if k[:10]<iso:
            r.pop('probabilities',None);r.pop('evidence',None)
    atomic(path,state)
    def totals(day=None):
        st={k:{'n':0,'hit':0,'baseline_n':0,'baseline_hit':0} for k in KINDS}
        for key,r in recs.items():
            if day and key[:10]!=day or not verified(r):continue
            for k in KINDS:
                a=st[k];a['n']+=1;a['hit']+=r['picks'][k]['choice'] in r['result'][k]
                if k in r.get('baseline',{}):a['baseline_n']+=1;a['baseline_hit']+=r['baseline'][k] in r['result'][k]
        return st
    comparison=prospective(recs)
    print('Elite ULTRA:',ch['status'],ch['selected'],'paired',ch['n'],'/',ch['need'],'days',ch['days'],'/',ch['need_days'],'history',policy['n'],'live',live,'saved',len(recs),flush=True)
    return {'version':VERSION,'policy':{k:v for k,v in policy.items() if k not in ('spec','models')},'saved':len(recs),'settled':sum(verified(r) for r in recs.values()),'today':totals(iso),'all':totals(),'ultra':{'fit_day':root.get('ultra_fit_day'),'training_error':root.get('ultra_training_error') or root.get('ultra_base_training_error'),'tree_train':boost.get('n',0) if boost else 0,'tree_validation':root.get('ultra_boost_validation'),'progress':progress_counts(recs),'race_errors':race_errors},'research':{'policy':research_policy,'local_venues':sorted(local),'market_saved':sum(bool(r.get('market_at')) for r in recs.values()),'control_saved':sum('final_control' in r.get('challengers',{}) for r in recs.values())},'comparison':comparison,'quality':quality_summary(recs),'quality_today':quality_summary(recs,iso),'note':'発走前に保存した実測のみ。履歴の再構成と別。'}
def prospective(records):
    out={}
    for r in records.values():
        if not verified(r):continue
        truth=r['result'];winner=truth['win'][0]
        models=model_rows(r)
        for name,z in models.items():
            p=z.get('win')
            if not p or winner not in p:continue
            a=out.setdefault(name,{'n':0,'hit':{k:0 for k in KINDS},'logloss_sum':0.,'brier_sum':0.})
            a['n']+=1;a['logloss_sum']-=math.log(max(1e-12,p[winner]));a['brier_sum']+=sum((v-(k==winner))**2 for k,v in p.items())
            for k in KINDS:a['hit'][k]+=int(z['picks'][k]['choice'] in truth[k])
    return {k:{'n':a['n'],'rates':{x:h/a['n'] for x,h in a['hit'].items()},'logloss':a['logloss_sum']/a['n'],'brier':a['brier_sum']/a['n']} for k,a in out.items()}
def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        s=original(races,current,history,now,raw,history_dir,state_path)
        try:s['elite']=main(races,current,history,now,state_path,raw_zip=raw)
        except Exception as e:
            print('Elite unavailable:',type(e).__name__,flush=True);s['elite']={'error':type(e).__name__}
        return s
    return process
