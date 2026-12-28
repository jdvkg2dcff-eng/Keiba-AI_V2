"""Prospective favorite-error audit and bounded independent challengers."""
import math,json,re,hashlib,os,unicodedata,itertools
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import keiba_model_compare as mc
KINDS=mc.KINDS
MODELS=('current','class','class_noise')
TRIALS=30000
MARK='market_audit_v2'
def number(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def limit(x,n):return max(-n,min(n,x))
from keiba_class_evidence import History, classify, ident, key as rawkey, rid, norm, time_sec
def avg(a):return sum(a)/len(a) if a else 0.
def attach(races,current,history,now):
    hh,rr=current
    raw={(rid(rawkey(h)),str(int(h['馬番']))):h for h in hh}
    meta={rid(rawkey(m)):m for m in rr}
    databases={}
    counts={'races':0,'classified':0,'horses':0,'history_matched':0,'career_only':0,'history_missing':0,'opponent_matched':0,'direct_matched':0}
    for r in races:
        k=mc.key(r)
        if k not in meta:continue
        m=meta[k];d=r['date'].replace('-','')
        if d not in databases:databases[d]=History(history,d)
        hist=databases[d]
        counts['races']+=1;c=classify(m);counts['classified']+=int(c['category'] not in ('条件のみ','原資料欠損'))
        rs={str(h['no']):raw[k,str(h['no'])] for h in r['horses'] if (k,str(h['no'])) in raw}
        rivals={ident(h):n for n,h in rs.items() if ident(h)}
        try:
            t=norm(m.get('発走時刻')).replace(':','').zfill(4)
            start=datetime.fromisoformat(r['date']+'T'+t[:2]+':'+t[2:]).replace(tzinfo=mc.JST)
            prestart=now<start and not r.get('completed') and not any(time_sec(h.get('タイム')) is not None or (norm(h.get('着順')).isdigit() and int(norm(h.get('着順')))>0) for h in rs.values())
        except (ValueError,TypeError):prestart=False
        f={}
        for n,h in rs.items():
            z=hist.features(h,m,rivals,prestart=prestart);f[n]=z
            counts['horses']+=1;counts['history_matched']+=int(z['runs']>0)
            counts['career_only']+=int(not z['runs'] and bool(z['career']))
            counts['history_missing']+=int(not z['runs'] and not z['career'])
            counts['opponent_matched']+=int(bool(z['evidence'].get('opponent')))
            counts['direct_matched']+=int(bool(z['evidence'].get('direct')))
        r['class_evidence']={'class_now':c,'horses':f,'prior_race_count':hist.race_count,'history_cutoff':r['date'],'prestart':prestart,'missing_source_rows':len(r['horses'])-len(rs)}
    return counts
def simulate(r, hs, features, seed, shrink):
    w={k:v for k,v in mc.W.items() if k!='weight'}
    def ratings(h,f):
        z=dict(h.get('ratings',{}))
        for key,source in (('klass','class_rating'),('sp','speed_rating'),('time','time_rating')):
            q=f.get(source)
            if q is not None:z[key]=q
            else:z.pop(key,None)
        return z
    evaluated=[ratings(h,f) for h,f in zip(hs,features)]
    scores=np.array([mc.weighted(z,w)+.12*(mc.weighted({**h.get('condition',{}),'body':h.get('condition',{}).get('body',h.get('ratings',{}).get('weight'))},mc.C)-50)+f['adjust'] for h,f,z in zip(hs,features,evaluated)])
    cov=np.array([sum(mc.valid(z.get(k)) for k in w)/len(w) for z in evaluated])
    noise=np.array([9+.45*sum(not mc.valid(z.get(k)) for k in mc.W)+.25*sum(not mc.valid(h.get('condition',{}).get(k)) for k in mc.C) for h,z in zip(hs,evaluated)])
    order=np.argsort(-scores);gap=float(scores[order[0]]-scores[order[1]])
    # Narrow only for well-observed fields, retain shared pace, trouble, starting delays.
    if shrink and min(cov)>=.8 and min(f['runs'] for f in features)>=3 and gap>=5:
        noise*=1-min(.22,gap*.012)
    styles=np.array([-3 if h.get('style')=='front' else 3 if h.get('style')=='close' else 0 for h in hs])
    rng=np.random.default_rng(seed);m=len(hs);win=np.zeros(m,dtype=np.int64); pair=np.zeros((m,m),dtype=np.int64);wide=pair.copy()
    for i in range(0,TRIALS,10000):
        b=min(TRIALS-i,10000)
        v=mc.flow_times(scores,noise,styles,rng,b,r.get('distance',1400),profiles=[h.get('raceflow_profile') or {} for h in hs])
        top=np.argsort(v,axis=1)[:,:3];win+=np.bincount(top[:,0],minlength=m)
        for a,c in ((0,1),(0,2),(1,2)):
            x=np.minimum(top[:,a],top[:,c]);y=np.maximum(top[:,a],top[:,c]);z=np.bincount(x*m+y,minlength=m*m).reshape(m,m);wide+=z
            if c==1:pair+=z
    nos=[str(h['no']) for h in hs]
    f=dict(win={no:float(win[i]/TRIALS) for i,no in enumerate(nos)},pair={mc.pair(nos[i],nos[j]):float(pair[i,j]/TRIALS) for i in range(m) for j in range(i+1,m)},wide={mc.pair(nos[i],nos[j]):float(wide[i,j]/TRIALS) for i in range(m) for j in range(i+1,m)},trials=TRIALS)
    return mc.normalize(f,nos)['picks'],gap
def market(cache,k,nos,now,start):
    try:
        at=datetime.fromtimestamp(float(cache['fetched']),mc.JST)
        if cache['day']!=k[:10] or not 0<=(now-at).total_seconds()<=900 or at>=start:return None
        o=cache['rows'][k]
        if not set(nos)<=set(o):return None
        odds={n:number(o[n]) for n in nos}
        if any(v is None or v<1 for v in odds.values()):return None
        rank={n:1+sum(v<odds[n] for v in odds.values()) for n in nos}
        groups={i:[n for n in nos if rank[n]<=i] for i in (1,2,3)}
        picks={}
        if len(groups[1])==1:picks.update(win=groups[1][0],place=groups[1][0])
        if len(groups[2])==2:picks.update(pair=mc.pair(*groups[2]),wide=mc.pair(*groups[2]))
        return dict(at=at.isoformat(),ranks=rank,picks=picks,top3=groups[3] if len(groups[3])==3 else None)
    except (KeyError,ValueError,TypeError,OverflowError):return None
def outcome(r):
    o=r.get('outcome') or {}
    if not all(o.get(k) for k in ('win','pair','wide')):return None
    top2=set(next(iter(o['pair'])).split('-'));top3={n for p in o['wide'] for n in p.split('-')}
    if len(top2)!=2 or len(top3)!=3:return None
    return {**o,'place':{n:None for n in (top2 if len(r['active'])<=7 else top3)},'top3':top3}
def counter():return dict(n=0,hit=0)
def add(c,hit):c['n']+=1;c['hit']+=int(hit)
def summary(rows):
    models={m:{k:counter() for k in KINDS} for m in (*MODELS,'selected','market','current_matched')}
    rank={};gaps={};top=counter();miss=counter();low=counter();pick_rank={};features=defaultdict(int);settled=market_n=0
    for k,r in rows:
        for f in r['features'].values():
            for x,n in f['evidence'].items():features[x]+=n
            features['jra_history']+=int(f['jra_history'])
        o=outcome(r)
        if not o:continue
        settled+=1
        for m in MODELS:
            for kind in KINDS:add(models[m][kind],r['models'][m][kind]['choice'] in o[kind])
        for kind in KINDS:add(models['selected'][kind],r['choices'][kind]['choice'] in o[kind])
        g=r['gap'];band='0–5' if g<5 else '5–10' if g<10 else '10+'
        add(gaps.setdefault(band,counter()),r['models']['current']['win']['choice'] in o['win'])
        q=r.get('market')
        if not q:continue
        market_n+=1
        for kind,p in q['picks'].items():
            add(models['market'][kind],p in o[kind]);add(models['current_matched'][kind],r['models']['current'][kind]['choice'] in o[kind])
        winner=next(iter(o['win']));f=q['picks'].get('win')
        if f==winner:
            add(miss,r['models']['current']['win']['choice']!=winner)
            add(low,r['ai_ranks'][winner]>3)
        if q['top3'] is not None:add(top,set(q['top3'])==o['top3'])
        for no,n in q['ranks'].items():
            z=rank.setdefault(str(n),{'win':counter(),'place':counter()})
            add(z['win'],no in o['win']);add(z['place'],no in o['place'])
        n=q['ranks'][r['models']['current']['win']['choice']]
        add(pick_rank.setdefault(str(n),counter()),r['models']['current']['win']['choice'] in o['win'])
    return dict(saved=len(rows),settled=settled,market_n=market_n,models=models,rank=rank,pick_rank=pick_rank,gaps=gaps,popular_top3=top,favorite_miss=miss,favorite_below3=low,evidence=dict(features))
def policy(rows,kind,venue=False):
    rows=[(k,r,outcome(r)) for k,r in rows if outcome(r)]
    days=sorted({k[:10] for k,r,o in rows});need=100 if venue else 150
    res=dict(model='current',status='WAIT',n=len(rows),days=len(days),need=need)
    if len(rows)<need or len(days)<10:return res
    cut=days[min(len(days)-5,max(5,int(len(days)*.6)))];tr=[x for x in rows if x[0][:10]<cut];te=[x for x in rows if x[0][:10]>=cut]
    if len(tr)<need//2 or len(te)<need//3:return res
    def diffs(a,m):
        return [(k[:10],int(r['models'][m][kind]['choice'] in o[kind])-int(r['models']['current'][kind]['choice'] in o[kind])) for k,r,o in a]
    m=max(MODELS[1:],key=lambda m:avg([x for d,x in diffs(tr,m)]))
    a=avg([x for d,x in diffs(tr,m)]);ds=diffs(te,m);b=avg([x for d,x in ds]);groups=defaultdict(list)
    for d,x in ds:groups[d].append(x)
    se=math.sqrt(len(groups)/(len(groups)-1)*sum((sum(x)-len(x)*b)**2 for x in groups.values()))/len(ds)
    ok=a>=.03 and b>=.03 and b-2.5*se>0
    return {**res,'model':m if ok else 'current','candidate':m,'status':'ADOPT' if ok else 'BASELINE','train_delta':a,'validation_delta':b,'validation_lower':b-2.5*se,'validation_n':len(te)}
def run(races,current,history,now,state_path,clock=None):
    clock=clock or (lambda:datetime.now(mc.JST))
    coverage=attach(races,current,history,now)
    path=Path(state_path).parent/'model-compare-v1.json'
    if not path.exists():return {'date':now.date().isoformat(),'coverage':coverage,'error':'comparison_state_missing'}
    state=json.loads(path.read_text()); comps=state['records']; audit=state.setdefault(MARK,{'records':{}}); recs=audit['records'];day=now.astimezone(mc.JST).date().isoformat()
    # Continue settlement of prior version without mixing old and new candidates.
    for k,r in state.get('market_audit_v1',{}).get('records',{}).items():
        q=comps.get(k)
        if q and q['active']==r['active'] and q['at']==r['compare_at']:r['outcome']=q.get('outcome')
    for k,r in recs.items():
        q=comps.get(k)
        if q and q['active']==r['active'] and q['at']==r['compare_at']:r['outcome']=q.get('outcome')
    # Freeze day policy using strictly earlier dates only.
    past=[(k,r) for k,r in recs.items() if k[:10]<day]
    venues=sorted({k.split('|')[1] for k,r in past}|{r['venue'] for r in races})
    if audit.get('policy_date')!=day:
        audit['policy_date']=day;audit['policy']={'global':{k:policy(past,k) for k in KINDS},'venues':{v:{k:policy([(x,r) for x,r in past if x.split('|')[1]==v],k,True) for k in KINDS} for v in venues}}
    policies=audit['policy']
    try:cache=json.loads((path.parent/'preview-odds-cache.json').read_text())
    except (OSError,ValueError):cache={}
    # Reuse the existing official odds adapter, never change the ability model from odds.
    if any(mc.key(r) in comps and not r.get('completed') and mc.key(r)[:10]==day and (mc.key(r) not in recs or recs[mc.key(r)]['compare_at']!=comps[mc.key(r)]['at']) for r in races):
        try:
            if cache.get('day')!=day or clock().timestamp()-float(cache.get('fetched',0))>900:
                from auto_preview import market as fetch_market
                cache=fetch_market(path.parent/'preview-odds-cache.json',day)
        except Exception as e:print('Market diagnostic odds unavailable:',type(e).__name__,flush=True)
    
    for r in races:
        k=mc.key(r);q=comps.get(k);hs=mc.runners(r);nos=[str(h['no']) for h in hs]
        if not q or q.get('outcome') or r.get('completed') or k[:10]!=day or q['active']!=nos or not all(n in r.get('class_evidence',{}).get('horses',{}) for n in nos):continue
        if k in recs and recs[k]['compare_at']==q['at']:continue
        try:
            start=mc.timestamp(q['start']);before=clock()
            if not mc.timestamp(q['main_at'])<=mc.timestamp(q['at'])<=before<start or (before-mc.timestamp(q['at'])).total_seconds()>180:continue
            fs=[{x:f[x] for x in ('adjust','effects','runs','evidence','jra_history','class_rating','speed_rating','time_rating')} for n in nos for f in [r['class_evidence']['horses'][n]]]
            seed=int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],'big')
            a,g=simulate(r,hs,fs,seed,False);b,_=simulate(r,hs,fs,seed,True)
            done=clock()
            if done>=start:continue
            models={'current':q['models']['current']['picks'],'class':a,'class_noise':b}
            rank={n:1+sum(v>q['models']['current']['win'][n] for v in q['models']['current']['win'].values()) for n in nos}
            market_row=market(cache,k,nos,done,start)
            choices={}
            for kind in KINDS:
                local=policies['venues'].get(r['venue'],{}).get(kind,{})
                p=local if local.get('status')=='ADOPT' else policies['global'][kind]
                m=p['model']; choices[kind]={**models[m][kind],'model':m,'status':p['status']}
            recs[k]=dict(active=nos,compare_at=q['at'],at=done.isoformat(),start=q['start'],models=models,choices=choices,features=dict(zip(nos,fs)),gap=g,ai_ranks=rank,market=market_row,outcome=None)
        except (ValueError,KeyError,TypeError,OverflowError) as e:print('Market audit race skipped',k,type(e).__name__,flush=True)
    tmp=path.with_suffix('.market.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False,separators=(',',':')));os.replace(tmp,path)
    for r in races:
        k=mc.key(r)
        if k in recs:
            q=recs[k];r['market_audit']={**{x:q[x] for x in ('choices','features','gap','at')},'candidate':q['models']['class'],'candidate_noise':q['models']['class_noise'],'version':2}
    rows=list(recs.items());out=dict(date=day,all=summary(rows),today=summary([(k,r) for k,r in rows if k[:10]==day]),venues={v:summary([(k,r) for k,r in rows if k.split('|')[1]==v]) for v in venues},policy=policies,coverage=coverage,version=2,previous_saved=len(state.get('market_audit_v1',{}).get('records',{})))
    print('Class evidence:',coverage,flush=True)
    print('Market audit v2:',out['all']['saved'],'saved /',out['all']['settled'],'settled /',out['all']['market_n'],'with pre-race odds',flush=True)
    return out
def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:result['market_audit']=run(races,current,history,now,state_path)
        except Exception as e:
            print('Market audit WARNING:',type(e).__name__,flush=True);result['market_audit']={'error':type(e).__name__}
        return result
    return process
