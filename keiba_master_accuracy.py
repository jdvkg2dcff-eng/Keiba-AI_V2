"""Chronological rank candidate and independent prospective audit. No wagering."""
import argparse, json, math, os, re
from pathlib import Path
from datetime import date,datetime,timedelta
from collections import defaultdict
import numpy as np
import keiba_elite_ultra as u
import keiba_long_history as archive
import keiba_jockey_rating as jockey
VERSION='master-rank-v1'
KINDS=('win','place','pair','exacta','wide','trio','trifecta')
MODEL_PATH=Path('.keiba-master/model.json')
FEATURES=tuple(u.NAMES)+('騎手馬コンビ','追い上げ','後退傾向','休養非線形','前走組差','中央出走履歴','中央履歴確認','直近の大敗','同騎手履歴数','体重変化','当日傾向予約列')
D=len(FEATURES)
def norm(x):return u.norm(x)
def softmax(z):
    z=np.asarray(z,float);a=np.exp(np.clip(z-np.max(z),-35,0));return a/a.sum()
def prior():
    w=np.zeros((3,D));w[:,:len(u.NAMES)]=u.PRIOR;return w
def design(x):
    a=np.asarray(x,float);return np.clip(a-a.mean(axis=0),-4,4)
def project(book,rows,m,d):
    x,notes=book.project(rows,m,d);extra=[]
    for h,n in zip(rows,notes):
        past=list(book.hist.get(u.horseid(h),[]));p=past[:12];j=norm(h.get('騎手名'));t=[a['y'] for a in p if j and a.get('jockey')==j];last=p[0] if p else None
        gain=[a['y']-a['early'] for a in p if a.get('early') is not None]
        rest=(datetime.strptime(d,'%Y%m%d')-datetime.strptime(last['day'],'%Y%m%d')).days if last else None
        current=u.classify(m);old=last['class'] if last else {};og=old.get('groups') or [];ng=current.get('groups') or []
        gd=0
        if og and ng and last and last['venue']==norm(m.get('競馬場')) and old.get('divisions') and old.get('divisions')==current.get('divisions'):
            gd=u.clip((min(og)-min(ng))/8)
        central={'札幌','函館','福島','新潟','東京','中山','中京','京都','阪神','小倉'}
        cp=[a for a in past if a['venue'] in central]
        # Absence in NAR history is unknown, not proof of no JRA experience.
        body=u.body(h);oldbody=last.get('body') if last else None
        extra.append([u.shrink(t,4),u.shrink(gain,4),u.shrink([float(v<-.4) for v in gain],4),
            -min(2,abs(math.log(max(1,rest)/28))) if rest is not None else 0,gd,
            u.shrink([a['y'] for a in cp],5),float(bool(cp)),u.shrink([float(a['y']<-.6) for a in p],4),
            min(len(t),5)/5,u.clip((body-oldbody)/20) if body and oldbody else 0,0])
    return design(np.column_stack((x,np.asarray(extra,float)))),notes
def tensor(x,w,market=None,alpha=0.,bias=0.):
    # Conditional first, second and third choice distributions with distinct coefficients.
    z=np.asarray(x)@np.asarray(w).T
    if market is not None:
        log=np.log(np.maximum(market,1e-12));z[:,0]=(1-alpha)*z[:,0]+alpha*log
        z[:,1:]=(1-alpha*.5)*z[:,1:]+alpha*.5*log[:,None]
    z[:,0]+=bias
    p=[softmax(z[:,i]) for i in range(3)]
    a,b,c=p;n=len(a);mask=~np.eye(n,dtype=bool)
    ab=np.where(mask,a[:,None]*b[None,:]/np.maximum(1-b[:,None],1e-15),0)
    good=mask[:,:,None]&mask[:,None,:]&mask[None,:,:]
    t=np.where(good,ab[:,:,None]*c[None,None,:]/np.maximum(1-c[:,None,None]-c[None,:,None],1e-15),0)
    t/=t.sum()
    return t
def fromwin(p):
    p=np.asarray(p,float);x=np.log(np.maximum(p,1e-12))[:,None];return tensor(x,np.ones((3,1)))
def maps(t,ids):
    from itertools import combinations,permutations
    n=len(ids);a=t.sum(axis=(1,2));b=t.sum(axis=(0,2));c=t.sum(axis=(0,1));ab=t.sum(axis=2)
    def k(ix,sort=False):
        vals=[ids[i] for i in ix];return '-'.join(sorted(vals,key=int) if sort else vals)
    out={'win':dict(zip(ids,map(float,a))),'place':dict(zip(ids,map(float,a+b+(c if n>=8 else 0)))),'pair':{},'exacta':{},'wide':{},'trio':{},'trifecta':{}}
    wide=t.sum(axis=0)+t.sum(axis=1)+t.sum(axis=2);wide+=wide.T.copy()
    for i,j in combinations(range(n),2):out['pair'][k((i,j),True)]=float(ab[i,j]+ab[j,i]);out['wide'][k((i,j),True)]=float(wide[i,j])
    for i,j in permutations(range(n),2):out['exacta'][k((i,j))]=float(ab[i,j])
    for ix in combinations(range(n),3):out['trio'][k(ix,True)]=float(sum(t[v] for v in permutations(ix)))
    for ix in permutations(range(n),3):out['trifecta'][k(ix)]=float(t[ix])
    return out
def picks(t,ids):
    q=maps(t,ids);return {k:{'choice':max(a,key=a.get),'p':float(max(a.values()))} for k,a in q.items()}
def truth(order,ids):
    from itertools import combinations
    a,b,c=[ids[i] for i in order[:3]]
    s=lambda v:'-'.join(sorted(v,key=int))
    return dict(win=[a],place=[a,b]+([c] if len(ids)>=8 else []),pair=[s([a,b])],exacta=[a+'-'+b],wide=[s(v) for v in combinations([a,b,c],2)],trio=[s([a,b,c])],trifecta=[a+'-'+b+'-'+c])
def gradient(x,order,w):
    G=np.zeros_like(w);left=list(range(len(x)))
    for stage,i in enumerate(order[:3]):
        p=softmax(x[left]@w[stage]);G[stage]=p@x[left]-x[i];left.remove(i)
    return G
def fit_archive(root,cutoff):
    # End of training is 60 days before cutoff; last 60 days are untouched test.
    cut=(cutoff-timedelta(days=60)).strftime('%Y%m%d');end=cutoff.strftime('%Y%m%d');book=u.Book()
    w=prior();local={};counts=defaultdict(int);n=0;test=0;days=set();loaded=[];missing=[];loss=defaultdict(lambda:[0,0.,0.]);total=0
    # Stream months: no all-history matrix or deep copy. Prune retired horses annually.
    expected=list(archive.months(end[:6]))
    for month in expected:
        p=root/'raw'/(month+'.zip')
        if not p.is_file():missing.append(month);continue
        try:byday=u.group_source([archive.read_month(p.read_bytes(),month)],end)
        except (ValueError,OSError,KeyError) as e:missing.append(month);print('master archive skipped',month,type(e).__name__,flush=True);continue
        if not byday:missing.append(month);continue
        loaded.append(month)
        for d in sorted(byday):
            pending=[];gg=[];lg=defaultdict(list)
            for key,m,rows in byday[d]:
                try:
                    x,notes=project(book,rows,m,d);order=sorted(range(len(rows)),key=lambda i:u.rank(rows[i]))
                    obs=book.observe(rows,m,d);pending.extend(obs)
                    if sum(a['runs']>0 for a in notes)<len(rows)/2:continue
                    v=key[1];total+=1
                    if d<cut:
                        gg.append(gradient(x,order,w));lg[v].append(gradient(x,order,local.get(v,w)));n+=1
                    else:
                        # test ranking log loss and winner hit, without updating coefficients.
                        if n<100:continue
                        test+=1;days.add(d)
                        for name,ww in [('long',w),('early',np.tile(np.pad(u.EARLY,(0,D-len(u.EARLY))),(3,1)))]:
                            z=x@ww.T;left=list(range(len(x)));ll=0
                            for st,i in enumerate(order[:3]):
                                pp=softmax(z[left,st]);ll-=math.log(max(1e-12,pp[left.index(i)]));left.remove(i)
                            a=loss[name];a[0]+=1;a[1]+=int(np.argmax(z[:,0])==order[0]);a[2]+=ll/3
                except (ValueError,KeyError,TypeError,ArithmeticError):continue
            if gg:
                lr=.025;w-=lr*(np.mean(gg,axis=0)+.02*(w-prior()));w=np.clip(w,-4,4)
                for v,g in lg.items():
                    old=local.get(v,w.copy());local[v]=np.clip(old-.025*(np.mean(g,axis=0)+.10*(old-w)),-4,4);counts[v]+=len(g)
            book.apply(pending)
        if month.endswith('12'):
            limit=str(int(month[:4])-4)+'0101'
            for i,h in list(book.hist.items()):
                if h and h[0]['day']<limit:book.hist.pop(i,None);book.elo.pop(i,None)
        print('master archive',month,'train',n,'test',test,flush=True)
    stats={k:{'n':a[0],'win_hit':a[1]/a[0],'rank_logloss':a[2]/a[0]} for k,a in loss.items() if a[0]}
    eligible=n>=1000 and test>=150 and len(days)>=10 and stats.get('long',{}).get('rank_logloss',99)<stats.get('early',{}).get('rank_logloss',0)
    return dict(version=VERSION,cutoff=cutoff.isoformat(),train_end=cut,months=loaded,missing=missing,train=n,test=test,test_days=len(days),stats=stats,status='SHADOW' if eligible else 'WAIT_OR_KEEP',w=w.tolist(),local={v:a.tolist() for v,a in local.items() if counts[v]>=300},local_counts=dict(counts))
def read_model(now,path=MODEL_PATH):
    try:
        m=json.loads(path.read_text());w=np.asarray(m['w'],float)
        if m['version']!=VERSION or m['status']!='SHADOW' or not 0<=(now.date()-date.fromisoformat(m['cutoff'])).days<=93 or w.shape!=(3,D) or not np.isfinite(w).all():return None
        return m
    except (OSError,ValueError,KeyError,TypeError):return None
# Independent 29-year candidate; never replaces the rolling training cache.
def read_full_history(now,path=None):
    import hashlib
    if path is None:path=Path(__file__).resolve().with_name('keiba_master_29y.json')
    try:
        raw=path.read_bytes();m=json.loads(raw)
        expected=list(archive.months('202701'))
        if m['version']!=VERSION or m['status']!='SHADOW' or m['cutoff']!='2027-01-01' or m['missing'] or m['months']!=expected:return None
        if not 0<=(now.date()-date.fromisoformat(m['cutoff'])).days<=93:return None
        if m['train']<1000 or m['test']<150 or m['test_days']<10:return None
        if not m['stats']['long']['rank_logloss']<m['stats']['early']['rank_logloss']:return None
        for w in [m['w'],*m['local'].values()]:
            a=np.asarray(w,float)
            if a.shape!=(3,D) or not np.isfinite(a).all():return None
        m['candidate_id']='long29_'+hashlib.sha256(raw).hexdigest()[:16]
        return m
    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError):return None

def full_history_picks(model,x,ids,venue):
    name=model['candidate_id'];w=np.asarray(model['w'])
    out={name:picks(tensor(x,w),ids)}
    if venue in model['local']:
        out[name+'_local']=picks(tensor(x,np.asarray(model['local'][venue])),ids)
    return out

def actual(state,key,rec):
    try:
        e=state['elite_pro_v2']['records'][key];r=e['result'];ids=rec['active'];f=state['forecasts'][key]
        a,b,c=map(datetime.fromisoformat,(rec['source_at'],rec['at'],rec['start']))
        if not a<=b<c or (b-a).total_seconds()>900 or c.astimezone(u.JST).date().isoformat()!=key[:10]:return None
        if not u.verified(e) or set(ids)!=set(e['active']) or set(ids)!=set(map(str,f['final_active'])):return None
        o=state['outcomes'][key]
        for k in ('win','pair','wide'):
            if set(r[k])!={a.split(':',1)[1] for a,v in o.items() if a.startswith(k+':') and type(v) is int and v>0}:return None
        a=r['win'][0];b=next(iter(set(r['pair'][0].split('-'))-{a}));c=next(iter({n for v in r['wide'] for n in v.split('-')}-{a,b}))
        result=truth([ids.index(a),ids.index(b),ids.index(c)],ids)
        if set((e.get('payouts') or {}).get('place',{}))!=set(result['place']):result.pop('place')
        return result
    except (KeyError,TypeError,ValueError,StopIteration,AttributeError):return None
def summary(v):
    if not v:return {'n':0,'rate':None,'brier':None,'logloss':None}
    p=np.array([a[1] for a in v]);y=np.array([a[2] for a in v]);z=np.clip(p,1e-8,1-1e-8)
    return dict(n=len(v),rate=float(y.mean()),brier=float(np.mean((p-y)**2)),logloss=float(-np.mean(y*np.log(z)+(1-y)*np.log(1-z))))
def lower(v):
    if not v:return 0.
    n=len(v);p=sum(a[2] for a in v)/n;z=1.96
    wilson=(p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
    cl=u.cluster_lower([(a[0],a[2]) for a in v]);return max(0.,min(wilson,cl if cl is not None else 0.))
def evaluate(records,state,today):
    cut=(date.fromisoformat(today)-timedelta(days=30)).isoformat();select_end=(date.fromisoformat(today)-timedelta(days=60)).isoformat();train=defaultdict(list);test=defaultdict(list);bands=defaultdict(list);grades=defaultdict(list);failures=defaultdict(lambda:[0,0]);totals=defaultdict(list);rider_pairs=defaultdict(list)
    for key,r in records.items():
        day=key[:10];venue=key.split('|')[1]
        if day>=today or r.get('version')!=VERSION:continue
        result=actual(state,key,r)
        if not result:continue
        for kind,win in result.items():
            base=r['models']['control'][kind]
            b=(day,base['p'],int(base['choice'] in win))
            for model,picks_ in r['models'].items():
                z=picks_[kind];a=(day,z['p'],int(z['choice'] in win));totals[(model,kind)].append(a)
                band=min(9,int(10*z['p']));bands[(venue,kind,model,band)].append(a)
                if model!=jockey.BASE and model!='control' and day<cut:(train if day<select_end else test)[(venue,kind,model)].append((a,b))
                if model in jockey.CANDIDATES and jockey.BASE in r['models'] and select_end<=day<cut:
                    ab=r['models'][jockey.BASE][kind];rider_pairs[(venue,kind,model)].append((a,(day,ab['p'],int(ab['choice'] in win))))
            z=r.get('published',{}).get(kind)
            if z:
                y=int(z['choice'] in win)
                if z.get('grade') in ('A','S'):grades[(kind,z['grade'])].append((day,z['p'],y))
                for label in r.get('context',[]):
                    f=failures[(kind,label)];f[0]+=1;f[1]+=1-y
    policies={}
    for venue,kind in {(k[0],k[1]) for k in train}:
        choices=[]
        for key,rows in train.items():
            if key[:2]!=(venue,kind) or len(rows)<100 or len({a[0] for a,b in rows})<10:continue
            a,b=zip(*rows);aa,bb=summary(a),summary(b)
            choices.append((aa['rate']-bb['rate']+.2*(bb['logloss']-aa['logloss']),key))
        if not choices:continue
        _,key=max(choices);rows=test.get(key,[]);a=[x for x,b in rows];b=[b for x,b in rows];aa,bb=summary(a),summary(b)
        lo=u.cluster_lower([(x[0],x[2]-y[2]) for x,y in rows]) if rows else None
        ok=len(rows)>=100 and len({x[0] for x in a})>=10 and lo is not None and lo>0 and aa['brier']<=bb['brier'] and aa['logloss']<=bb['logloss']
        ablation=None
        if key[2] in jockey.CANDIDATES:
            rp=rider_pairs.get(key,[]);ra=[a for a,b in rp];rb=[b for a,b in rp];sa,sb=summary(ra),summary(rb)
            rl=u.cluster_lower([(a[0],a[2]-b[2]) for a,b in rp]) if rp else None
            rider_ok=len(rp)>=100 and len({a[0] for a in ra})>=10 and rl is not None and rl>0 and sa['logloss']<=sb['logloss'] and sa['brier']<=sb['brier']
            ok=ok and rider_ok;ablation={'candidate':sa,'base':sb,'lower':rl,'passed':rider_ok}
        policies[(venue,kind)]={'jockey_ablation':ablation,'model':key[2],'status':'ADOPT' if ok else 'KEEP' if len(rows)>=100 else 'WAIT','test':aa,'control':bb,'delta_lower':lo}
    return policies,bands,{'comparison':{m:{k:summary(a) for (mm,k),a in totals.items() if mm==m} for m,k in totals},'grades':{k:{g:summary(grades[(k,g)]) for g in ('A','S')} for k in KINDS},'failures':[{'kind':k,'condition':c,'n':a[0],'miss':a[1]} for (k,c),a in sorted(failures.items())]}
def grade(a,p,today):
    # Calibration is separate from model selection: old sample vs most recent independent 30d.
    cut=(date.fromisoformat(today)-timedelta(days=30)).isoformat();tr=[v for v in a if v[0]<cut];te=[v for v in a if v[0]>=cut]
    if len(tr)<100 or len(te)<40 or min(len({v[0] for v in tr}),len({v[0] for v in te}))<5:return 'WAIT',None,len(te),None
    lo=min(lower(tr),lower(te))
    # Estimate a shrunken calibration offset from training only; check on later cases.
    off=(sum(y-q for _,q,y in tr))/(len(tr)+40)
    adjusted=[(d,max(0.,min(1.,q+off)),y) for d,q,y in te]
    v0,v1=summary(te),summary(adjusted)
    calibrated=max(0.,min(1.,p+off)) if v1['brier']<v0['brier'] and v1['logloss']<=v0['logloss'] else None
    return ('S' if min(lo,p)>=.8 else 'A' if min(lo,p)>=.7 else 'B'),lo,len(te),calibrated
def run(races,current,history,now,state_path):
    path=Path(state_path);state=json.loads(path.read_text());root=state.setdefault('master_accuracy_v1',{'records':{}});records=root['records'];iso=now.astimezone(u.JST).date().isoformat();day=iso.replace('-','')
    policies,bands,report=evaluate(records,state,iso);model=read_model(now.astimezone(u.JST));report['archive']={k:v for k,v in model.items() if k not in ('w','local')} if model else {'status':'WAIT','reason':'長期学習済み候補未取得・基準維持'}
    if model is None:
        try:
            a=json.loads(MODEL_PATH.read_text())
            if a.get('version')==VERSION:report['archive']={k:v for k,v in a.items() if k not in ('w','local')}
        except (ValueError,OSError,TypeError):pass
    full_model=read_full_history(now.astimezone(u.JST))
    if full_model:
        report['archive_short']=report['archive']
        report['archive']={k:v for k,v in full_model.items() if k not in ('w','local')}
        report['archive']['source']='MyDrive 1998-2026 (fixed independent candidate)'
    report['policies']=[{'venue':v,'kind':k,**p} for (v,k),p in policies.items()]
    # Only use current snapshot before start. Reconstruct past features from existing input history.
    if not any(r.get('date')==iso and not r.get('completed') for r in races):return report
    book,jbook=jockey.build(history,day);meta={};raw=defaultdict(dict)
    for m in current[1]:
        try:meta[u.key(m)]=m
        except (KeyError,ValueError,TypeError):pass
    for h in current[0]:
        try:raw[u.key(h)][str(int(h['馬番']))]=h
        except (KeyError,ValueError,TypeError):pass
    try:cache=json.loads((path.parent/'preview-odds-cache.json').read_text())
    except (OSError,ValueError):cache={}
    for r in races:
        if r.get('date')!=iso or r.get('completed'):continue
        try:
            key=(day,r['venue'],int(r['race']));rid=u.rid(key);e=r['elite'];ids=e['active'];start=datetime.fromisoformat(e['start']);clock=datetime.now(u.JST);source=datetime.fromisoformat(e['source_at'])
            if not source<=clock<start or (clock-source).total_seconds()>900 or e.get('low_coverage') or e['model'].startswith('reference_'):continue
            if set(ids)!={str(h['no']) for h in r['horses'] if not h.get('cancelled')}:continue
            rows=[raw[key][n] for n in ids];m=meta[key]
            if any(u.rank(h) or u.time_sec(h.get('タイム')) or u.scratch(h) for h in rows):continue
            x,notes=project(book,rows,m,day);p=np.array([e['live_win'][n] for n in ids])
            control=picks(fromwin(p),ids)
            for k in u.KINDS:
                a=e['picks'][k];control[k]={'choice':a['choice'],'p':float(a['p'])}
            models={'control':control,'early_proxy':picks(tensor(x,np.tile(np.pad(u.EARLY,(0,D-len(u.EARLY))),(3,1))),ids)}
            rider_details=[jbook.assess(book,h,m,day) for h in rows]
            variants=jockey.scores(p,rider_details)
            if variants:
                models[jockey.BASE]=picks(fromwin(p),ids)
                for name,adjusted in variants.items():models[name]=picks(fromwin(adjusted),ids)
            # Original frozen forecast is preserved independently when available.
            old=e.get('baseline_win')
            if old and set(old)==set(ids):models['legacy_proxy']=picks(fromwin([old[n] for n in ids]),ids)
            market=u.market_vector(cache,rid,ids,clock,start)
            if market:
                mp,at=market;models['market']=picks(fromwin(mp),ids)
                models['market_blend']=picks(fromwin(softmax(.5*np.log(np.maximum(p,1e-12))+.5*np.log(mp))),ids)
            # Today bias candidate uses only complete earlier races visible in this pre-start snapshot.
            observed=[]
            for kk,mm in meta.items():
                if kk[:2]!=key[:2] or kk==key or mm.get('馬場')!=m.get('馬場'):continue
                st=u.starttime(iso,mm);rr=[h for h in raw[kk].values() if not u.scratch(h)]
                if not st or not st<source or not any(z.get('completed') and z.get('date')==iso and z.get('venue')==kk[1] and str(z.get('race'))==str(kk[2]) for z in races) or not 5<=len(rr)<=24 or sorted(u.rank(h) or 0 for h in rr)!=list(range(1,len(rr)+1)):continue
                winner=next(h for h in rr if u.rank(h)==1);ep=u.earlypos(winner,mm)
                if ep is not None:observed.append(ep)
            if model:
                w=np.asarray(model['w']);local=np.asarray(model['local'].get(r['venue'],model['w']))
                models['long']=picks(tensor(x,w),ids)
                if r['venue'] in model['local']:models['long_local']=picks(tensor(x,local),ids)
                if market:models['long_market']=picks(tensor(x,local,mp,.5),ids)
                if len(observed)>=3:
                    styles=np.array([1 if n['style']=='逃げ・先行' else -1 if n['style']=='差し・追込' else 0 for n in notes]);bias=.3*sum(observed)/(len(observed)+5)
                    models['long_today_bias']=picks(tensor(x,local,bias=bias*styles),ids)
            if full_model:
                models.update(full_history_picks(full_model,x,ids,r['venue']))
            published={}
            for k,z in control.items():
                policy=policies.get((r['venue'],k),{});name=policy.get('model') if policy.get('status')=='ADOPT' and policy.get('model') in models else 'control'
                v=models[name][k];g,lo,n,cal=grade(bands[(r['venue'],k,name,min(9,int(v['p']*10)))],v['p'],iso)
                if sum(n0['runs']>=3 for n0 in notes)<.8*len(notes):g='WAIT'
                published[k]={**v,'model':name,'grade':g,'lower':lo,'n':n,'calibrated':cal}
            done=datetime.now(u.JST)
            if done>=start or (done-source).total_seconds()>900:continue
            ctx=['馬場:'+str(m.get('馬場')),'クラス:'+str(u.classify(m)['label']),'競馬場:'+r['venue'],'先行競合:'+str(sum(n['style']=='逃げ・先行' for n in notes)),'当日傾向:'+('観測あり' if len(observed)>=3 else '不足')]
            rec=dict(version=VERSION,at=done.isoformat(),source_at=source.isoformat(),start=start.isoformat(),active=ids,models=models,published=published,context=ctx,market_at=market[1] if market else None,jockey_details=dict(zip(ids,rider_details)),archive_cutoff=model['cutoff'] if model else None,archive29_id=full_model['candidate_id'] if full_model else None,archive29_cutoff=full_model['cutoff'] if full_model else None)
            records[rid]=rec;r['master_accuracy']=rec
        except (KeyError,ValueError,TypeError,ArithmeticError,IndexError) as exc:print('Master race skip',type(exc).__name__,flush=True)
    u.atomic(path,state);return report
def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        try:result['master_accuracy']=run(races,current,history,now,state_path)
        except Exception as exc:
            print('Master accuracy fallback:',type(exc).__name__,flush=True);result['master_accuracy']={'status':'KEEP','error':type(exc).__name__}
        return result
    return process
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=Path('.keiba-history'));p.add_argument('--cutoff',type=date.fromisoformat,default=archive.today().replace(day=1));p.add_argument('--out',type=Path,default=MODEL_PATH);a=p.parse_args()
    if a.cutoff>archive.today().replace(day=1) or a.cutoff.day!=1:raise ValueError('closed months only')
    archive.import_existing(a.archive,[Path('.race-cache')],a.cutoff.strftime('%Y%m'))
    model=fit_archive(a.archive,a.cutoff);a.out.parent.mkdir(parents=True,exist_ok=True)
    if model['status']=='SHADOW' or not a.out.exists():u.atomic(a.out,model)
    else:print('Existing artifact retained; new candidate did not pass historical screen',flush=True)
    print('MASTER',model['status'],model['train'],model['test'],flush=True)
