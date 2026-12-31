"""Venue-local prospective calibration for the existing ELITE ULTRA v5 ledger."""
import math,json
from collections import defaultdict
from datetime import date,datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from keiba_elite_ultra import verified, model_rows, cluster_lower, atomic
JST=ZoneInfo('Asia/Tokyo')
KINDS=('win','place','pair','wide')
VERSION='accuracy-first-v4'
DIRECT='research_place_direct_v1'
MODELS=('prior','early','linear','nonlinear','ensemble','final_control','legacy','research_pace','research_local','research_market','research_blend','research_tree','research_pace_v2',DIRECT)
MARKET_MODELS={'research_market','research_blend'}
WINDOW=120
TEST_DAYS=30
MIN_TRAIN=60
MIN_TEST=30
MIN_DAYS=5
# Separate probability bands: high-confidence forecasts must earn their own validation.
def band(p):return '95-100' if p>=.95 else '90-95' if p>=.90 else '80-90' if p>=.80 else '50-80' if p>=.50 else '0-50'
def prob(p):return type(p) in (int,float) and math.isfinite(p) and 0<=p<=1
def stamp(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError('timezone')
    return t
def pred_ok(r):
    try:
        a,b,c=map(stamp,(r['source_at'],r['at'],r['start']))
        return (r.get('research_version')=='elite-ultra-v5' and not r.get('low_coverage')
                and a<=b<c and (b-a).total_seconds()<=900 and isinstance(r.get('model'),str)
                and not r['model'].startswith('reference_'))
    except (TypeError,ValueError,KeyError):return False
def settled(key,r,state,today):
    try:
        d,v,num=key.split('|')
        if d>=today or not pred_ok(r) or not verified(r):return False
        if stamp(r['start']).astimezone(JST).date().isoformat()!=d:return False
        f=state['forecasts'][key]
        if set(map(str,f['final_active']))!=set(r['active']):return False
        o=state['outcomes'][key]
        for kind in ('win','pair','wide'):
            if {k.split(':',1)[1] for k in o if k.startswith(kind+':')}!=set(r['result'][kind]):return False
        # Official place payouts, if stored, must agree with derived finishing positions.
        place=r.get('payouts',{}).get('place')
        return not place or set(place)==set(r['result']['place'])
    except (TypeError,ValueError,KeyError,AttributeError):return False
def kind_key(k,r):
    return ('place2' if len(r.get('active',[]))<=7 else 'place3') if k=='place' else k

def official_place_ok(r):
    try:
        p=r['payouts']['place']
        return bool(p) and set(p)==set(r['result']['place']) and all(type(v) is int and v>0 for v in p.values())
    except (KeyError,TypeError,AttributeError):return False

def group_rows(state,today):
    first=(date.fromisoformat(today[:7]+'-01')-timedelta(days=WINDOW)).isoformat()
    groups=defaultdict(list);summary=defaultdict(list);pairs=defaultdict(list);issued=defaultdict(list);contexts=defaultdict(list);context_pairs=defaultdict(list)
    for key,r in state.get('elite_pro_v2',{}).get('records',{}).items():
        if key[:10]<first or not settled(key,r,state,today):continue
        d,venue,_=key.split('|')
        models=model_rows(r)
        for k in KINDS:
            if k=='place' and not official_place_ok(r):continue
            kk=kind_key(k,r)
            x=r.get('picks',{}).get(k,{})
            p=x.get('p');c=x.get('choice')
            if not prob(p) or not isinstance(c,str):continue
            if len(c.split('-'))!=(1 if k in ('win','place') else 2) or not set(c.split('-'))<=set(r['active']):continue
            y=int(c in r['result'][k]);row=(d,float(p),y)
            groups[(venue,r['model'],kk,band(p))].append(row)
            summary[(venue,k)].append(row)
            dimensions=context(r)
            for axis,value in dimensions.items():contexts[(venue,kk,r['model'],axis,value)].append(row)
            z=r.get('accuracy_first',{}).get('picks',{}).get(k,{})
            if r.get('accuracy_first',{}).get('version') in ('accuracy-first-v2','accuracy-first-v3',VERSION) and r['accuracy_first'].get('at')==r['at'] and z.get('status')=='ADOPT' and z.get('choice') and z.get('base_choice')==c:
                issued[(venue,k)].append((d,int(z['choice'] in r['result'][k]),y))
            for m in MODELS:
                candidate=valid_pick(models,r,m,k)
                if not candidate:continue
                cp,cc=candidate
                cy=int(cc in r['result'][k])
                groups[(venue,'candidate:'+m,kk,band(cp))].append((d,cp,cy))
                pairs[(venue,kk,r['model'],m)].append((d,cp,cy,float(p),y))
                for axis,value in dimensions.items():context_pairs[(venue,kk,r['model'],m,axis,value)].append((d,cy-y))
    return groups,summary,pairs,issued,contexts,context_pairs

def valid_pick(models,r,m,k):
    try:
        if m==DIRECT:
            if k!='place':return None
            x=r['accuracy_direct_pick'];p=x['p'];c=x['choice']
            return (float(p),c) if x.get('version')=='place-direct-v1' and prob(p) and c in r['active'] else None
        if m in MARKET_MODELS and not stamp(r['source_at'])-timedelta(minutes=15)<=stamp(r['market_at'])<=stamp(r['at'])<stamp(r['start']):return None
        x=models[m]['picks'][k];p=x['p'];c=x['choice']
        if prob(p) and isinstance(c,str):return float(p),c
    except (TypeError,KeyError,ValueError):pass
    return None

def context(r):
    meta=r.get('meta') or {};extra=r.get('accuracy_context') or {};out={}
    try:
        d=float(meta.get('distance'))
        if math.isfinite(d) and d>0:out['距離']='短距離' if d<=1200 else '中距離' if d<=1800 else '長距離'
    except (TypeError,ValueError):pass
    for key,label in [('going','馬場'),('class','クラス')]:
        v=meta.get(key)
        if isinstance(v,str) and v.strip():out[label]=v.strip()
    n=len(r.get('active',[]))
    if n>=5:out['頭数']='5〜7' if n<=7 else '8〜11' if n<=11 else '12以上'
    for key,label in [('transfer','転入馬比率'),('pace','先行競合'),('coverage','過去走充足')]:
        v=extra.get(key)
        if isinstance(v,str) and v:out[label]=v
    return out

def context_veto(rows,today):
    cut,end=split_month(today);out={}
    for key,a in rows.items():
        te=[(d,v) for d,v in a if cut<=d<end]
        if len(te)<40 or len({d for d,v in te})<5:continue
        delta=sum(v for d,v in te)/len(te)
        upper=cluster_lower([(d,-v) for d,v in te])
        # Conservative veto only: if losses exceed gains consistently.
        if delta<-.05 and upper is not None and upper>0:out[key]={'n':len(te),'delta':delta}
    return out

def context_audit(rows,venue,k,model,r):
    result=[]
    for axis,value in context(r).items():
        a=metrics(rows.get((venue,k,model,axis,value),[]))
        if a['n']>=20 and a['days']>=5:
            result.append({'axis':axis,'value':value,**a})
    return result

def split_month(today):
    end=today[:7]+'-01'
    cut=(date.fromisoformat(end)-timedelta(days=1)).isoformat()[:7]+'-01'
    return cut,end

def paired_metrics(rows):
    c=metrics([(d,p,y) for d,p,y,b,q in rows])
    b=metrics([(d,b,q) for d,p,y,b,q in rows])
    return c,b

def select_models(pairs,today):
    # Monthly cutoff: train before last full month; test exactly last full month.
    cut,end=split_month(today);pool=defaultdict(list);out={}
    for (venue,k,base_model,m),rows in pairs.items():
        tr=[r for r in rows if r[0]<cut];te=[r for r in rows if cut<=r[0]<end]
        ca,ba=paired_metrics(tr)
        if ca['n']<100 or ca['days']<8:continue
        gain=ca['rate']-ba['rate']
        if gain<=0 or ca['brier']>ba['brier'] or ca['logloss']>ba['logloss']:continue
        pool[(venue,k,base_model)].append((gain,ba['brier']-ca['brier'],m,tr,te))
    for vk,options in pool.items():
        _,_,m,tr,te=max(options,key=lambda t:t[:3])
        c,b=paired_metrics(te)
        z=dict(status='WAIT',model=m,train_n=len(tr),test_n=len(te),candidate=c,baseline=b,test_from=cut,test_end=end)
        if c['n']>=50 and c['days']>=5:
            # Day-cluster lower bound: do not assume races on the same day are independent.
            lower=cluster_lower([(d,float(y-q)) for d,p,y,b,q in te])
            z['hit_lower']=lower
            z['status']='ADOPT' if lower is not None and lower>0 and c['brier']<=b['brier'] and c['logloss']<=b['logloss'] else 'KEEP'
        out[vk]=z
    return out

def clamp(p):return min(.999,max(.001,p))
def logit(p):p=clamp(p);return math.log(p/(1-p))
def sigmoid(q):return 1/(1+math.exp(-q))
def shift(p,b):return sigmoid(logit(p)+b)
def fit(rows):
    # Penalized one-parameter calibration. Zero shift is the regularization anchor.
    lo,hi=-4.,4.
    for _ in range(48):
        mid=(lo+hi)/2
        g=sum(shift(p,mid)-y for _,p,y in rows)+5*mid
        if g>0:hi=mid
        else:lo=mid
    return (lo+hi)/2
def metrics(rows,b=None):
    ps=[p if b is None else shift(p,b) for _,p,y in rows]
    ys=[y for _,p,y in rows];n=len(ys)
    if not n:return dict(n=0,days=0,hit=0,rate=None,mean_p=None,brier=None,logloss=None)
    return dict(n=n,days=len({d for d,_,_ in rows}),hit=sum(ys),rate=sum(ys)/n,mean_p=sum(ps)/n,
                brier=sum((p-y)**2 for p,y in zip(ps,ys))/n,
                logloss=-sum(y*math.log(clamp(p))+(1-y)*math.log(1-clamp(p)) for p,y in zip(ps,ys))/n)
def decision(rows,today):
    cut=(date.fromisoformat(today)-timedelta(days=TEST_DAYS)).isoformat()
    train=[r for r in rows if r[0]<cut];test=[r for r in rows if r[0]>=cut]
    a=metrics(train);b=metrics(test)
    out=dict(status='WAIT',train=a,test_raw=b,test_adjusted=None,shift=None)
    if a['n']<MIN_TRAIN or b['n']<MIN_TEST or min(a['days'],b['days'])<MIN_DAYS:return out
    delta=fit(train)
    c=metrics(test,delta);out['test_adjusted']=c
    # No optimistic upward adjustments; adopt only lower-risk correction with
    # better held-out Brier AND log loss. Otherwise keep raw visibly unverified.
    if delta<0 and c['brier']<b['brier']-.0005 and c['logloss']<b['logloss']-.001:
        # Keep the exact train-fitted coefficient (do not refit using validation).
        out.update(status='CALIBRATED',shift=delta)
    else:out['status']='KEEP'
    return out
def summary_rows(groups):
    result={}
    for (v,k),rows in sorted(groups.items()):
        raw=metrics(rows);high=metrics([r for r in rows if r[1]>=.9])
        result.setdefault(v,{})[k]={'all':raw,'high':high}
    return result
def annotate(r,policies,selection,contexts,veto,today,now):
    e=r.get('elite') or {}
    if r.get('completed') or r.get('date')!=today or not pred_ok(e):return
    try:
        a,b,c=map(stamp,(e['source_at'],e['at'],e['start']))
        if not a<=b<=now<c or (now-a).total_seconds()>900:return
    except (TypeError,KeyError,ValueError):return
    ids={str(h['no']) for h in r.get('horses',[]) if not h.get('cancelled')}
    if ids!=set(e.get('active',[])):return
    picks={};models=model_rows(e)
    for k in KINDS:
        kk=kind_key(k,e)
        x=e.get('picks',{}).get(k,{});p=x.get('p');choice=x.get('choice')
        if not prob(p) or not isinstance(choice,str):continue
        parts=choice.split('-');need=1 if k in ('win','place') else 2
        if len(parts)!=need or len(set(parts))!=need or not set(parts)<=ids:continue
        base_choice=choice;base_p=p;base_model=e['model'];sel=selection.get((r['venue'],kk,base_model),{})
        m=sel.get('model');candidate=valid_pick(models,e,m,k) if sel.get('status')=='ADOPT' else None
        blocked=[{'axis':axis,'value':value,**veto[(r['venue'],kk,base_model,m,axis,value)]} for axis,value in context(e).items() if (r['venue'],kk,base_model,m,axis,value) in veto] if candidate else []
        selected=bool(candidate) and not blocked
        if selected:p,choice=candidate
        key='candidate:'+m if selected else base_model
        pol=policies.get((r['venue'],key,kk,band(p)),{'status':'WAIT','train':metrics([]),'test_raw':metrics([]),'shift':None})
        adjusted=shift(p,pol['shift']) if pol['status']=='CALIBRATED' else None
        picks[k]={'choice':choice,'target':kk,'raw':p,'adjusted':adjusted,'status':pol['status'],
                  'band':band(p),'train_n':pol['train']['n'],'test_n':pol['test_raw']['n'],
                  'test_rate':pol['test_raw']['rate'],'base_choice':base_choice,'base_raw':base_p,
                  'model':m if selected else base_model,'selection':'ADOPT' if selected else ('CONTEXT_KEEP' if blocked else ('UNAVAILABLE' if sel.get('status')=='ADOPT' else sel.get('status','WAIT'))),
                  'context_veto':blocked,'context_audit':context_audit(contexts,r['venue'],kk,base_model,e),
                  'paired_test_n':sel.get('test_n',0),'paired_rate':sel.get('candidate',{}).get('rate') if selected else None,
                  'paired_base_rate':sel.get('baseline',{}).get('rate') if selected else None}
    r['track_calibration']={'version':VERSION,'start':e['start'],'at':e['at'],'source_at':e['source_at'],'model':e['model'],'active':sorted(ids,key=int),'picks':picks}
def run(races,now,state_path,clock=None):
    state=json.loads(Path(state_path).read_text(encoding='utf8'))
    today=now.astimezone(JST).date().isoformat()
    groups,summary,pairs,issued,contexts,context_pairs=group_rows(state,today)
    policies={k:decision(v,today) for k,v in groups.items()}
    real_now=(clock or (lambda:datetime.now(JST)))()
    selection=select_models(pairs,today);veto=context_veto(context_pairs,today)
    dirty=False
    for r in races:
        r.pop('track_calibration',None)
        annotate(r,policies,selection,contexts,veto,today,real_now)
        e=r.get('track_calibration')
        if not e:continue
        key=f"{today}|{r['venue']}|{int(r['race'])}"
        record=state['elite_pro_v2']['records'].get(key)
        if record and record.get('at')==e['at'] and record.get('result') is None:
            # Independent record of issued selection; retain original ULTRA ledger fields.
            record['accuracy_first']={'version':VERSION,'at':e['at'],'picks':{k:{'choice':p['choice'],'base_choice':p['base_choice'],'model':p['model'],'status':p['selection']} for k,p in e['picks'].items()}}
            dirty=True
    if dirty:atomic(Path(state_path),state)
    return {'version':VERSION,'date':today,'window_days':WINDOW,'test_days':TEST_DAYS,'venues':summary_rows(summary),
            'calibration_groups':len(policies),
            'selection':[{'venue':v,'kind':k,'base_model':m,**z} for (v,k,m),z in sorted(selection.items())],
            'issued':[{'venue':v,'kind':k,'n':len(a),'candidate_hit':sum(y for d,y,b in a),'base_hit':sum(b for d,y,b in a)} for (v,k),a in sorted(issued.items())],
            'direct_place':state.get('elite_pro_v2',{}).get('accuracy_direct_info',{}),
            'status':'COLLECT' if not groups else 'AUDIT'}
def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        s=original(races,current,history,now,raw,history_dir,state_path)
        try:
            if s.get('elite',{}).get('error'):raise RuntimeError('ULTRA error')
            s['track_calibration']=run(races,now,state_path)
        except Exception as exc:
            for r in races:r.pop('track_calibration',None)
            print('Track calibration unavailable:',type(exc).__name__,flush=True)
            s['track_calibration']={'version':VERSION,'error':type(exc).__name__}
        return s
    return process
