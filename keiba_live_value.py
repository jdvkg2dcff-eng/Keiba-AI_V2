"""Live pre-race model-implied EV, separate prospective audit. No purchase integration."""
import json, math, os, zipfile
from collections import defaultdict
from datetime import datetime
from itertools import combinations, permutations
from pathlib import Path
import keiba_kelly_shadow as k

ROOT='live_value_v1'
MODEL_VERSION='ev-max-v1'
BANDS=(.001,.005,.01,.02,.05,.1,.2,.4,.6,.8,1.01)

def probability_maps(e,ids):
    """Use published marginals for 4 pools; separate PL approximation for other 3."""
    q=e.get('probabilities') or {}
    output={}
    for kind in ('win','place','pair','wide'):
        expected={n for n in ids} if kind in ('win','place') else {k.ticket(kind,a) for a in combinations(ids,2)}
        row=q.get(kind)
        total=(2 if len(ids)<=7 else 3) if kind=='place' else 3 if kind=='wide' else 1
        if isinstance(row,dict) and set(row)==expected and all(k.prob(p) for p in row.values()) and abs(sum(row.values())-total)<=.015:
            output[kind]=row
    p=e.get('live_win')
    if not isinstance(p,dict) or set(p)!=set(ids) or not all(k.prob(v) and 0<v<1 for v in p.values()) or abs(sum(p.values())-1)>1e-6:
        return output
    if 'win' in output and any(abs(output['win'][n]-p[n])>1e-8 for n in ids):return output
    maps={kind:{} for kind in k.EXTRA}
    for a,b in permutations(ids,2):
        ab=p[a]*p[b]/(1-p[a]);maps['exacta'][k.ticket('exacta',(a,b))]=ab
        for c in ids:
            if c in (a,b):continue
            den=1-p[a]-p[b]
            if den<=0:return output
            v=ab*p[c]/den
            maps['trifecta'][k.ticket('trifecta',(a,b,c))]=v
            key=k.ticket('trio',(a,b,c));maps['trio'][key]=maps['trio'].get(key,0.)+v
    for kind,m in maps.items():
        if all(k.prob(x) for x in m.values()) and abs(sum(m.values())-1)<1e-6:output[kind]=m
    return output

def band(p):return next((i for i,b in enumerate(BANDS) if p<b),len(BANDS)-1)
def evidence_key(x):return (x['key'].split('|')[1],x['kind'],x['model'],x['prob_model'],band(x['p_raw']))
def audit_state(state,root):
    # Compatibility adapter for existing official payout checker; do not modify its ledger.
    return {**state,k.ROOT:{'extra_payouts':root.get('extra_payouts',{})}}
def evidence(state,root,day):
    grouped=defaultdict(lambda:defaultdict(list));view=audit_state(state,root)
    for x in root.get('records',{}).values():
        if x.get('selection_version')!=MODEL_VERSION or x['key'][:10]>=day:continue
        status,y,_=k.settle(view,x)
        if status=='settled':grouped[evidence_key(x)][x['key'][:10]].append(y)
    return grouped
def conservative(p,groups):
    # Day-clustered normal lower bound around observed rate. Not a guarantee.
    n=sum(map(len,groups.values()));d=len(groups)
    if n<100 or d<10:return None,n,d
    hits=sum(sum(a) for a in groups.values());rate=hits/n
    se=math.sqrt(d/(d-1)*sum((sum(a)-rate*len(a))**2 for a in groups.values()))/n
    z=1.96
    wilson=(rate+z*z/(2*n)-z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)
    lower=max(0.,min(wilson,rate-z*se))
    return min(p,lower),n,d

def archive_evidence(state,day):
    """Frozen prior forecasts only. One mean outcome per race/band, not independent tickets."""
    index=defaultdict(lambda:defaultdict(list))
    count={'eligible_races':0,'days':0,'by_kind':{j:0 for j in k.KINDS}}
    days=set()
    for key,r in state.get('elite_pro_v2',{}).get('records',{}).items():
        try:
            d,venue,_=key.split('|')
            if d>=day or r.get('research_version')!=k.LABEL or r.get('low_coverage') is not False:continue
            model=r['model']
            if not isinstance(model,str) or model.startswith('reference_'):continue
            a,b,s=map(k.stamp,(r['source_at'],r['at'],r['start']))
            if not a<=b<s or (b-a).total_seconds()>900 or s.astimezone(k.JST).date().isoformat()!=d:continue
            ids=r['active']
            if not isinstance(ids,list) or not 5<=len(ids)<=24 or len(set(ids))!=len(ids) or any(str(int(n))!=n or int(n)<=0 for n in ids):continue
            if set(map(str,state['forecasts'][key]['final_active']))!=set(ids):continue
            o=state['outcomes'][key]
            cats={j:{x.split(':',1)[1] for x,v in o.items() if x.startswith(j+':') and type(v) is int and v>0} for j in ('win','pair','wide')}
            if [len(cats[j]) for j in ('win','pair','wide')]!=[1,1,3]:continue
            winner=next(iter(cats['win']));two=set(next(iter(cats['pair'])).split('-'));three={n for x in cats['wide'] for n in x.split('-')}
            if len(two)!=2 or len(three)!=3 or winner not in two or not two<=three<=set(ids) or cats['wide']!={k.ticket('wide',p) for p in combinations(three,2)}:continue
            second=next(iter(two-{winner}));third=next(iter(three-two))
            truth={**cats,'place':two if len(ids)<=7 else three,'exacta':{k.ticket('exacta',(winner,second))},'trio':{k.ticket('trio',(winner,second,third))},'trifecta':{k.ticket('trifecta',(winner,second,third))}}
            if any(set(r['result'][j])!=truth[j] for j in ('win','place','pair','wide')):continue
            # Old archive retains full win vector; other three marginals are often pruned.
            maps=probability_maps(r,ids)
            p=r.get('live_win')
            if 'win' not in maps and isinstance(p,dict) and set(p)==set(ids) and all(k.prob(v) for v in p.values()) and abs(sum(p.values())-1)<1e-6:maps['win']=p
            count['eligible_races']+=1;days.add(d)
            for kind in k.KINDS:
                if kind=='place':
                    pay=(r.get('payouts') or {}).get('place',{})
                    if set(pay)!=truth[kind] or not all(type(v) is int and v>0 for v in pay.values()):continue
                # Use full historical maps where available; otherwise only the actual stored top pick.
                m=maps.get(kind)
                scope='全組合せ' if m else '最多確率1点'
                if not m:
                    q=r.get('picks',{}).get(kind,{})
                    c,p=q.get('choice'),q.get('p')
                    if not isinstance(c,str) or not k.prob(p) or k.ticket(kind,c.split('-'))!=c or not set(c.split('-'))<=set(ids):continue
                    m={c:p}
                agg=defaultdict(lambda:[0,0.,0.])
                for c,p in m.items():
                    row=agg[band(p)];row[0]+=1;row[1]+=p;row[2]+=int(c in truth[kind])
                for b,(n,ps,ys) in agg.items():
                    index[(venue,kind,model,scope,b)][d].append((ps/n,ys/n))
                    index[('*',kind,model,scope,b)][d].append((ps/n,ys/n))
                count['by_kind'][kind]+=1
        except (KeyError,TypeError,ValueError,AttributeError,ArithmeticError):continue
    count['days']=len(days)
    return index,count

def archive_reference(x,e,archive):
    kind=x['kind'];b=band(x['p_raw']);venue=x['key'].split('|')[1]
    top=(e.get('picks',{}).get(kind) or {}).get('choice')==x['choice']
    options=[]
    for v in (venue,'*'):
        for scope in ('全組合せ','最多確率1点') if top else ('全組合せ',):
            g=archive.get((v,kind,x['model'],scope,b),{})
            n=sum(map(len,g.values()));d=len(g)
            if n:
                rate=sum(y for a in g.values() for _,y in a)/n
                avg=sum(p for a in g.values() for p,_ in a)/n
                # Historical calibration is auxiliary, not max-EV evidence.
                # Shrink rate toward raw; never increase the live estimate.
                adjusted=min(x['p_raw'],(n*rate+30*x['p_raw'])/(n+30)) if n>=20 and d>=3 else None
                options.append({'scope':scope,'venue':v,'n':n,'days':d,'rate':rate,'mean_p':avg,'adjusted':adjusted,'reference_edge':adjusted*x['odds']-1 if adjusted is not None else None})
    return next((a for a in options if a['adjusted'] is not None),options[0] if options else None)


def preview(r,cache,now,record,ev,archive=None):
    day=now.astimezone(k.JST).date().isoformat()
    try:
        e=r['elite'];key=f"{day}|{r['venue']}|{int(r['race'])}"
        if r['date']!=day or r.get('completed') or e.get('research_version')!=k.LABEL:return None
        if e.get('low_coverage') or record.get('at')!=e['at'] or record.get('result') is not None:return None
        a,b,s=map(k.stamp,(e['source_at'],e['at'],e['start']))
        if not a<=b<=now<s or (s-now).total_seconds()<180 or (now-a).total_seconds()>900:return None
        if s.astimezone(k.JST).date().isoformat()!=day:return None
        ids=[str(h['no']) for h in r['horses'] if not h.get('cancelled')]
        if not 5<=len(ids)<=24 or len(set(ids))!=len(ids) or set(ids)!=set(e['active']) or set(ids)!=set(record['active']):return None
        if not isinstance(e['model'],str) or e['model'].startswith('reference_'):return None
        if cache.get('day')!=day or not k.num(cache.get('fetched')):return None
        t=datetime.fromtimestamp(cache['fetched'],k.JST)
        if not t<=now<s or (now-t).total_seconds()>900:return None
        win=cache['rows'][key]
        if set(win)!=set(ids) or not all(k.num(v) and v>=1 for v in win.values()):return None
        result={'key':key,'at':now.isoformat(),'odds_at':t.isoformat(),'source_at':a.isoformat(),'start':s.isoformat(),'model':e['model'],'kinds':{}}
        maps=probability_maps(e,ids)
        for kind in k.KINDS:
            ps=maps.get(kind,{})
            odds={n:(v,v) for n,v in win.items()} if kind=='win' else cache.get('kelly_rows',{}).get(key,{}).get(kind,{})
            if kind=='place' and not odds:odds=cache.get('place_rows',{}).get(key,{})
            valid={}
            if isinstance(odds,dict):
                for c,p in ps.items():
                    v=odds.get(c)
                    if isinstance(v,(list,tuple)) and len(v)==2 and all(k.num(x) for x in v) and 1<=v[0]<=v[1]:
                        valid[c]=v
            complete=bool(ps) and len(valid)==len(ps)
            # Do not rank an incomplete pool as if it represented the full field.
            ranked=sorted(((p*valid[c][0]-1,c,p,*valid[c]) for c,p in ps.items() if c in valid),key=lambda x:(-x[0],x[1]))
            rows=[]
            for i,(edge,c,p,lo,hi) in enumerate(ranked[:3]):
                if edge<=0:break
                x={'key':key,'kind':kind,'choice':c,'p_raw':p,'odds':lo,'odds_high':hi,'edge':edge,'at':now.isoformat(),'source_at':a.isoformat(),'odds_at':t.isoformat(),'start':s.isoformat(),'active':sorted(ids),'model':e['model'],'prob_model':'PL近似' if kind in k.EXTRA else '公開モデル','selection_version':MODEL_VERSION}
                # Only rank 1 with complete odds belongs to the independently audited policy.
                q,n,d=conservative(p,ev.get(evidence_key(x),{})) if i==0 and complete else (None,0,0)
                ref=archive_reference(x,e,archive or {})
                x['archive_reference']=ref
                if q is not None and ref and ref['adjusted'] is not None:
                    q=min(q,ref['adjusted'])
                x.update(p_conservative=q,validation_n=n,validation_days=d,conservative_edge=q*lo-1 if q is not None else None,
                         kelly_indicator=k.fraction(q,lo) if q is not None and lo>1 else None,
                         validation='検証済・推定' if q is not None else '参考・検証不足')
                rows.append(x)
            result['kinds'][kind]={'available':len(valid),'total':len(ps),'complete':complete,'positive_count':sum(z[0]>0 for z in ranked),'rows':rows}
        return result
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError,ArithmeticError):return None

def summarize(state,root,day):
    view=audit_state(state,root);today={kind:{'saved':0,'settled':0,'hits':0,'payout':0.} for kind in k.KINDS}
    total={kind:dict(v) for kind,v in today.items()}
    for x in root.get('records',{}).values():
        if x.get('selection_version')!=MODEL_VERSION or x['key'][:10]>day:continue
        status,y,pay=k.settle(view,x)
        for target in (total,today) if x['key'][:10]==day else (total,):
            v=target[x['kind']];v['saved']+=1
            if status=='settled':v['settled']+=1;v['hits']+=y;v['payout']+=pay
    for target in (today,total):
        for v in target.values():
            v['hit_rate']=v['hits']/v['settled'] if v['settled'] else None
            v['return_rate']=v['payout']/v['settled'] if v['settled'] else None
    return {'date':day,'today':today,'total':total,'selection':'first positive EV rank1 complete pool; equal virtual units; independent pools'}

def run(races,now,path,raw=None,clock=None):
    path=Path(path);state=json.loads(path.read_text(encoding='utf8'));root=state.setdefault(ROOT,{'records':{},'extra_payouts':{}})
    day=now.astimezone(k.JST).date().isoformat();real=(clock or (lambda:datetime.now(k.JST)))()
    for r in races:r.pop('live_value',None)
    if real.astimezone(k.JST).date().isoformat()!=day:return summarize(state,root,day)
    try:cache=json.loads((path.parent/'preview-odds-cache.json').read_text(encoding='utf8'))
    except (OSError,ValueError):cache={}
    dirty=False
    try:
        wanted={x['key'] for x in root['records'].values() if x['kind'] in k.EXTRA}
        for key,v in k.extra_payouts(raw).items():
            if key in wanted and root['extra_payouts'].get(key)!=v:root['extra_payouts'][key]=v;dirty=True
    except (ValueError,TypeError,OSError,UnicodeError,zipfile.BadZipFile):pass
    ev=evidence(state,root,day)
    archive,archive_counts=archive_evidence(state,day)
    for r in races:
        try:key=f"{day}|{r['venue']}|{int(r['race'])}"
        except (KeyError,TypeError,ValueError):continue
        rec=state.get('elite_pro_v2',{}).get('records',{}).get(key,{})
        p=preview(r,cache,(clock or (lambda:datetime.now(k.JST)))(),rec,ev,archive)
        if not p:continue
        r['live_value']=p
        for kind,info in p['kinds'].items():
            rk=key+'|'+kind
            if info['complete'] and info['rows'] and rk not in root['records']:
                root['records'][rk]=info['rows'][0];dirty=True
    if dirty:
        t=path.with_name(path.name+'.live_value.tmp');t.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,path)
    out=summarize(state,root,day);out['archive_evidence']=archive_counts
    print('Live historical calibration:',archive_counts,flush=True)
    return out

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        s=original(races,current,history,now,raw,history_dir,state_path)
        try:s['live_value']=run(races,now,state_path,raw)
        except Exception as exc:
            for r in races:r.pop('live_value',None)
            print('Live value unavailable:',type(exc).__name__,flush=True);s['live_value']={'error':type(exc).__name__}
        return s
    return process
