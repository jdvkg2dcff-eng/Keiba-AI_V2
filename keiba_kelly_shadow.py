"""Prospective Kelly diagnostic, virtual only; never sends orders."""
import json, math, os, csv, io, zipfile
from unicodedata import normalize
from datetime import datetime
from itertools import permutations
from pathlib import Path
from zoneinfo import ZoneInfo
JST=ZoneInfo('Asia/Tokyo')
ROOT='kelly_shadow_v1'
LABEL='elite-ultra-v5'
KINDS=('win','place','pair','exacta','wide','trio','trifecta')
EXTRA=('exacta','trio','trifecta')
COUNTS={'win':1,'place':1,'pair':2,'exacta':2,'wide':2,'trio':3,'trifecta':3}
ORDERED={'exacta','trifecta'}
def stamp(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError('naive timestamp')
    return t
def num(x):return type(x) in (float,int) and math.isfinite(x)
def prob(x):return num(x) and 0<=x<=1
def fraction(p,o):
    if not prob(p) or not num(o) or o<=1:raise ValueError('invalid probability or decimal odds')
    return max(0.,min(1.,(p*o-1)/(o-1)))
def pick_ok(p):
    try:
        lim={'A':.7,'S':.8}[p['grade']]
        return (prob(p['p']) and prob(p['lower']) and prob(p['rate']) and
                p['p']>=lim and p['rate']>=p['lower']>=lim and
                type(p['n']) is int and p['n']>=40 and type(p['days']) is int and 5<=p['days']<=p['n']
                and not p.get('limited') and not (p.get('context') or {}).get('weak'))
    except (KeyError,TypeError,AttributeError):return False
def ticket(kind,parts):
    ns=[str(int(n)) for n in parts]
    if len(ns)!=COUNTS[kind] or len(set(ns))!=len(ns) or any(int(n)<=0 for n in ns):raise ValueError('ticket')
    return '-'.join(ns if kind in ORDERED else sorted(ns,key=int))
def csv_rows(raw,suffix):
    if not raw:return
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            if not info.filename.lower().endswith(suffix):continue
            if info.file_size>120_000_000:raise ValueError('CSV too large')
            data=z.read(info)
            try:body=data.decode('utf-8-sig')
            except UnicodeDecodeError:body=data.decode('cp932')
            for row in csv.DictReader(io.StringIO(body)):
                yield {normalize('NFKC',k).strip():normalize('NFKC',str(v or '')).strip() for k,v in row.items() if k}
def race_key(x):
    d=x['競走年月日'];n=int(x['レース番号']);v=x['競馬場']
    if len(d)!=8 or not d.isdigit() or n<=0 or not v:raise ValueError('race')
    return f"{d[:4]}-{d[4:6]}-{d[6:]}|{v}|{n}"
def parse_all_odds(raw,day):
    labels={'単勝':'win','複勝':'place','馬複':'pair','馬連':'pair','馬単':'exacta','ワイド':'wide','3連複':'trio','三連複':'trio','3連単':'trifecta','三連単':'trifecta'}
    result={};bad=set()
    for x in csv_rows(raw,'_odds.csv'):
        key=kind=c=None
        try:
            key=race_key(x)
            if key[:10]!=day:continue
            kind=labels.get(x.get('賭式','').removesuffix('式'))
            if kind is None:continue
            c=ticket(kind,[x['番号'+str(i)] for i in range(1,COUNTS[kind]+1)])
            lo=float(x['オッズ']);hi=float(x['オッズ(最大)']) if kind in ('place','wide') else lo
            if not num(lo) or not num(hi) or not 1<=lo<=hi:raise ValueError('range')
            p=(lo,hi);target=result.setdefault(key,{}).setdefault(kind,{})
            if (key,kind,c) in bad:continue
            if c in target and target[c]!=p:raise ValueError('duplicate conflict')
            target[c]=p
        except (TypeError,ValueError,KeyError,OverflowError):
            if all(v is not None for v in (key,kind,c)):
                bad.add((key,kind,c));result.get(key,{}).get(kind,{}).pop(c,None)
    return result
def parse_place_odds(raw,day):
    return {key:v['place'] for key,v in parse_all_odds(raw,day).items() if 'place' in v}
def extra_payouts(raw):
    """Official exacta/trio/trifecta fields; reject ambiguous duplicate payout rows."""
    result={};bad=set()
    for x in csv_rows(raw,'payback.csv'):
        try:key=race_key(x)
        except (KeyError,TypeError,ValueError):continue
        for kind,prefix,fields in (('exacta','馬単',['馬単組番1','馬単組番2']),('trio','3連複',['3連複組番馬番1','3連複組番馬番2','3連複組番馬番3']),('trifecta','3連単',['3連単組番馬番1','3連単組番馬番2','3連単組番馬番3'])):
            if (key,kind) in bad:continue
            try:
                c=ticket(kind,[x[n] for n in fields]);p=int(x[prefix+'払戻金(円)'])
                if p<=0:raise ValueError('payout')
                val={c:p};target=result.setdefault(key,{})
                if kind in target and target[kind]!=val:raise ValueError('ambiguous')
                target[kind]=val
            except (KeyError,ValueError,TypeError):
                bad.add((key,kind));result.get(key,{}).pop(kind,None)
    return result
def extra_picks(e,ids):
    # Separate PL research model reconstructed from a *current* published win distribution.
    # Not the full scenario mixture and not an existing ELITE A/S attribution.
    try:
        p=e['live_win']
        if set(p)!=set(ids) or not all(prob(v) and 0<v<1 for v in p.values()) or abs(sum(p.values())-1)>1e-6:return {}
        q={k:{} for k in EXTRA}
        for a,b in permutations(ids,2):
            ab=p[a]*p[b]/(1-p[a]);q['exacta'][a+'-'+b]=ab
            for c in ids:
                if c in (a,b):continue
                v=ab*p[c]/(1-p[a]-p[b])
                q['trifecta']['-'.join((a,b,c))]=v
                group=ticket('trio',(a,b,c));q['trio'][group]=q['trio'].get(group,0.)+v
        if any(abs(sum(a.values())-1)>1e-6 or not all(prob(v) for v in a.values()) for a in q.values()):return {}
        return {k:{'choice':max(v,key=v.get),'p':max(v.values()),'grade':'WAIT'} for k,v in q.items()}
    except (KeyError,ValueError,TypeError,ArithmeticError):return {}
def band(p):return min(9,int(p*10))
def evidence_index(state,day):
    result={}
    for x in state.get(ROOT,{}).get('records',{}).values():
        if x.get('kind') not in EXTRA or x.get('key','')[:10]>=day or x.get('model_family')!='pl-shadow-v1':continue
        status,y,_=settle(state,x)
        if status!='settled':continue
        d,v,_=x['key'].split('|');k=(v,x['kind'],x['model'],band(x['p_raw']))
        row=result.setdefault(k,[0,0,set()]);row[0]+=1;row[1]+=y;row[2].add(d)
    return result
def extra_grade(p,ev):
    n,h,ds=ev
    if not n:return {**p,'grade':'WAIT'}
    rate=h/n;z=1.96;lower=max(0.,(rate+z*z/(2*n)-z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n))
    grade='S' if p['p']>=.8 and lower>=.8 and n>=100 and len(ds)>=10 else 'A' if p['p']>=.7 and lower>=.7 and n>=50 and len(ds)>=5 else 'WAIT'
    return {**p,'grade':grade,'n':n,'days':len(ds),'rate':rate,'lower':lower}
def snapshot(r,cache,now,rec,kind="win",evidence=None):
    try:
        day=now.astimezone(JST).date().isoformat()
        key=f"{day}|{r['venue']}|{int(r['race'])}"
        e=r['elite'];p=e.get('picks',{}).get(kind) if kind not in EXTRA else None
        if r.get('date')!=day or r.get('completed') or e.get('research_version')!=LABEL or e.get('low_coverage'):return None
        if rec.get('at')!=e['at'] or rec.get('result') is not None:return None
        a,b,s=map(stamp,(e['source_at'],e['at'],e['start']))
        if not a<=b<=now<s or (s-now).total_seconds()<180 or (now-a).total_seconds()>900:return None
        if s.astimezone(JST).date().isoformat()!=day:return None
        ids=[str(h['no']) for h in r['horses'] if not h.get('cancelled')]
        if len(ids)<5 or len(ids)!=len(set(ids)) or set(ids)!=set(e['active']) or set(ids)!=set(rec['active']):return None
        if not isinstance(e.get('model'),str) or e['model'].startswith('reference_'):return None
        if kind in EXTRA:
            p=extra_picks(e,ids).get(kind)
            if not p:return None
            ev=(evidence or {}).get((r['venue'],kind,e['model'],band(p['p'])),(0,0,set()))
            p=extra_grade(p,ev)
        elif rec.get('picks',{}).get(kind)!=p:return None
        if not isinstance(p,dict) or not prob(p.get('p')):return None
        trusted=pick_ok(p)
        if cache['day']!=day or not num(cache['fetched']):return None
        t=datetime.fromtimestamp(cache['fetched'],JST)
        if not t<=now<s or (now-t).total_seconds()>900:return None
        c=p['choice']
        if ticket(kind,c.split('-'))!=c or not set(c.split('-'))<=set(ids):return None
        # Require a full, same-snapshot win field as a starter-list consistency check.
        win=cache['rows'][key]
        if set(win)!=set(ids) or not all(num(x) and x>=1 for x in win.values()):return None
        if kind=='win':o=hi=win[c]
        else:
            vals=cache.get('kelly_rows',{}).get(key,{}).get(kind,{})
            if kind=='place' and not vals:vals=cache.get('place_rows',{}).get(key,{})
            rng=vals[c]
            if not isinstance(rng,(list,tuple)) or len(rng)!=2 or not all(num(y) for y in rng) or not 1<=rng[0]<=rng[1]:return None
            o,hi=rng
        # Existing venue/model empirical lower bound, not guaranteed calibrated probability.
        q=min(p['p'],p['lower']) if trusted else p['p']
        v4=r.get('track_calibration') or {};v=v4.get('picks',{}).get(kind,{})
        if trusted and kind not in EXTRA and v4.get('at')==e['at'] and v.get('choice')==c and v.get('model')==e.get('model') and v.get('status')=='CALIBRATED' and prob(v.get('adjusted')):
            q=min(q,v['adjusted'])
        f=fraction(q,o) if trusted and o>1 else 0.
        return {'key':key,'kind':kind,'odds_high':hi,'at':now.isoformat(),'start':s.isoformat(),'odds_at':t.isoformat(),'active':sorted(ids),'choice':c,'grade':p['grade'] if trusted else 'WAIT','model_family':'pl-shadow-v1' if kind in EXTRA else 'elite-ultra-v5','p_raw':p['p'],'p_conservative':q,'odds':o,'model':e.get('model'),'full_fraction':f,'virtual_fraction':min(.01,.25*f)}
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError,OSError):return None
def settle(state,x):
    """Use only confirmed starter list and mutually consistent official results."""
    try:
        key=x['key'];ids=set(x['active']);f=state['forecasts'][key];o=state['outcomes'][key]
        if set(map(str,f['final_active']))!=ids:return ('excluded',None,None)
        cats={k:{a.split(':',1)[1]:v for a,v in o.items() if a.startswith(k+':') and type(v) is int and v>0} for k in ('win','pair','wide')}
        if [len(cats[k]) for k in ('win','pair','wide')]!=[1,1,3]:return ('pending',None,None)
        winner=next(iter(cats['win']));two=set(next(iter(cats['pair'])).split('-'));three={n for a in cats['wide'] for n in a.split('-')}
        if len(two)!=2 or len(three)!=3 or winner not in two or not two<=three<=ids or {frozenset(a.split('-')) for a in cats['wide']}!={frozenset((i,j)) for i in three for j in three if i!=j}:return ('pending',None,None)
        if x.get('kind','win')=='place':
            # Payout must be official; do not infer settlement only from finish rank.
            r=state.get('elite_pro_v2',{}).get('records',{}).get(key,{})
            place=(r.get('payouts') or {}).get('place',{})
            expected=two if len(ids)<=7 else three
            if not isinstance(place,dict) or set(place)!=expected or not all(type(v) is int and v>0 for v in place.values()):return ('pending',None,None)
            hit=x['choice'] in place
            return ('settled',int(hit),place[x['choice']]/100 if hit else 0.)
        kind=x.get('kind','win')
        if kind in EXTRA:
            second=next(iter(two-{winner}));third=next(iter(three-two))
            expected=ticket(kind,(winner,second) if kind=='exacta' else (winner,second,third))
            pay=state.get(ROOT,{}).get('extra_payouts',{}).get(key,{}).get(kind,{})
            if set(pay)!={expected} or not all(type(v) is int and v>0 for v in pay.values()):return ('pending',None,None)
        elif kind in ('win','pair','wide'):pay=cats[kind]
        else:return ('pending',None,None)
        hit=x['choice'] in pay
        return ('settled',int(hit),pay[x['choice']]/100 if hit else 0.)
    except (TypeError,KeyError,AttributeError,ValueError):return ('pending',None,None)
def summarize_kind(state,day,kind):
    records=state.get(ROOT,{}).get('records',{})
    out={'date':day,'groups':{},'scope':kind,'version':ROOT}
    for g in ('S','A','WAIT'):
        rows=sorted((x for x in records.values() if x.get('kind','win')==kind and x['grade']==g and x['key'][:10]<=day),key=lambda x:(x['key'][:10],x['at'],x['key']))
        details=[]
        for x in reversed(rows):
            date,venue,race=x['key'].split('|',2)
            status,y,_=settle(state,x)
            details.append({'date':date,'venue':venue,'race':race,'choice':x['choice'],'status':status,'hit':y})
        days={}
        for x in rows:days.setdefault(x['key'][:10],[]).append(x)
        balance=1.;peak=1.;dd=0.;n=hits=zero=missing=excluded=skipped=applied=0;stake=returned=0.;logloss=0.;brier=0.
        for d,rs in sorted(days.items()):
            # Planned exposure is assigned in observed order, before results; at most 5% of opening virtual balance.
            remaining=.05;plans=[]
            for x in rs:
                f=min(remaining,x['virtual_fraction']);remaining=max(0.,remaining-f)
                status,y,pay=settle(state,x)
                if status=='settled':
                    n+=1;hits+=y;p=min(.999999,max(.000001,x['p_conservative']));brier+=(p-y)**2;logloss-=math.log(p if y else 1-p)
                elif status=='excluded':excluded+=1
                else:missing+=1
                if f<=0:zero+=1
                else:plans.append((f,status,pay))
            # Do not publish provisional growth with missing results. Today's results remain in accuracy counts.
            if d>=day or any(status!='settled' for _,status,_ in plans):
                if plans:skipped+=1
                continue
            if not plans:continue
            invested=sum(f for f,_,_ in plans);paid=sum(f*p for f,_,p in plans)
            stake+=balance*invested;returned+=balance*paid
            balance*=1+paid-invested;applied+=len(plans)
            peak=max(peak,balance);dd=max(dd,1-balance/peak)
        out['groups'][g]={'records':details,'saved':len(rows),'settled':n,'hits':hits,'zero':zero,'pending':missing,'excluded':excluded,'simulated':applied,'skipped_days':skipped,'balance_index':100*balance,'roi':returned/stake if stake else None,'drawdown_day_end':dd if applied else None,'brier':brier/n if n else None,'logloss':logloss/n if n else None}
    return out
def summarize(state,day):
    w=summarize_kind(state,day,'win')
    w['by_kind']={k:summarize_kind(state,day,k)['groups'] for k in KINDS}
    w['scope']='seven kinds; independent virtual portfolios; WAIT research only'
    return w
def run(races,now,state_path,clock=None,raw=None):
    path=Path(state_path);state=json.loads(path.read_text(encoding='utf8'))
    day=now.astimezone(JST).date().isoformat()
    real=(clock or (lambda:datetime.now(JST)))()
    if real.astimezone(JST).date().isoformat()!=day:return summarize(state,day)
    try:cache=json.loads((path.parent/'preview-odds-cache.json').read_text(encoding='utf8'))
    except (OSError,ValueError):cache={}
    root=state.setdefault(ROOT,{'records':{}});recs=root['records'];dirty=False
    try:
        pay=extra_payouts(raw)
        wanted={x['key'] for x in recs.values() if x.get('kind') in EXTRA}
        store=root.setdefault('extra_payouts',{})
        for key,vals in pay.items():
            if key in wanted and vals!=store.get(key):
                store[key]=vals;dirty=True
    except (ValueError,TypeError,OSError,zipfile.BadZipFile,UnicodeError):pass
    evidence=evidence_index(state,day)
    for r in races:
        try:key=f"{day}|{r['venue']}|{int(r['race'])}"
        except (KeyError,ValueError,TypeError):continue
        rec=state.get('elite_pro_v2',{}).get('records',{}).get(key,{})
        for kind in KINDS:
            record_key=key if kind=='win' else key+'|'+kind
            if record_key in recs:continue
            x=snapshot(r,cache,real,rec,kind,evidence)
            if x is not None:
                recs[record_key]=x;dirty=True
    if dirty:
        tmp=path.with_name(path.name+'.kelly.tmp')
        tmp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,path)
    return summarize(state,day)
def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        s=original(races,current,history,now,raw,history_dir,state_path)
        try:s['kelly_shadow']=run(races,now,state_path,raw=raw)
        except Exception as e:
            print('Kelly virtual audit unavailable:',type(e).__name__,flush=True);s['kelly_shadow']={'error':type(e).__name__}
        return s
    return process
