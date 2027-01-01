"""Extract existing ELITE ULTRA verified grades, without changing predictions."""
import json, math
from datetime import datetime
from pathlib import Path
from itertools import combinations
from zoneinfo import ZoneInfo
JST=ZoneInfo('Asia/Tokyo')
KINDS=('win','place','pair','wide')
GRADES=('S','A')
VERSION='elite-ultra-v5'

def stamp(x):
    t=datetime.fromisoformat(x)
    if t.tzinfo is None:raise ValueError('timezone')
    return t

def prob(x):return type(x) in (float,int) and math.isfinite(x) and 0<=x<=1
def canon(x):
    n=x.split('-')
    if len(n)!=2 or len(set(n))!=2:raise ValueError('pair')
    return '-'.join(sorted(n,key=int))
def record_ok(key,r):
    try:
        day,venue,race=key.split('|')
        a,b=stamp(r['at']),stamp(r['start'])
        source=stamp(r['source_at'])
        ids=r['active']
        return (r.get('research_version')==VERSION and not r.get('low_coverage') and
                source<=a<b and a.astimezone(JST).date().isoformat()==day==b.astimezone(JST).date().isoformat()
                and (a-source).total_seconds()<=900 and len(ids)>=5 and len(ids)==len(set(ids))
                and all(isinstance(x,str) and x.isdigit() and str(int(x))==x and int(x)>0 for x in ids))
    except (TypeError,ValueError,KeyError,AttributeError):return False

def pick_ok(p,k,ids):
    try:
        grade=p['grade'];limit={'A':.7,'S':.8}[grade]
        ns=p['choice'].split('-');n=1 if k in ('win','place') else 2
        return (len(ns)==len(set(ns))==n and set(ns)<=set(ids) and (n==1 or canon(p['choice'])==p['choice'])
                and prob(p['p']) and p['p']>=limit and prob(p['lower']) and p['lower']>=limit
                and prob(p['rate']) and p['rate']>=p['lower'] and type(p['n']) is int and p['n']>=40
                and type(p['days']) is int and 5<=p['days']<=p['n'] and not p.get('limited')
                and not (p.get('context') or {}).get('weak'))
    except (TypeError,ValueError,KeyError,AttributeError):return False

def outcome(key,r,state):
    try:
        f=state['forecasts'][key];o=state['outcomes'][key]
        ids=set(r['active'])
        if set(map(str,f['final_active']))!=ids:return {}
        result={k:{a.split(':',1)[1] for a,v in o.items() if a.startswith(k+':') and type(v) is int and v>0} for k in ('win','pair','wide')}
        if [len(result[k]) for k in ('win','pair','wide')]!=[1,1,3]:return {}
        top2=set(next(iter(result['pair'])).split('-'));top3={n for p in result['wide'] for n in p.split('-')}
        if len(top2)!=2 or len(top3)!=3 or not result['win']<=top2<=top3<=ids:return {}
        if result['wide']!={canon('-'.join(x)) for x in combinations(top3,2)}:return {}
        # Require official place payout (not assumed from finish position).
        place=(r.get('payouts') or {}).get('place') or {}
        if set(place)==(top2 if len(ids)<=7 else top3) and all(type(v) is int and v>0 for v in place.values()):result['place']=set(place)
        return result
    except (TypeError,ValueError,KeyError,AttributeError,StopIteration):return {}

def empty():return {g:{k:{'saved':0,'n':0,'hit':0} for k in KINDS} for g in GRADES}
def summarize(state,day):
    out={'date':day,'today':empty(),'all':empty(),'source':VERSION}
    rows=state.get('elite_pro_v2',{}).get('records',{})
    out['records']=len(rows)
    for key,r in rows.items():
        if not record_ok(key,r) or key[:10]>day:continue
        actual=outcome(key,r,state)
        for k,p in r.get('picks',{}).items():
            if k not in KINDS or not pick_ok(p,k,r['active']):continue
            for period in ('all','today') if key[:10]==day else ('all',):
                q=out[period][p['grade']][k];q['saved']+=1
                if k in actual:q['n']+=1;q['hit']+=int(p['choice'] in actual[k])
    return out

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        s=original(races,current,history,now,raw,history_dir,state_path)
        try:
            state=json.loads(Path(state_path).read_text(encoding='utf8'))
            s['as_extract']=summarize(state,now.astimezone(JST).date().isoformat())
        except Exception as e:
            s['as_extract']={'error':type(e).__name__}
            print('A/S extraction unavailable:',type(e).__name__,flush=True)
        return s
    return process
