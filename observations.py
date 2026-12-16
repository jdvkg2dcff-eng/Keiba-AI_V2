"""Optional authorized observations feed. No invented scores or live video claims."""
import json, os, math, urllib.request, urllib.parse
from datetime import datetime
from pathlib import Path
FIELDS={'training','paddock','comment','warmup','body','transport'}
LABELS={'training':'調教','paddock':'パドック','comment':'厩舎コメント','warmup':'返し馬','body':'馬体状態','transport':'輸送'}
def load_observations(now):
    path=os.getenv('CONDITION_FEED_FILE'); url=os.getenv('CONDITION_FEED_URL')
    if not path and not url: return [],'追加データ配信元未接続'
    try:
        if path: raw=Path(path).read_bytes()
        else:
            if os.getenv('CONDITION_USE_AUTHORIZED')!='yes' or urllib.parse.urlparse(url).scheme!='https': raise ValueError('authorization/HTTPS required')
            headers={'User-Agent':'KeibaAI authorized importer'}
            if os.getenv('CONDITION_FEED_TOKEN'): headers['Authorization']='Bearer '+os.environ['CONDITION_FEED_TOKEN']
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=25) as response: raw=response.read(5_000_001)
        if len(raw)>5_000_000: raise ValueError('feed too large')
        rows=json.loads(raw)
        if not isinstance(rows,list): raise ValueError('array required')
        return rows,'追加データ読込済み'
    except Exception as e:
        print('Condition feed unavailable:',type(e).__name__,flush=True)
        return [],'追加データ取得失敗'
def merge(races,now):
    rows,status=load_observations(now)
    from condition_auto import collect
    rows.extend(collect(races,now))
    index={}; accepted=0
    for x in rows:
        if not isinstance(x,dict) or x.get('score') is not None: continue
        try:
            t=datetime.fromisoformat(x['observed_at'])
            if t.tzinfo is None or t>now: continue
            for r in races:
                if (r['date'],r['venue'],r['race'])!=(x['date'],x['venue'],int(x['race'])) or r.get('completed'): continue
                st=str(r.get('time') or '').replace(':','').zfill(4)
                start=datetime.fromisoformat(r['date']+'T'+st[:2]+':'+st[2:]).replace(tzinfo=now.tzinfo)
                if not t<start or now>=start: continue
                for h in r['horses']:
                    if h['no']==int(x['no']) and h['name']==x['name'] and x['field'] in FIELDS:
                        h.setdefault('unscored_observations',{})[x['field']]={'status':str(x.get('status','未校正'))[:100],'observed_at':t.isoformat(),'source':str(x.get('source',''))[:120]}
        except (KeyError,ValueError,TypeError): continue
    for x in rows:
        try:
            if not isinstance(x,dict) or x['field'] not in FIELDS: continue
            t=datetime.fromisoformat(x['observed_at']); s=x['score']; source=x['source']; evidence=x['evidence']
            if t.tzinfo is None or t>now or isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) or not 0<=s<=100 or not isinstance(source,str) or not source.strip() or not isinstance(evidence,str) or not evidence.strip(): continue
            k=(x['date'],x['venue'],int(x['race']),int(x['no']),x['name'],x['field']); index.setdefault(k,[]).append((t,s,source,evidence))
        except (KeyError,TypeError,ValueError): continue
    for r in races:
        r['observation_status']=status
        try:
            t=str(r['time']).replace(':','').zfill(4); start=datetime.fromisoformat(r['date']+'T'+t[:2]+':'+t[2:]).replace(tzinfo=now.tzinfo)
        except (ValueError,KeyError): start=None
        for h in r['horses']:
            prov=h.setdefault('feature_provenance',{}); details=h.setdefault('details',{}); cond=h['condition']; obs=h.setdefault('observations',{})
            for f in FIELDS:
                candidates=index.get((r['date'],r['venue'],r['race'],h['no'],h['name'],f),[])
                candidates=[x for x in candidates if start and x[0]<start and x[0].astimezone(now.tzinfo).date().isoformat()==r['date']]
                if candidates:
                    t,s,source,evidence=max(candidates,key=lambda x:x[0]); cond[f]=s; prov[f]='外部観察評価（未校正）: '+source[:120]; obs[f]={'observed_at':t.isoformat(),'source':source[:120],'evidence':evidence[:300]}; accepted+=1
                elif f not in cond: obs[f]={'status':status}
    print('Supplemental observations matched:',accepted,flush=True)
