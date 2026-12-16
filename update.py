import json, os, urllib.request, datetime, pathlib, math
url=os.environ['RACE_FEED_URL']
if not url.startswith('https://'): raise ValueError('HTTPS required')
req=urllib.request.Request(url,headers={'Accept':'application/json'})
if os.getenv('RACE_FEED_TOKEN'): req.add_header('Authorization','Bearer '+os.environ['RACE_FEED_TOKEN'])
with urllib.request.urlopen(req,timeout=60) as r: data=json.load(r)
assert isinstance(data,list) and data, 'Empty feed'
seen=set()
for race in data:
    datetime.date.fromisoformat(race['date'])
    key=(race['date'],race['venue'],race['race']); assert key not in seen; seen.add(key)
    assert race['venue'] and isinstance(race['race'],int) and 1<=race['race']<=12
    hs=race['horses']; assert 3<=len(hs)<=24 and len({h['no'] for h in hs})==len(hs)
    for h in hs:
        assert type(h['no']) is int and h['no']>0 and h['name']
        for k in ('ratings','condition'):
            for v in h.get(k,{}).values(): assert v is None or (type(v) in (int,float) and math.isfinite(v) and 0<=v<=100)
    assert race.get('source') and race.get('updated_at'), 'Source timestamp required'
path=pathlib.Path('data/races.json'); path.parent.mkdir(exist_ok=True)
tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)
print(f'Validated {len(data)} races')
