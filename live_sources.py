"""Build scheduled capture jobs from current race JSON and authorized stream config."""
import argparse,json,os
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from urllib.parse import urlsplit
TZ=ZoneInfo('Asia/Tokyo')
PROVIDERS={'oddspark':'https://www.oddspark.com/keiba/LiveMovie.do','nar':'https://www.keiba.go.jp/live/'}
def build(races,config,now):
 out=[]
 for r in races:
  if r.get('completed') or r['date']!=now.astimezone(TZ).date().isoformat():continue
  try:
   t=str(r['time']).replace(':','').zfill(4); start=datetime.fromisoformat(r['date']+'T'+t[:2]+':'+t[2:]).replace(tzinfo=TZ)
  except (ValueError,KeyError):continue
  if start<=now:continue
  sources=[]
  for provider in ('oddspark','nar'):
   entry=config.get('venues',{}).get(r['venue'],{}).get(provider,{})
   url=entry.get('stream',''); p=urlsplit(url)
   if entry.get('authorized') is True and p.scheme=='https' and p.hostname and not p.username and not p.password and url not in PROVIDERS.values():sources.append({'provider':provider,'source':url})
  if not sources:continue
  for field,early,late in [('paddock',25,12),('warmup',8,2)]:
   a=start-timedelta(minutes=early); b=start-timedelta(minutes=late)
   if b<=now:continue
   out.append(dict(date=r['date'],venue=r['venue'],race=r['race'],field=field,start=a.isoformat(),stop=b.isoformat(),sources=sources,pose_model=config['pose_model'],horses=[{'no':h['no'],'name':h['name']} for h in r['horses'] if not h.get('cancelled')],seconds=45))
 return out

def attempt(spec,runner):
 for s in spec['sources']:
  try:
   rows=runner(dict(spec,source=s['source']))
   if rows:
    for row in rows:row['source']=s['provider']+' / OCR candidate; phase not verified'
    return rows
  except Exception as e:print(s['provider'],type(e).__name__,flush=True)
 return []

def main():
 from live_pose import run
 import time
 p=argparse.ArgumentParser();p.add_argument('--races',required=True);p.add_argument('--config',required=True);p.add_argument('--out',default='live_observations.json');p.add_argument('--watch',action='store_true');a=p.parse_args()
 if os.getenv('VIDEO_USE_AUTHORIZED')!='yes':raise SystemExit('Video authorization required')
 config=json.loads(Path(a.config).read_text());out=Path(a.out);done=set()
 rows=json.loads(out.read_text()) if out.exists() else []
 while True:
  now=datetime.now(TZ); jobs=build(json.loads(Path(a.races).read_text()),config,now)
  for j in jobs:
   key=tuple(j[k] for k in ('date','venue','race','field'))
   now=datetime.now(TZ)
   if key in done or not datetime.fromisoformat(j['start'])<=now<datetime.fromisoformat(j['stop']):continue
   done.add(key);rows.extend(attempt(j,run));tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False));tmp.replace(out)
  if not a.watch or not jobs:break
  time.sleep(10)
if __name__=='__main__':main()
