"""Scheduled collection from explicitly authorized, configured public pages.
No paywall bypass, invented rating, or inference from post-race data.
"""
import os,json,re,math,time,urllib.request,urllib.parse,urllib.robotparser
from datetime import datetime
from pathlib import Path
from collections import defaultdict

def parse_page(html, spec, races, now):
 from bs4 import BeautifulSoup
 soup=BeautifulSoup(html,'html.parser'); out=[]
 race=next((r for r in races if (r['date'],r['venue'],r['race'])==(spec['date'],spec['venue'],int(spec['race']))),None)
 if not race or race.get('completed'): return out
 try:
  start=datetime.fromisoformat(race['date']+'T'+str(race['time']).replace(':','').zfill(4)[:2]+':'+str(race['time']).replace(':','').zfill(4)[2:]).replace(tzinfo=now.tzinfo)
 except (ValueError,KeyError): return out
 if now>=start:return out
 for row in soup.select(spec['row_selector']):
  def get(key):
   sel=spec.get(key+'_selector'); el=row.select_one(sel) if sel else None
   return el.get_text(' ',strip=True) if el else ''
  no=get('number'); name=get('name'); evidence=get('text'); published=get('published')
  if not re.fullmatch(r'\d{1,2}',no) or not evidence or not published:continue
  try: stamp=datetime.fromisoformat(published)
  except ValueError:continue
  if stamp.tzinfo is None or not stamp<=now or stamp>=start:continue
  horses=[h for h in race['horses'] if h['no']==int(no) and h['name']==name and not h.get('cancelled')]
  if len(horses)!=1:continue
  grade=get('grade'); mapping=spec.get('grade_map',{}); score=mapping.get(grade)
  if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=100:score=None
  out.append(dict(date=race['date'],venue=race['venue'],race=race['race'],no=int(no),name=name,field=spec['field'],observed_at=stamp.isoformat(),source=spec['url'],evidence=evidence[:300],score=score,status='source grade mapped; uncalibrated' if score is not None else 'text collected; no validated score'))
 return out

def collect(races,now):
 if os.getenv('EXTRA_PAGE_USE_AUTHORIZED')!='yes':return []
 try: specs=json.loads(os.getenv('EXTRA_PAGE_CONFIG','[]'))
 except ValueError:return []
 out=[]; agent='KeibaAI authorized importer'; rules={}
 for spec in specs[:10]:
  try:
   if spec['field'] not in ('training','comment'):continue
   if spec['date']!=now.date().isoformat():continue
   url=spec['url']; p=urllib.parse.urlparse(url)
   if p.scheme!='https' or not p.hostname or p.username or p.password:continue
   if p.hostname not in rules:
    rp=urllib.robotparser.RobotFileParser(); rp.set_url('https://'+p.hostname+'/robots.txt'); rp.read();rules[p.hostname]=rp
   rp=rules[p.hostname]
   if not rp.can_fetch(agent,url):continue
   time.sleep(max(5,rp.crawl_delay(agent) or 0))
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':agent}),timeout=15) as r:
    if urllib.parse.urlparse(r.geturl()).hostname!=p.hostname:continue
    html=r.read(2_000_001)
   if len(html)<=2_000_000:out.extend(parse_page(html,spec,races,now))
  except Exception as exc:print('Extra page skipped:',type(exc).__name__,flush=True)
 return out
