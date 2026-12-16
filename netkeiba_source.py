"""Opt-in supplemental public horse history. Never fills from odds or current results."""
import os,re,time,urllib.request,urllib.parse,urllib.robotparser
from datetime import date
from collections import defaultdict
from pathlib import Path
CODES={'門別':'30','盛岡':'35','水沢':'36','浦和':'42','船橋':'43','大井':'44','川崎':'45','金沢':'46','笠松':'47','名古屋':'48','園田':'50','姫路':'51','高知':'54','佐賀':'55'}
AGENT='KeibaAI authorized importer'
class Fetcher:
 def __init__(self): self.rules={}; self.count=0
 def get(self,url):
  p=urllib.parse.urlparse(url)
  if p.scheme!='https' or p.hostname not in ('nar.netkeiba.com','db.netkeiba.com'): raise ValueError('host not allowed')
  if p.hostname not in self.rules:
   rp=urllib.robotparser.RobotFileParser(); rp.set_url('https://'+p.hostname+'/robots.txt'); rp.read(); self.rules[p.hostname]=rp
  if not self.rules[p.hostname].can_fetch(AGENT,url): raise PermissionError('robots disallows URL')
  if self.count>=int(os.getenv('NETKEIBA_MAX_REQUESTS','20')): raise RuntimeError('request budget')
  time.sleep(max(5,self.rules[p.hostname].crawl_delay(AGENT) or 0)); self.count+=1
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':AGENT}),timeout=15) as r:
   if urllib.parse.urlparse(r.geturl()).hostname!=p.hostname: raise ValueError('redirected host')
   b=r.read(4_000_001)
  if len(b)>4_000_000: raise ValueError('response too large')
  from bs4 import BeautifulSoup
  return BeautifulSoup(b,'html.parser')
def parse_history(soup,day):
 rows=[]
 for table in soup.select('table'):
  head=table.find('tr'); cols=[x.get_text(strip=True) for x in head.find_all(['th','td'])] if head else []
  if not {'日付','着順','頭数','距離','馬場','通過'}.issubset(cols): continue
  for tr in table.find_all('tr')[1:]:
   cells=tr.find_all('td',recursive=False)
   if len(cells)!=len(cols): continue
   x=dict(zip(cols,[c.get_text(strip=True) for c in cells]))
   try:
    d=date.fromisoformat(x['日付'].replace('/','-')); n=int(x['頭数']); p=int(x['着順']); dist=int(re.search(r'\d+',x['距離']).group())
    if d>=day or not 1<=p<=n or n<2 or not x['距離'].startswith('ダ'): continue
    early=re.fullmatch(r'\d+(?:-\d+)*',x['通過']); e=int(x['通過'].split('-')[0]) if early else None
    rows.append(dict(date=d,dist=dist,going=x['馬場'],score=100*(n-p)/(n-1),early=(e-1)/(n-1) if e and e<=n else None))
   except (ValueError,AttributeError): continue
  if rows: break
 return sorted(rows,key=lambda x:x['date'],reverse=True)
def fill_horse(h,r,rows):
 ratings=h['ratings']; prov=h.setdefault('feature_provenance',{}); day=date.fromisoformat(r['date']); rows=[x for x in rows if x['date']<day]; recent=rows[:5]
 def fill(k,values):
  if k not in ratings and values: ratings[k]=round(sum(values)/len(values),2); prov[k]='netkeiba過去実績・暫定代理評価'
 fill('recent',[x['score'] for x in recent])
 try: dist=int(r['distance']); fill('distance',[x['score'] for x in rows if abs(x['dist']-dist)<=200][:20])
 except (ValueError,TypeError): pass
 if r.get('going') in ('良','稍重','重','不良'): fill('going',[x['score'] for x in rows if x['going']==r['going']][:20])
 ps=[x['early'] for x in recent if x['early'] is not None]
 if ps:
  p=sum(ps)/len(ps); h.setdefault('style','front' if p<=.33 else 'close' if p>=.67 else 'stalk'); fill('pace',[x['score'] for x in rows if x['early'] is not None and abs(x['early']-p)<=.25][:20])
def enrich(races,now):
 if os.getenv('NETKEIBA_USE_AUTHORIZED')!='yes': print('netkeiba: disabled (authorization not confirmed)',flush=True); return
 f=Fetcher(); cache={}
 for r in races:
  if r.get('completed') or r['venue'] not in CODES: continue
  needed=[h for h in r['horses'] if not h.get('cancelled') and any(k not in h['ratings'] for k in ('recent','going','pace','distance'))]
  if not needed: continue
  rid=r['date'][:4]+CODES[r['venue']]+r['date'][5:].replace('-','')+f"{r['race']:02d}"
  try:
   soup=f.get('https://nar.netkeiba.com/race/shutuba.html?race_id='+rid)
   links=defaultdict(set)
   for a in soup.select('a[href]'):
    match=re.search(r'/horse/(\d{10})(?:/|$)',a['href']); name=a.get_text(strip=True)
    if match and name: links[name].add(match.group(1))
   for h in needed:
    ids=links.get(h['name'],set())
    if len(ids)!=1: continue
    hid=next(iter(ids))
    if hid not in cache: cache[hid]=parse_history(f.get('https://db.netkeiba.com/horse/'+hid+'/'),date.fromisoformat(r['date']))
    fill_horse(h,r,cache[hid])
  except Exception as e:
   print('netkeiba:',type(e).__name__,flush=True)
   if isinstance(e,(PermissionError,RuntimeError)): break
