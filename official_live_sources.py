"""Official channel directory and optional YouTube Data API live discovery.
Metadata only; does not download, transcribe, score, or store audiovisual content.
"""
import json, os, re, urllib.request, urllib.parse
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
JST=ZoneInfo('Asia/Tokyo')
# Source: https://keiba-lv-st.jp/link.html and each organiser's official channel.
# Where the directory uses a legacy alias, retain the exact alias as fallback.
CHANNELS={
'帯広':'channel/UCyjlxPcoYAbpwlr5wjUA_5g',
'門別':'channel/UC6tQosgNJOmZUGmtkSvI6zA',
'盛岡':'@IwateKeibaITV','水沢':'@IwateKeibaITV',
'浦和':'channel/UCdtB0m4BIjadiqV3C0Vi9SQ',
'船橋':'channel/UCfnIcvhLkVVCTd86yemmGnQ',
'大井':'channel/UCPSZn8iMXln9o89SpmeJ6wg',
'川崎':'channel/UCF7v-dGy_jQ_7bOi7oab2PA',
'金沢':'channel/UCMRX5ABMJWPR6aWlyZYeKog',
'笠松':'channel/UCmPuLUWCwfAW99ezdCj6ayQ',
'名古屋':'channel/UCuAGB0_QDb68etl8v-JcSzA',
'園田':'c/sonodahimejiweb','姫路':'c/sonodahimejiweb',
'高知':'user/ryomaderby','佐賀':'channel/UCzsYglP_Q86IKATJ0cU-XDw'}
ALIASES={'帯広ばんえい':'帯広','ばんえい':'帯広'}
SHARED={'盛岡','水沢','園田','姫路'}
def normalize(v):
    v=str(v).replace('競馬場','').replace('競馬','').strip()
    return ALIASES.get(v,v)
def api(key, endpoint, **params):
    # Key stays within this runner; never logged nor published.
    req=urllib.request.Request('https://www.googleapis.com/youtube/v3/'+endpoint+'?'+urllib.parse.urlencode({**params,'key':key}),headers={'User-Agent':'KeibaAI live finder'})
    with urllib.request.urlopen(req,timeout=9) as r:
        return json.loads(r.read(1_000_000))
def find(key,path,venue,now,query=api):
    # Channel IDs must match official directory. Legacy custom URL remains a link only.
    if path.startswith('channel/'):cid=path.split('/')[1]
    else:
        if path.startswith('user/'):p={'forUsername':path.split('/')[1]}
        elif path.startswith('@'):p={'forHandle':path}
        elif path=='c/sonodahimejiweb':p={'forHandle':'@sonodahimejiweb'}
        else:return {'status':'CHANNEL_LINK_ONLY'}
        rows=query(key,'channels',part='id,snippet',**p).get('items',[])
        if len(rows)!=1:return {'status':'CHANNEL_LINK_ONLY'}
        if path=='c/sonodahimejiweb' and not re.search('そのだ.*ひめじ',rows[0].get('snippet',{}).get('title','')):return {'status':'CHANNEL_LINK_ONLY'}
        cid=rows[0]['id']
    a=query(key,'search',part='snippet',channelId=cid,type='video',eventType='live',maxResults=10)
    candidates=[]
    for row in a.get('items',[]):
        sn=row.get('snippet',{});vid=row.get('id',{}).get('videoId',''); title=str(sn.get('title',''))
        if sn.get('channelId')!=cid or not re.fullmatch(r'[A-Za-z0-9_-]{11}',vid):continue
        if venue in SHARED and venue not in title:continue
        if not re.search('ライブ|LIVE|中継|配信|パドック|レース|競馬',title,re.I):continue
        candidates.append((vid,title))
    if not candidates:return {'status':'NO_MATCHING_LIVE'}
    details=query(key,'videos',part='liveStreamingDetails,status,snippet',id=','.join(v for v,_ in candidates))
    ok=[]
    for row in details.get('items',[]):
        sn=row.get('snippet',{});d=row.get('liveStreamingDetails',{});vid=row.get('id','')
        if sn.get('channelId')!=cid or sn.get('liveBroadcastContent')!='live' or d.get('actualEndTime'):continue
        try: start=datetime.fromisoformat(d['actualStartTime'].replace('Z','+00:00')).astimezone(JST)
        except (KeyError,ValueError,TypeError):continue
        if start.date()!=now.date() or start>now:continue
        title=next((t for v,t in candidates if v==vid),None)
        if title is not None:ok.append((vid,title,bool(row.get('status',{}).get('embeddable')),start))
    if not ok:return {'status':'NO_MATCHING_LIVE'}
    ok.sort(key=lambda r:('パドック' in r[1],r[3]),reverse=True)
    vid,title,embed,_=ok[0]
    return {'status':'LIVE_FOUND','video_id':vid,'title':title,'embeddable':embed}
def save(path,x):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(path)
def start(r):
    t=str(r['time']).replace(':','').zfill(4)
    if not re.fullmatch(r'\d{4}',t):raise ValueError('bad time')
    return datetime.fromisoformat(r['date']+'T'+t[:2]+':'+t[2:]).replace(tzinfo=JST)
def collect(races,key,cache,now,query=api):
    today=now.date().isoformat()
    if cache.get('day')!=today:cache={'day':today,'venues':{},'calls':0}
    out=cache.setdefault('venues',{})
    eligible=set()
    for r in races:
        try:
            v=normalize(r['venue'])
            if v in CHANNELS and r['date']==today and not r.get('completed') and now<start(r)<=now+timedelta(hours=3):eligible.add(v)
        except (KeyError,ValueError,TypeError):pass
    if key:
        for v in sorted(eligible):
            prev=out.get(v,{})
            try: age=(now-datetime.fromisoformat(prev['checked_at'])).total_seconds()
            except (ValueError,TypeError,KeyError):age=999999
            # One lookup per venue per hour, max 75 searches/day for this install.
            if 0<=age<3600:continue
            if cache.get('calls',0)>=75:break
            cache['calls']=cache.get('calls',0)+1
            try: x=find(key,CHANNELS[v],v,now,query)
            except Exception: x={'status':'API_UNAVAILABLE'}
            out[v]={**x,'checked_at':now.isoformat()}
    for r in races:
        v=normalize(r.get('venue',''));r.pop('official_live',None)
        if v not in CHANNELS:continue
        x={'channel':'https://www.youtube.com/'+CHANNELS[v]+'/live','status':'CHANNEL_LINK_ONLY' if key else 'NO_API_KEY'}
        if r.get('date')==today and key and v in out:
            x.update(out[v])
        r['official_live']=x
    return cache
def main():
    p=Path('data/races.json');c=Path('.phase6-state/official-live-v1.json')
    if not p.exists():return
    races=json.loads(p.read_text(encoding='utf8'))
    if not isinstance(races,list):raise ValueError('race JSON is not list')
    try:cache=json.loads(c.read_text(encoding='utf8'))
    except (ValueError,OSError):cache={}
    cache=collect(races,os.getenv('YOUTUBE_DATA_API_KEY','').strip(),cache,datetime.now(JST))
    save(p,races);save(c,cache)
    print('Official live metadata: updated; no audiovisual content analyzed.')
if __name__=='__main__':main()
