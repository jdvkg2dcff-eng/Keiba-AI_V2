"""KeibaAI independent freshness monitor; dispatch only, never cancels or alters saved predictions."""
import json, os, time
from datetime import datetime, timedelta
from urllib.request import Request, urlopen
from urllib.parse import urlencode, quote
from zoneinfo import ZoneInfo

JST=ZoneInfo('Asia/Tokyo')
REPO='jdvkg2dcff-eng/Keiba-AI_V2'
PUBLIC='https://jdvkg2dcff-eng.github.io/Keiba-AI_V2/data/races.json'
WORKFLOW='update-races.yml'
BUSY={'queued','in_progress','waiting','requested','pending'}
def parse(t):
    x=datetime.fromisoformat(str(t).replace('Z','+00:00'))
    if x.tzinfo is None:raise ValueError('timezone')
    return x
def now_jst():return datetime.now(JST)
def public_status(now,rows):
    if not isinstance(rows,list) or not rows:raise ValueError('invalid data')
    today=[]
    for r in rows:
        if not isinstance(r,dict) or r.get('date')!=now.date().isoformat():continue
        if not isinstance(r.get('horses'),list) or len(r['horses'])<3:continue
        try:
            t=parse(r['updated_at'])
            if t>now+timedelta(minutes=2):continue
            today.append(t)
        except (ValueError,TypeError,KeyError):pass
    if not today:return ('NO_TODAY',None)
    # Oldest timestamp detects incomplete publication; do not treat one fresh race as all fresh.
    age=max(0,int((now-min(today)).total_seconds()/60))
    return ('STALE' if age>=25 else 'FRESH',age)
def request(url,token=None,data=None):
    headers={'User-Agent':'KeibaAI-recovery-v2','Cache-Control':'no-cache'}
    if token:headers.update(Authorization='Bearer '+token,Accept='application/vnd.github+json',**{'X-GitHub-Api-Version':'2022-11-28'})
    if data is not None:headers['Content-Type']='application/json'
    with urlopen(Request(url,headers=headers,data=json.dumps(data).encode() if data is not None else None),timeout=25) as r:
        raw=r.read(32_000_001)
        if len(raw)>32_000_000:raise ValueError('response too large')
        return json.loads(raw) if raw else None
def api(path,token,data=None):
    return request('https://api.github.com/repos/'+REPO+path,token,data)
def decision(now,health,runs):
    if any(r.get('status') in BUSY or r.get('status')!='completed' for r in runs):
        return 'BUSY','本体が実行中・待機中。重複起動しません。'
    latest=max(runs,key=lambda r:parse(r['created_at']),default=None)
    if health=='FRESH':return 'HEALTHY','当日公開データ正常。'
    if now.hour<8 or (now.hour==22 and now.minute>=55) or now.hour>22:
        return 'OUTSIDE','監視対象時間外。'
    if latest:
        age=(now-parse(latest['created_at'])).total_seconds()/60
        # Retry at most once per 25 min, or one per hour when today is unconfirmed.
        cooldown=60 if health=='NO_TODAY' and latest.get('conclusion')=='success' else 25
        if age<cooldown:return 'COOLDOWN',f'直近起動から{int(age)}分。次の監視まで待機。'
    # Source may be unpublished/offline. Never bypass authorization or force running job cancellation.
    return 'DISPATCH','公開データ遅延・未取得。本体を新規実行します。'
def notify(message):
    url=os.environ.get('DISCORD_WEBHOOK_URL','').strip()
    if not url.startswith(('https://discord.com/api/webhooks/','https://discordapp.com/api/webhooks/')):
        print('Discord webhook not configured; status in Actions only.');return False
    try:
        request(url,data={'content':message,'allowed_mentions':{'parse':[]}})
        return True
    except Exception as e:
        print('Discord通知失敗:',type(e).__name__);return False
def main():
    now=now_jst();token=os.environ['GH_TOKEN'];branch=os.environ['DEFAULT_BRANCH']
    state='UNREACHABLE';age=None
    try:state,age=public_status(now,request(PUBLIC+'?recovery='+str(int(time.time()))))
    except Exception as e:print('Public data check:',type(e).__name__)
    base='/actions/workflows/'+WORKFLOW
    try:
        wf=api(base,token)
        if wf.get('state')!='active':
            print('Main workflow not active:',wf.get('state'));raise RuntimeError('workflow_disabled')
        # Query all statuses over latest 50 + explicit active checks to avoid a stale/running job outside recent results.
        runs=api(base+'/runs?'+urlencode({'branch':branch,'per_page':50}),token)['workflow_runs']
        for status in ('queued','in_progress','waiting','requested','pending'):
            more=api(base+'/runs?'+urlencode({'branch':branch,'status':status,'per_page':1}),token)['workflow_runs']
            runs.extend(more)
        action,msg=decision(now,state,runs)
        print('JST',now.isoformat(),'status',state,'age',age,'action',action,msg)
        if action=='DISPATCH':
            # Recheck to reduce race against the normal scheduler.
            recent=api(base+'/runs?'+urlencode({'branch':branch,'per_page':5}),token)['workflow_runs']
            action,msg=decision(now,state,recent)
            if action=='DISPATCH':
                api(base+'/dispatches',token,{'ref':branch})
                msg='【KeibaAI 自動復旧】更新を再起動しました。公開成功は次回の監視で確認します。'
                print(msg)
                notify(msg+'\nhttps://github.com/'+REPO+'/actions')
            else:print(msg)
        if os.environ.get('GITHUB_STEP_SUMMARY'):
            with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf-8') as f:f.write(f'### 更新監視\n\n公開状態: {state} / 経過: {age} 分 / 判定: {action}\n\n{msg}\n')
    except Exception as e:
        print('Recovery failed:',type(e).__name__)
        # Avoid repeatedly alerting every 15 minutes for permanent failures.
        if 0<=now.minute<15:notify('【KeibaAI 更新監視】復旧を実行できません。Actionsの監視ログを確認してください。\nhttps://github.com/'+REPO+'/actions')
        raise SystemExit('監視・再起動失敗。Actions権限またはworkflow状態を確認。') from None
if __name__=='__main__':main()
