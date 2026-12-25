"""Durable derived V3 records in a dedicated Git branch, no raw feed or credentials."""
import os,subprocess,json,sys
from pathlib import Path
BRANCH='keiba-v3-state';STATE=Path('.phase6-state/keiba-v3-state.json')
MARK=Path('.keiba-v3-archive-ok');HEAD=Path('.keiba-v3-archive-head')
def git(*args,data=None,check=True):
    p=subprocess.run(['git',*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
    if check and p.returncode:raise RuntimeError('git '+args[0]+' failed')
    return p
def validate(b):
    if len(b)>90_000_000:raise ValueError('state too large')
    s=json.loads(b);assert s['version']=='v3-20261225-1' and isinstance(s['records'],dict)
    return s
def restore():
    MARK.unlink(missing_ok=True);HEAD.unlink(missing_ok=True)
    ls=git('ls-remote','--exit-code','--heads','origin',BRANCH,check=False)
    if ls.returncode==2:MARK.write_text('new');return
    if ls.returncode:raise RuntimeError('archive lookup failed')
    git('fetch','--no-tags','origin','refs/heads/'+BRANCH)
    head=git('rev-parse','FETCH_HEAD').stdout.decode().strip()
    b=git('show',head+':v3_state.json').stdout;remote=validate(b)
    local=validate(STATE.read_bytes()) if STATE.exists() else {'version':remote['version'],'records':{}}
    for k,v in remote['records'].items():
        old=local['records'].get(k)
        if old is None or ('outcome' in v and 'outcome' not in old) or ('outcome' in v)==('outcome' in old) and v['saved_at']>old['saved_at']:
            local['records'][k]=v
    STATE.parent.mkdir(parents=True,exist_ok=True);tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(local,ensure_ascii=False,separators=(',',':')),encoding='utf8');tmp.replace(STATE)
    HEAD.write_text(head);MARK.write_text('restored')
def backup():
    if not MARK.exists() or not STATE.exists():raise RuntimeError('restore not successful, refusing backup')
    b=STATE.read_bytes();validate(b);parent=HEAD.read_text().strip() if HEAD.exists() else None
    if parent and git('show',parent+':v3_state.json').stdout==b:return
    blob=git('hash-object','-w','--stdin',data=b).stdout.decode().strip()
    tree=git('mktree',data=f'100644 blob {blob}\tv3_state.json\n'.encode()).stdout.decode().strip()
    args=['-c','user.name=KeibaAI V3','-c','user.email=actions@users.noreply.github.com','commit-tree',tree]
    if parent:args+=['-p',parent]
    commit=git(*args,data=b'Update V3 prospective validation archive\n').stdout.decode().strip()
    # Remote updates are never forced. A creation race is also rejected by lease.
    git('push','origin',commit+':refs/heads/'+BRANCH)
    print('V3 durable archive saved')
if __name__=='__main__':
    try: {'restore':restore,'backup':backup}[sys.argv[1]]()
    except Exception as e: print('V3 archive:',type(e).__name__);sys.exit(1)
