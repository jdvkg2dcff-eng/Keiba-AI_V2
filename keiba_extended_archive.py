"""Stream every available validated archive month, no future-day information. Separate audit only."""
import datetime as dt
import json, argparse
from pathlib import Path
from collections import defaultdict
import keiba_extended_research as e
import keiba_long_history as h

def gather(acc,stats,nr):
    for name,x in stats.items():
        a=acc[name];a['n']+=x['n'];a['races']+=x['races'];a['days']+=x['days']
        for i in range(3):
            a['hit'][i]+=x['hit'][i];a['base_sum'][i]+=(x['base'][i] or 0)*x['n'];a['total'][i]+=nr*(i+1)
def finish(acc):
    return {n:{'n':a['n'],'races':a['races'],'days':a['days'],'hit':a['hit'],'rates':[v/a['n'] if a['n'] else None for v in a['hit']], 'base':[v/a['n'] if a['n'] else None for v in a['base_sum']], 'recall':[x/y if y else None for x,y in zip(a['hit'],a['total'])]} for n,a in acc.items()}
def audit(root,cutoff):
    cut=(cutoff-dt.timedelta(days=60)).strftime('%Y%m%d');end=cutoff.strftime('%Y%m');day=cutoff.strftime('%Y%m%d');book=e.u.Book()
    a,b=[{name:dict(n=0,races=0,days=0,hit=[0]*3,base_sum=[0.]*3,total=[0]*3) for name,_ in e.RULES} for _ in range(2)];sizes=[0,0];loaded=[];skipped={}
    for p in sorted((root/'raw').glob('*.zip')):
        stamp=p.stem
        if stamp not in set(h.months(end)):continue
        try:days=e.u.group_source([h.read_month(p.read_bytes(),stamp)],day)
        except Exception as exc:skipped[stamp]=type(exc).__name__;continue
        if not days:skipped[stamp]='no complete races';continue
        batch=[[],[]]
        for d in sorted(days):
            pending=[]
            for k,m,rows in days[d]:
                x,notes=book.project(rows,m,d);j=int(d>=cut)
                if sum(n['runs']>0 for n in notes)>=len(rows)/2:
                    order=sorted(range(len(rows)),key=lambda i:e.u.rank(rows[i]));batch[j].append((d,k[1],x,order))
                pending.extend(book.observe(rows,m,d))
            book.apply(pending)
        for j,acc in enumerate((a,b)):
            sizes[j]+=len(batch[j]);gather(acc,e.rule_stats(batch[j]),len(batch[j]))
        loaded.append(stamp);print('Extended archive audited',stamp,flush=True)
    return {'months_loaded':loaded,'months_missing':[m for m in h.months(end) if m not in loaded],'skipped':skipped,'policy':e.compare_rules(finish(a),finish(b),*sizes,cut),'note':'過去データの再現のみ。発走前保存予測の実測とは別。採用なし。'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=Path('.keiba-history'));p.add_argument('--cutoff',type=dt.date.fromisoformat,default=h.today());args=p.parse_args();report=audit(args.archive,args.cutoff);h.atomic(args.archive/'extended-report.json',json.dumps(report,ensure_ascii=False,allow_nan=False).encode());print('Extended history:',len(report['months_loaded']),'months')
