"""Report actual pre-race place forecasts with verified official payouts."""
from datetime import datetime
from pathlib import Path
import json, math

REFERENCE_MIN=.80
def timestamp(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError('timezone required')
    return t
def empty():
    return dict(saved=0,n=0,hit=0,roi_n=0,stake=0,returned=0)
def check(key,c,r):
    try:
        p=c['picks']['place'];m=r['models'][p['model']]['picks']['place']
        at=timestamp(r['at']); selected=timestamp(c['selected_at']); start=timestamp(r['start'])
        ids=set(map(str,r['active']))
        assert timestamp(r['main_at'])<=at<=selected<start
        assert c['at']==r['at'] and str(p['choice']) in ids and len(ids)>=5
        assert str(p['choice'])==str(m['choice']) and p['p']==m['p']
        assert isinstance(p['p'],(float,int)) and not isinstance(p['p'],bool) and math.isfinite(p['p']) and 0<=p['p']<=1
        return p,ids
    except (KeyError,TypeError,ValueError,AssertionError):return None
def grade_verified(p):
    try:return p['grade'] in ('A','S') and p['n']>=40 and p['days']>=5 and p['lower']>=(.8 if p['grade']=='S' else .7) and p['p']>=(.8 if p['grade']=='S' else .7)
    except (KeyError,TypeError):return False
def aggregate(state,day):
    choices=state.get('accuracy_first_v1',{}).get('decisions',{})
    records=state.get('records',{})
    groups={k:empty() for k in ('all','verified','reference')}
    venues={}
    excluded=0
    for key,c in choices.items():
        if not key.startswith(day+'|'):continue
        r=records.get(key)
        checked=check(key,c,r) if r else None
        if not checked:excluded+=1;continue
        p,ids=checked
        o=r.get('outcome') or {}
        out=o.get('place')
        # A verified 1st/2nd/3rd finish can establish hits without knowing payout.
        # Comparison settlement already excludes starter changes and tied/incomplete races.
        try:
            w=o['win'];pairs=o['pair'];wide=o['wide']
            assert len(w)==1 and len(pairs)==1 and len(wide)==3
            top2=set(next(iter(pairs)).split('-'))
            top3={n for pair in wide for n in pair.split('-')}
            assert len(top2)==2 and len(top3)==3 and set(w)<=top2<=top3<=ids
            assert {frozenset(x.split('-')) for x in wide}=={frozenset((a,b)) for a in top3 for b in top3 if a!=b}
            winners=top2 if len(ids)<=7 else top3
        except (KeyError,TypeError,AttributeError,AssertionError,StopIteration):winners=None
        eligible=winners is not None
        payout_ok=eligible and isinstance(out,dict) and set(out)==winners and all(isinstance(v,int) and not isinstance(v,bool) and v>0 for v in out.values())
        subset=['all']
        if grade_verified(p):subset.append('verified')
        if p['p']>=REFERENCE_MIN:subset.append('reference')
        venue=key.split('|')[1]
        per=venues.setdefault(venue,{k:empty() for k in groups})
        for name in subset:
            for s in (groups[name],per[name]):
                s['saved']+=1
                if eligible:
                    s['n']+=1;s['hit']+=int(str(p['choice']) in winners)
                if payout_ok:
                    s['roi_n']+=1;s['stake']+=100;s['returned']+=out.get(str(p['choice']),0)
    return dict(date=day,groups=groups,venues=venues,excluded=excluded)
def load(state_path,day):
    p=Path(state_path).parent/'model-compare-v1.json'
    try:
        return aggregate(json.loads(p.read_text(encoding='utf8')),day)
    except (OSError,ValueError,TypeError,AttributeError) as e:
        return dict(date=day,error=type(e).__name__)
def pct(a,b):
    return f'{a/b*100:.1f}%' if b else '対象なし'
def report_lines(r):
    info=r.get('place_evaluation',{})
    if not info or info.get('error'):
        return ['■ 複勝：発走前比較データ未取得／確認不能']
    lines=[]
    for k,label in [('all','複勝（全対象・1R1頭）'),('verified','複勝（検証済みA/S）'),('reference','複勝（推定80%以上・参考）')]:
        s=info['groups'][k]
        lines.append(f"■ {label}：{s['hit']}/{s['n']}点 的中率 {pct(s['hit'],s['n'])}｜仮想回収率 {pct(s['returned'],s['stake'])}｜収支 {s['returned']-s['stake']:+,}円（払戻確認 {s['roi_n']}点）｜未照合 {s['saved']-s['n']}R")
    if info['excluded']:lines.append(f"複勝予測照合除外 {info['excluded']}R")
    lines.append('複勝は確定着順で的中照合。回収率は公式払戻確認分のみ。A/Sと80%以上は重複あり。仮想各100円。')
    return lines
def insert(text,r):
    lines=text.splitlines()
    lines[3:3]=report_lines(r)
    return '\n'.join(lines)
