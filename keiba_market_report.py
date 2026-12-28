"""Compact daily audit using the previously saved prospective records."""
from pathlib import Path
import json
def load(state_path,day):
    try:
        from keiba_market_audit_v2 import summary,MARK
        state=json.loads((Path(state_path).parent/'model-compare-v1.json').read_text())
        rows=[(k,v) for k,v in state.get(MARK,{}).get('records',{}).items() if k[:10]==day]
        if not rows:
            old=[(k,v) for k,v in state.get('market_audit_v1',{}).get('records',{}).items() if k[:10]==day]
            if old:return {**summary(old),'version':1}
        return {**summary(rows),'version':2}
    except Exception:return {}
def insert(text,r):
    s=r.get('market_audit',{})
    if not s:return text
    def f(x):return f"{x['hit']}/{x['n']}" if x['n'] else '未照合'
    version=s.get('version',2);m=s['models'];a=s['favorite_miss'];b=s['popular_top3']
    line=f"■ 人気馬・格付検証（V{version}）：{s['settled']}/{s['saved']}R・人気取得照合{s['market_n']}R｜1人気勝利時のAI外れ {f(a)}｜上位3人気決着 {f(b)}\n同一対象単勝：現行 {f(m['current_matched']['win'])} / 市場 {f(m['market']['win'])}｜改良比較 現行 {f(m['current']['win'])} / 格・着差 {f(m['class']['win'])} / 乱数調整 {f(m['class_noise']['win'])}"
    lines=text.splitlines();lines[3:3]=[line];return '\n'.join(lines)
