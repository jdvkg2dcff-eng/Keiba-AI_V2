"""Small, bounded horse/jockey/course feature effects; all observations predate event."""
import math
from statistics import mean, pstdev
from collections import defaultdict
def bounded(x,a,b):return max(a,min(b,x))
def delta(a,b,min_a=3,min_b=3,mass=10,cap=4):
    if len(a)<min_a or len(b)<min_b:return 0.
    return bounded((mean(a)-mean(b))/8*min(len(a),len(b))/(min(len(a),len(b))+mass),-cap,cap)
def similar(x,v,d,s):
    return x.get('venue')==v and x.get('surface')==s and d is not None and x.get('dist') is not None and abs(x['dist']-d)<=200
def build_courses(hist):
    # Mean performance by realized running position and starting gate; association, not causal.
    pools=defaultdict(lambda:defaultdict(lambda:[0,0.]))
    for a in hist.values():
        for x in a:
            if not x.get('dist'):continue
            key=(x['venue'],x['surface'],int(round(x['dist']/200)))
            for group in ('all','style:'+str(x.get('style')),'gate:'+str(x.get('gate_group'))):
                if group.endswith('None'):continue
                item=pools[key][group];item[0]+=1;item[1]+=x['y']
    return pools
def course_effect(pools,v,d,s,group):
    if not d or group.endswith('None'):return 0.,0
    rows=[pools.get((v,s,b),{}) for b in range(int(round(d/200))-1,int(round(d/200))+2)]
    n=sum(x.get(group,[0,0])[0] for x in rows);total=sum(x.get(group,[0,0])[1] for x in rows)
    m=sum(x.get('all',[0,0])[0] for x in rows);full=sum(x.get('all',[0,0])[1] for x in rows)
    if n<40 or m-n<40:return 0.,n
    diff=(total/n-(full-total)/(m-n))/12*n/(n+80)
    return bounded(diff,-2,2),n
def traits(a,q,src,r,m,pools):
    a=a[:30];v=r['venue'];s=m.get('芝ダート区分')
    try:d=float(m.get('距離'))
    except (ValueError,TypeError):d=None
    jockey=str(src.get('騎手名') or '')
    notes=[];e={};profile=q.setdefault('raceflow_profile',{})
    y=[x['y'] for x in a[:12]]
    if len(y)>=5:
        sd=pstdev(y);factor=1+bounded((sd-28)/60,-.22,.22)*len(y)/(len(y)+8)
        old=profile.get('variation',1) or 1
        profile['variation']=bounded(float(old)*factor,.75,1.25)
        notes.append(f"馬の個性：近{len(y)}走の着順百分位のばらつき{sd:.1f}。"+('比較的安定。' if sd<22 else '成績の振れが大きい。' if sd>33 else '中程度の変動。'))
        e['variability_n']=len(y)
    else:notes.append('馬の安定性：過去走不足。')
    eligible=[x for x in a if x['surface']==s and x.get('style') is not None]
    front=[x['y'] for x in eligible if x['style']=='front'];other=[x['y'] for x in eligible if x['style']!='front']
    dependence=delta(front,other)
    if len(front)>=3 and len(other)>=3:
        notes.append(f"位置取り依存：先行時{len(front)}走平均{mean(front):.0f}、それ以外{len(other)}走平均{mean(other):.0f}（着順百分位）。")
    else:notes.append('位置取り依存：比較できる実績不足。')
    # Combination residual compares same horse under like conditions. No identity-only acceleration.
    matched=[x for x in a if similar(x,v,d,s) and x.get('band')==m.get('_personality_band') and x.get('jockey')]
    pair=[x['y'] for x in matched if x['jockey']==jockey and jockey];others=[x['y'] for x in matched if x['jockey']!=jockey]
    synergy=delta(pair,others,3,3,10,3)
    if len(pair)>=3 and len(others)>=3:
        notes.append(f"騎手との相性：同場・近似距離・同クラス帯で現騎手{len(pair)}走平均{mean(pair):.0f}／他騎手{len(others)}走平均{mean(others):.0f}。")
    else:notes.append(f"騎手との相性：同条件の現騎手{len(pair)}走、比較対象{len(others)}走。補正なし。")
    style=q.get('style')
    try:gate=int(src.get('枠番'))
    except (ValueError,TypeError):gate=None
    group='inner' if gate and gate<=4 else 'outer' if gate else None
    sty,ns=course_effect(pools,v,d,s,'style:'+str(style))
    gat,ng=course_effect(pools,v,d,s,'gate:'+str(group))
    notes.append(f"コース特性：同場・近似距離の脚質実績{ns}走／枠群{ng}走。"+('過去傾向の小幅補正。' if sty or gat else '十分な比較差・件数なし、補正なし。'))
    e.update(pair_runs=len(pair),other_jockey_runs=len(others),course_style_runs=ns,course_gate_runs=ng,front_runs=len(front),nonfront_runs=len(other))
    return {'dependence':dependence,'synergy':synergy,'course':bounded(sty+gat,-3,3)},e,notes
def scenario_adjust(h,pace,leaders):
    a=h.get('_traits',{});d=a.get('dependence',0)
    # Natural early leaders with strong position dependence benefit when lead attainable;
    # contested leads increase uncertainty. Do not claim observed traffic vulnerability.
    if h.get('style')=='front':
        situ={'slow':.65,'middle':.15,'high':-.45}[pace]-(.15*max(0,leaders-1))
    else:situ={'slow':-.20,'middle':0.,'high':.20}[pace]
    return bounded(a.get('synergy',0)+a.get('course',0)+d*bounded(situ,-1,1),-5,5)
