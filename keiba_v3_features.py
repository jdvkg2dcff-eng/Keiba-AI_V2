"""Pre-race feature extensions and prospective validation. Missing data remain missing."""
import math,re
from collections import defaultdict
from datetime import datetime
from statistics import mean
def num(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def field(h,*names):
    for n in names:
        x=num(h.get(n))
        if x is not None:return x
    return None
def date(x):
    try:return datetime.strptime(str(x).replace('-',''),'%Y%m%d').date()
    except ValueError:return None
def corner(h,m):
    rows=[]
    for i in range(1,9):
        a=re.findall(r'\d+',str(m.get('コーナー通過順'+str(i)) or ''))
        if len(a)>=3 and str(h.get('馬番')) in a:rows.append(a.index(str(h['馬番']))/(len(a)-1))
    return rows
def obs(h,m):
    c=corner(h,m);w=field(h,'負担重量','斤量');f=field(h,'上がり3F','上り3F','上がり３Ｆ','上り３Ｆ','上がり')
    if f is not None and 250<=f<=650:f/=10
    if f is not None and not 25<=f<=65:f=None
    return {'load':w if w is not None and 35<=w<=80 else None,'finish3f':f,'corners':c,'birth':str(h.get('生年月日') or '')}
def shrink(a,b,cap=2.5):
    if len(a)<3 or len(b)<3:return 0.
    n=min(len(a),len(b));return max(-cap,min(cap,(mean(a)-mean(b))/10*n/(n+8)))
def build(hist,fields):
    # Each historical race's opponents are evaluated using only earlier dates.
    prior=defaultdict(list);byday=defaultdict(list);f3=defaultdict(list)
    for k,rows in fields.items():byday[k[0]].append(rows)
    for day in sorted(byday):
        for rows in byday[day]:
            for x in rows.values():
                rivals=[mean(prior[z['horse']][-5:]) for z in rows.values() if z['horse']!=x['horse'] and prior[z['horse']]]
                x['opp']=mean(rivals) if len(rivals)>=3 else None
                if x.get('finish3f') is not None:f3[(x['venue'],x['dist'],x['going'],x['surface'])].append(x['finish3f'])
        for rows in byday[day]:
            for x in rows.values():prior[x['horse']].append(x['y'])
    for a in hist.values():
        prev=None
        for x in reversed(a):
            d=date(x['day']);p=date(prev['day']) if prev else None
            x['rest_days']=(d-p).days if d and p and d>p else None
            x['jockey_changed']=x['jockey']!=prev['jockey'] if prev and x['jockey'] and prev['jockey'] else None
            x['venue_changed']=x['venue']!=prev['venue'] if prev else None
            prev=x
    return f3
def extra(a,src,r,m,f3):
    notes=[];e={};effects={};a=a[:30];today=date(r['date']);last=a[0] if a else None
    s=m.get('芝ダート区分');d=num(m.get('距離'));going=m.get('馬場');v=r['venue']
    same=[x for x in a if x['surface']==s and x['dist'] and d and abs(x['dist']-d)<=200]
    o=[x['opp'] for x in a[:5] if x.get('opp') is not None]
    effects['opponent']=max(-2,min(2,(mean(o)-50)/12*len(o)/(len(o)+5))) if o else 0
    notes.append(f'相手関係：近5走のうち対戦相手の事前成績を確認できた{len(o)}走。'+(f'相手平均{mean(o):.0f}/100（代理指標）。' if o else '補正なし。'))
    e['opponent_runs']=len(o)
    prevday=date(last['day']) if last else None;rest=(today-prevday).days if today and prevday else None
    def band(n):return 0 if n<8 else 1 if n<22 else 2 if n<46 else 3
    rest_a=[x['y'] for x in a if rest is not None and x.get('rest_days') is not None and band(x['rest_days'])==band(rest)]
    rest_b=[x['y'] for x in a if rest is not None and x.get('rest_days') is not None and band(x['rest_days'])!=band(rest)]
    effects['rest']=shrink(rest_a,rest_b);e['rest_runs']=len(rest_a)
    notes.append(f'休養：前走から{rest if rest is not None else "不明"}日、近い間隔の過去走{len(rest_a)}件。')
    w=obs(src,m)['load'];weights=[x for x in same if x.get('load') is not None];w_a=[x['y'] for x in weights if w is not None and abs(x['load']-w)<=1];w_b=[x['y'] for x in weights if w is not None and abs(x['load']-w)>1]
    effects['weight']=shrink(w_a,w_b);e['load_runs']=len(w_a)
    notes.append('斤量：'+(f'{w:g}kg、同程度の実績{len(w_a)}走。' if w is not None else '未取得。'))
    corners=[x['corners'] for x in same if len(x.get('corners',[]))>=2]
    e['corner_runs']=len(corners)
    gain=[x[0]-x[-1] for x in corners]
    effects['corner']=max(-1.5,min(1.5,mean(gain)*5*len(gain)/(len(gain)+8))) if gain else 0
    notes.append(f'位置取り：近似距離の通過順{len(corners)}走。'+(f'最初→最後のコーナーで相対位置平均{mean(gain)*100:+.1f}pt改善（代理指標）。' if gain else '未取得。')+' 正確なスタート反応は未測定。')
    speed=[]
    for x in same[:8]:
        ref=f3.get((x['venue'],x['dist'],x['going'],x['surface']),[])
        if x.get('finish3f') is not None and len(ref)>=20:speed.append(mean(ref)-x['finish3f'])
    e['finish_runs']=len(speed)
    effects['finish']=max(-2,min(2,mean(speed)*.75*len(speed)/(len(speed)+5))) if speed else 0
    notes.append(f'上がり：同条件基準と比較できた{len(speed)}走。'+(f'平均{mean(speed):+.2f}秒優位。' if speed else '未取得・補正なし。'))
    j=str(src.get('騎手名') or '');changed=bool(last and j and last['jockey'] and j!=last['jockey'])
    j_a=[x['y'] for x in same if x.get('jockey_changed') is changed];j_b=[x['y'] for x in same if x.get('jockey_changed') is (not changed)]
    effects['jockey_change']=shrink(j_a,j_b) if j and last else 0
    notes.append(f'乗り替わり：'+('あり' if changed else 'なし' if last and j and last['jockey'] else '不明')+f'、同条件の比較{len(j_a)}走。')
    born=date(src.get('生年月日'));age=today.year-born.year if born and today else None
    matched=[x for x in same if last and x['band']==last['band']]
    recent=[x['y'] for x in matched[:5]];older=[x['y'] for x in matched[5:12]]
    effects['trend']=shrink(recent,older,2) if age is not None else 0
    notes.append(f'成長・加齢：暦年齢{age if age is not None else "不明"}、近い条件の近走と以前の比較。年齢だけでは加減点しない。')
    away=[x['y'] for x in same if x.get('venue_changed') is True];home=[x['y'] for x in same if x.get('venue_changed') is False]
    effects['venue_move']=shrink(away,home,1.5) if last and last['venue']!=v else shrink(home,away,1.5) if last else 0
    notes.append(f'遠征代理：前走と競馬場'+('相違' if last and last['venue']!=v else '同一' if last else '不明')+f'、移動時比較{len(away)}走。実輸送は未確認。')
    notes.append('実映像：パドック・返し馬の自動取得元未確認。映像評価の推測加点なし。')
    return max(-6,min(6,sum(effects.values()))),effects,e,notes

def market(horses,raw):
    vals={}
    for h in horses:
        if h.get('cancelled'):continue
        no=str(h['no']);x=field(raw.get(no,{}),'単勝オッズ','単勝倍率')
        if x is None:x=num(h.get('odds'))
        if x is None or x<1:return None
        vals[no]=x
    if len(vals)<3 or list(vals.values()).count(min(vals.values()))!=1:return None
    return min(vals,key=vals.get)
def audit(rows,records,topfn):
    groups=defaultdict(lambda:[0,0]);tags=defaultdict(int);missing=defaultdict(int);horse_n=0;market_n=market_hits=base_hits=0
    for row in rows:
        rec=records.get(row['key'],{});venue=row['key'].split('|')[1];win=next(iter(row['outcome']['win']))
        for variant in ('base','candidate'):
            for kind in ('win','pair','wide'):
                k,p=topfn(row[variant],kind);hit=int(k in row['outcome'][kind])
                for g in ((venue,variant,kind),( '確率帯',variant,kind,str(int(p*10)*10))):
                    z=groups['|'.join(g)];z[0]+=1;z[1]+=hit
        for b in rec.get('graded',[]):
            if b['kind'] in row['outcome']:
                z=groups['|'.join(('信頼度',b['source'],b['grade'],b['kind']))];z[0]+=1;z[1]+=int(b['key'] in row['outcome'][b['kind']])
        for h in rec.get('features',{}).values():
            horse_n+=1
            for field,val in h.items():
                if val is None:missing[field]+=1
        pred,_=topfn(row['candidate'],'win')
        if rec.get('market'):
            market_n+=1;market_hits+=int(rec['market']==win);base_hits+=int(pred==win)
        if pred==win:continue
        ev=rec.get('features',{});a=ev.get(pred,{});b=ev.get(win,{})
        if not a or not b:tags['比較データ不足']+=1;continue
        suspect=[]
        for label,key in [('クラス・相手','klass'),('馬場','going'),('展開適性','pace'),('近走','recent'),('騎手','jockey'),('距離','distance')]:
            x=num(a.get(key));y=num(b.get(key))
            if x is not None and y is not None and y-x>=10:suspect.append(label)
        if not suspect:tags['差を説明できない']+=1
        for label in suspect:tags[label+'の再検証候補']+=1
    return {'races':len(rows),'groups':{k:{'n':v[0],'hits':v[1],'rate':v[1]/v[0]} for k,v in groups.items()},'missing':dict(missing),'horses':horse_n,'miss_hypotheses':dict(tags),'market':{'n':market_n,'market_hits':market_hits,'candidate_hits':base_hits},'note':'発走前予測と確定結果のみ。外れの要因候補は因果推定ではない。人気比較は発走前オッズ全頭取得時のみ。'}
