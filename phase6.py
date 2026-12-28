"""Phase 6: chronological features, forecast ledger, outcome evaluation and calibration."""
import json, math, re, hashlib, os, zipfile, io, csv
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
W=dict(recent=25,sp=10,klass=10,distance=10,going=9,time=8,jockey=8,pace=8,bias=5,gate=4,weight=3)
C=dict(body=30,paddock=30,rest=20,warmup=15,transport=5)
def avg(xs): return sum(xs)/len(xs) if xs else None
def clip(x): return max(0,min(100,x))
def val(x): return isinstance(x,(int,float)) and math.isfinite(x) and 0<=x<=100
def weighted(d,w): return sum(w[k]*(d[k] if val(d.get(k)) else 50) for k in w)/sum(w.values())
def rid(r): return f"{r['date']}|{r['venue']}|{r['race']}"
def start(r,now):
 t=str(r.get('time') or '').replace(':','').zfill(4)
 try: return datetime.fromisoformat(r['date']+'T'+t[:2]+':'+t[2:]).replace(tzinfo=now.tzinfo)
 except ValueError: return None
def pos(h,m):
 s=next((m.get('コーナー通過順'+str(i)) for i in range(1,9) if m.get('コーナー通過順'+str(i))), '')
 a=re.findall(r'\d+',s); n=str(h['馬番']); return a.index(n)/max(1,len(a)-1) if n in a and len(a)>=3 else None
def speed(h,m):
 try:
  t=float(h['タイム'])/10; d=float(m['距離']); return d/t if t>0 and d>0 else None
 except (ValueError,KeyError,ZeroDivisionError): return None
def enhance(races,current,history,now):
 from update import key,identity,rank,num
 hs,rs=current; meta={key(m):m for m in rs}; raw={(key(h),int(h['馬番'])):h for h in hs}; hist=defaultdict(list); standards=defaultdict(list); gate_history=defaultdict(list); gate_pool=defaultdict(list); seen=set()
 for hh,rr in history:
  mm={key(m):m for m in rr}
  for h in hh:
   k=key(h); ident=(k,h['馬番']); m=mm.get(k); p=rank(h)
   if ident in seen or not m or not p: continue
   seen.add(ident); hist[identity(h)].append((k,h,m)); v=speed(h,m)
   if v: standards[(k[1],m.get('距離'),m.get('馬場'))].append((k[0],v)); standards[(k[1],m.get('距離'),None)].append((k[0],v))
   gate=num(h.get('枠番')); n=num(m.get('頭数'))
   if gate and n and n>1 and p<=n:
    observation=(k[0],100*(n-p)/(n-1)); gate_history[(k[1],m.get('距離'),int(gate))].append(observation); gate_pool[(k[1],m.get('芝ダート区分'),int(gate))].append(observation)
 for a in hist.values(): a.sort(key=lambda x:x[0],reverse=True)
 refcache={}
 margin_lookup=build_margins(history,key,rank,num)
 for r in races:
  d=r['date'].replace('-',''); k=(d,r['venue'],r['race']); m=meta[k]; earlier=[]
  # Same-day bias only for a genuinely upcoming race; require paid/finished prior race evidence via full placings.
  for pk,pm in meta.items():
   if pk[:2]!=k[:2] or pk[2]>=k[2] or pm.get('芝ダート区分')!=m.get('芝ダート区分') or pm.get('馬場')!=m.get('馬場'): continue
   runners=[h for (hk,_),h in raw.items() if hk==pk and rank(h)]
   if len(runners)<3 or not {1,2,3}.issubset({rank(h) for h in runners}): continue
   earlier.append((pm,runners))
  effects=defaultdict(list)
  for pm,rr in earlier:
   for h in rr:
    p=pos(h,pm); gate=num(h.get('枠番')); y=float(rank(h)<=3)-3/len(rr)
    if p is not None: effects['front' if p<=.33 else 'close' if p>=.67 else 'stalk'].append(y)
    if gate: effects['inner' if gate<=4 else 'outer'].append(y)
  r['bias_info']={'races':len(earlier),'effects':{k:round(sum(v)/(len(v)+20),3) for k,v in effects.items()}}
  for h in r['horses']:
   src=raw[(k,h['no'])]; allpast=[x for x in hist[identity(src)] if x[0][0]<d]; past=allpast[:5]; ratings=h['ratings']; cond=h['condition']; details=h['details']; rest=details.get('rest'); bw=details.get('weight'); change=details.get('change')
   # Use observed related-condition records only; label proxy features.
   proxy=h.setdefault('feature_provenance',{})
   def performance(rows):
    vals=[]
    for _,ph,pm in rows:
     n=num(pm.get('頭数')); p=rank(ph)
     if n and n>1 and p and p<=n: vals.append(100*(n-p)/(n-1))
    return avg(vals)
   dist=num(m.get('距離'))
   h['raceflow_profile']=flow_profile(allpast,dist,rank,num,margin_lookup)
   if 'distance' not in ratings and dist:
    v=performance([x for x in allpast if num(x[2].get('距離')) and abs(num(x[2].get('距離'))-dist)<=200][:20])
    if v is not None: ratings['distance']=v; proxy['distance']='近似距離±200mの実績'
   if 'going' not in ratings and m.get('馬場') in ('良','稍重','重','不良'):
    bands={'良':0,'稍重':1,'重':2,'不良':3}; target=bands[m['馬場']]
    v=performance([x for x in allpast if x[2].get('馬場') in bands and abs(bands[x[2]['馬場']]-target)<=1][:20])
    if v is not None: ratings['going']=v; proxy['going']='隣接馬場状態の実績'
   gate=num(src.get('枠番'))
   if gate:
    obs=[v for day,v in gate_history[(k[1],m.get('距離'),int(gate))] if day<d]
    if len(obs)>=10: ratings['gate']=(sum(obs)+500)/(len(obs)+10); proxy['gate']='同場同距離の過去枠成績（縮小推定）'
   if gate and 'gate' not in ratings:
    obs=[v for day,v in gate_pool[(k[1],m.get('芝ダート区分'),int(gate))] if day<d]
    if len(obs)>=10: ratings['gate']=(sum(obs)+1000)/(len(obs)+20); proxy['gate']='同場・同走路の枠実績（距離混合）'
   if 'body' not in cond and bw and bw>0 and change is not None:
    cond['body']=clip(65-500*abs(change)/bw); proxy['body']='馬体重増減による代理評価・健康状態ではない'
   region={'水沢':'岩手','盛岡':'岩手','川崎':'川崎','浦和':'浦和','船橋':'船橋','大井':'大井','園田':'兵庫','姫路':'兵庫','名古屋':'愛知','笠松':'笠松','金沢':'金沢','高知':'高知','佐賀':'佐賀','門別':'北海道'}.get(k[1]); home=src.get('調教師所属','')
   if region and home:
    details['transportRegion']='同所属地域' if region==home else '所属地域相違（輸送の有無は不明）'
   if rest is not None: cond['rest']=clip(70- max(0,7-rest)*5-max(0,rest-45)*.35)
   if bw and bw>0 and change is not None: ratings['weight']=clip(75-500*abs(change)/bw)
   ps=[p for _,ph,pm in past if (p:=pos(ph,pm)) is not None]
   if ps:
    p=avg(ps); h['style']='front' if p<=.33 else 'close' if p>=.67 else 'stalk'; details['earlyPosition']=round(p,3)
    v=performance([x for x in allpast[:20] if pos(x[1],x[2]) is not None and abs(pos(x[1],x[2])-p)<=.25])
    if v is not None: ratings['pace']=v; proxy['pace']='通常脚質での過去成績（展開適性の代理）'
   z=[]; same=[]; classes=[]
   for pk,ph,pm in past:
    v=speed(ph,pm); refkey=(pk[1],pm.get('距離'),pm.get('馬場'),pk[0]);
    if refkey not in refcache:
     ref=[x for day,x in standards[refkey[:3]] if day<pk[0]]; fallback=len(ref)<20
     if fallback: ref=[x for day,x in standards[(refkey[0],refkey[1],None)] if day<pk[0]]
     refcache[refkey]=(avg(ref),max(.2,float(np.std(ref))),fallback) if len(ref)>=20 else None
    if v and refcache[refkey]:
     a,sd,fallback=refcache[refkey];
     if fallback: proxy['sp']='同場同距離・馬場混合基準'
     z.append(clip(50+15*(v-a)/sd))
     if pk[1]==k[1] and pm.get('距離')==m.get('距離'): same.append(z[-1])
    prize=num(pm.get('1着賞金(円)')); target=num(m.get('1着賞金(円)')); n=num(pm.get('頭数'))
    if prize and target and n and n>1: classes.append(clip(100*(n-rank(ph))/(n-1)+10*math.log(prize/target)))
   if z: ratings['sp']=round(avg(z),2)
   if same: ratings['time']=round(avg(same),2)
   elif z: ratings['time']=round(avg(z),2); proxy['time']='他条件の標準化時計（代理）'
   if classes: ratings['klass']=round(avg(classes),2)
   if len(earlier)>=2:
    ef=r['bias_info']['effects']; gate=num(src.get('枠番')); terms=[ef[x] for x in [h.get('style'), 'inner' if gate and gate<=4 else 'outer' if gate else None] if x in ef]
    if terms: ratings['bias']=clip(50+100*avg(terms)); proxy['bias']='当日の先行終了レース・縮小推定'
   if 'bias' not in ratings: details['biasUnavailable']='同馬場の先行終了レース不足、または脚質・枠情報不足'
  r['coverage']=round(avg([sum(w for k,w in W.items() if val(h['ratings'].get(k)))/100 for h in r['horses']]),3)
  r['condition_coverage']=round(avg([sum(w for k,w in C.items() if val(h['condition'].get(k)))/100 for h in r['horses']]),3)
 return races

# KeibaAI section simulation raceflow-v1
from raceflow import flow_times, flow_times_v1, build_margins, flow_profile
def simulate(r,scale=1.,n=500000,seed=1):
 hs=[h for h in r['horses'] if not h.get('cancelled')]; m=len(hs)
 if m<3:return None
 w=(r.get('_adaptive_weights') or {k:v for k,v in W.items() if k!='weight'}); scores=np.array([weighted(h['ratings'],w)+.12*(weighted({**h['condition'],'body':h['condition'].get('body',h['ratings'].get('weight'))},C)-50) for h in hs]); noise=np.array([9+.45*sum(not val(h['ratings'].get(k)) for k in W)+.25*sum(not val(h['condition'].get(k)) for k in C) for h in hs])*scale
 styles=np.array([(-3 if h.get('style')=='front' else 3 if h.get('style')=='close' else 0) for h in hs]); rng=np.random.default_rng(seed); wins=np.zeros(m,dtype=np.int64); pairs=np.zeros((m,m),dtype=np.int64); wide=pairs.copy()
 visual=n>=100000
 if visual:
  exact=np.zeros(m*m,dtype=np.int64); trio=np.zeros(m*m*m,dtype=np.int64); triple=trio.copy()
 repeated=n==500000 and not r.get('_raceflow_old')
 if repeated:
  groups=[]; previous=(wins.copy(),pairs.copy(),wide.copy())
 for i in range(0,n,20000):
  b=min(n-i,20000); v=-(flow_times_v1(scores,noise,styles,rng,b,r.get('distance',1400)) if r.get('_raceflow_old') else flow_times(scores,noise,styles,rng,b,r.get('distance',1400),profiles=[h.get('raceflow_profile',{}) for h in hs]))
  top=np.argsort(-v,axis=1)[:,:3]; wins+=np.bincount(top[:,0],minlength=m)
  if visual:
   exact+=np.bincount(top[:,0]*m+top[:,1],minlength=m*m)
   t=np.sort(top,axis=1); trio+=np.bincount((t[:,0]*m+t[:,1])*m+t[:,2],minlength=m*m*m)
   triple+=np.bincount((top[:,0]*m+top[:,1])*m+top[:,2],minlength=m*m*m)
  for a,c in [(0,1),(0,2),(1,2)]:
   x=np.minimum(top[:,a],top[:,c]); y=np.maximum(top[:,a],top[:,c]); z=np.bincount(x*m+y,minlength=m*m).reshape(m,m); wide+=z
   if c==1:pairs+=z
  if repeated and (i+b)%100000==0:
   totals=(wins.copy(),pairs.copy(),wide.copy())
   groups.append(tuple((x-y)/100000 for x,y in zip(totals,previous)))
   previous=totals
 def entries(mat): return [{'pair':f'{min(hs[i]["no"],hs[j]["no"])}-{max(hs[i]["no"],hs[j]["no"])}','p':int(mat[i,j])/n} for i in range(m) for j in range(i+1,m)]
 p=entries(pairs); q=entries(wide); wp={str(h['no']):int(wins[i])/n for i,h in enumerate(hs)}; peak=max(wp.values()); best=max(x['p'] for x in p); cov=r.get('coverage',0); stars=1+sum(best>=x for x in (.18,.30,.45,.60)); grade='B' if cov>=.8 else 'C' if cov>=.55 else 'D'
 out=dict(trials=n,seed=seed,win=wp,pair=p,wide=q,stars=stars,grade=grade,coverage=cov,scale=scale)
 if visual:
  def top_entries(mat,dim,ordered):
   rows=[]
   for idx in np.argsort(-mat)[:3]:
    if mat[idx]<=0:continue
    ids=np.unravel_index(int(idx),(m,)*dim)
    nums=[hs[j]['no'] for j in ids]
    if not ordered:nums.sort()
    rows.append({'pair':'-'.join(map(str,nums)),'p':int(mat[idx])/n})
   return rows
  out['visual_extra']={'exacta':top_entries(exact,2,True),'trio':top_entries(trio,3,False),'trifecta':top_entries(triple,3,True)}
 if repeated and len(groups)==5:
  data={'win':{},'pair':{},'wide':{}}
  for i,h in enumerate(hs):
   data['win'][str(h['no'])]=_repeat_grade([float(g[0][i]) for g in groups],cov)
  for kind,idx,rows in [('pair',1,p),('wide',2,q)]:
   keep={x['pair'] for x in sorted(rows,key=lambda x:-x['p'])[:3]}
   if kind=='wide':keep.update(x['pair'] for x in rows if x['p']>=.7)
   for i in range(m):
    for j in range(i+1,m):
     key=f"{min(hs[i]['no'],hs[j]['no'])}-{max(hs[i]['no'],hs[j]['no'])}"
     if key in keep:data[kind][key]=_repeat_grade([float(g[idx][i,j]) for g in groups],cov)
  out['repeat_stability']=data
 out['engine_version']='raceflow-v1' if r.get('_raceflow_old') else 'raceflow-v2' 
 return out
def payouts(raw):
 out={}
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  for name in z.namelist():
   if not name.lower().endswith('payback.csv'):continue
   b=z.read(name)
   try:s=b.decode('utf-8-sig')
   except UnicodeDecodeError:s=b.decode('cp932')
   for x in csv.DictReader(io.StringIO(s)):
    d=x['競走年月日']; k=f"{d[:4]}-{d[4:6]}-{d[6:]}|{x['競馬場']}|{int(x['レース番号'])}"; p={}
    def put(kind,nums,amount):
     if all(str(v).isdigit() and int(v)>0 for v in nums) and str(amount).isdigit() and int(amount)>0:p[kind+':'+ '-'.join(map(str,sorted(map(int,nums))))]=int(amount)
    put('win',[x.get('単勝組番')],x.get('単勝払戻金（円）'));put('pair',[x.get('馬複組番1'),x.get('馬複組番2')],x.get('馬複払戻金（円）'))
    for i in range(1,4):put('wide',[x.get(f'ワイド組番{i}馬番1'),x.get(f'ワイド組番{i}馬番2')],x.get(f'ワイド払戻金{i}（円）'))
    if 'win:'+str(x.get('単勝組番')) in p:out[k]=p
 return out

def process(races,current,history,now,raw,history_dir,state_path):
 enhance(races,current,history,now)
 from netkeiba_source import enrich
 enrich(races,now)
 from observations import merge
 merge(races,now)
 for r in races:
  r['coverage']=round(avg([sum(w for k,w in W.items() if val(h['ratings'].get(k)))/100 for h in r['horses']]),3)
  r['condition_coverage']=round(avg([sum(w for k,w in C.items() if val(h['condition'].get(k)))/100 for h in r['horses']]),3)
 path=Path(state_path); path.parent.mkdir(parents=True,exist_ok=True); state=json.loads(path.read_text()) if path.exists() else {'forecasts':{},'outcomes':{}}; ledger=state['forecasts']; outcomes=state['outcomes']; outcomes.update(payouts(raw))
 from update import key,rank,build
 # Preserve actual starter list across dates; omit incomplete or tied results from virtual returns.
 actual=defaultdict(list)
 for hh,rr in history:
  for h in hh:
   d,v,r=key(h); k=f'{d[:4]}-{d[4:6]}-{d[6:]}|{v}|{r}'
   if k in ledger: actual[k].append(h)
 for k,rows in actual.items():
  unique={int(h['馬番']):h for h in rows if rank(h)}; ranks=[rank(h) for h in unique.values()]
  if len(ranks)>=3 and {1,2,3}.issubset(ranks) and len(set(ranks))==len(ranks):ledger[k]['final_active']=list(unique)
  else:ledger[k].pop('final_active',None)
 # Reconcile earlier dates from cached official monthly files as well.
 for f in Path(history_dir).glob('*.zip'):
  try:outcomes.update({k:v for k,v in payouts(f.read_bytes()).items() if k in ledger})
  except (ValueError,zipfile.BadZipFile): print('Payout cache skipped',f.name,flush=True)
 for r in races:
  k=rid(r)
  if k in outcomes and k in ledger and k not in actual:ledger[k].pop('final_active',None)
 settled=[(k,v,outcomes[k]) for k,v in sorted(ledger.items()) if k in outcomes]; scales=[.8,1.,1.25]; loss={str(s):[] for s in scales}; stats={k:{'n':0,'hit':0,'stake':0,'return':0} for k in ['win','pair','wide']}; brier=[]
 for k,f,o in settled:
  # Only settled race with valid winning runner, no cancelled-ticket refund assumptions.
  winners=[x.split(':')[1] for x in o if x.startswith('win:')]; winner=winners[0] if len(winners)==1 else None
  if winner not in f['win']:continue
  brier.append(sum((p-(no==winner))**2 for no,p in f['win'].items()))
  if f.get('model_version') == '8.4':
   for s,p in (f.get('alternatives',{}) if f.get('engine_version')=='raceflow-v2' else {}).items():loss[s].append(-math.log(max(1e-9,p.get(winner,0))))
  for kind,choices in [('win',[max(f['win'],key=f['win'].get)]),('pair',[x['pair'] for x in f['pair'] if x['p']>=.5]),('wide',[x['pair'] for x in f['wide'] if x['p']>=.7])]:
   if not any(x.startswith(kind+':') for x in o):continue
   for choice in choices:
    # Skip tickets involving horses absent from final starter list, if known.
    active=f.get('final_active');
    if not active or any(int(x) not in active for x in choice.split('-')):continue
    ret=o.get(kind+':'+choice,0); z=stats[kind]; z['n']+=1;z['hit']+=bool(ret);z['stake']+=100;z['return']+=ret
 # Holdout last chronological 20%: switch only if both training and holdout improve.
 eligible=min(map(len,loss.values())); scale=1.; validation=None
 if eligible>=100:
  cut=int(eligible*.8); best=min(scales,key=lambda s:avg(loss[str(s)][:cut])); base=avg(loss['1.0'][cut:]); candidate=avg(loss[str(best)][cut:]); scale=best if candidate<base else 1.; validation={'train':cut,'test':eligible-cut,'baseline':base,'candidate':candidate}
 for r in races:
  k=rid(r); t=start(r,now); r['noise_scale']=scale
  if not r.get('completed') and t and t>now:
   seed=int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],'big'); f=simulate(r,scale,seed=seed)
   if f:
    if validation and validation['test']>=20 and validation['candidate']<validation['baseline'] and r['coverage']>=.9: f['grade']='S' if validation['test']>=100 and r['coverage']>=.97 else 'A'
    f['model_version']='8.4'; f['at']=now.isoformat(); f['start']=t.isoformat(); f['alternatives']={str(s):simulate(r,s,50000,seed)['win'] for s in scales}; ledger[k]=f; r['analysis']={x:f[x] for x in ('trials','stars','grade','pair','wide','win','coverage')}
  elif k in ledger:r['analysis']= {x:ledger[k][x] for x in ('trials','stars','grade','pair','wide','win','coverage')}
  if k in outcomes and k in ledger and k not in actual:ledger[k].pop('final_active',None)
 # Historical replay is separate from live ledger; use at most 12 recent completed races per run.
 replay=state.setdefault('replay-raceflow-v2',{}); byday=defaultdict(dict); mm=defaultdict(dict)
 for hh,rr in history:
  for h in hh:byday[h['競走年月日']][(key(h),h['馬番'])]=h
  for m in rr:mm[m['競走年月日']][key(m)]=m
 today=now.strftime('%Y%m%d'); days=sorted((d for d in byday if d<today),reverse=True)[:7]; budget=12
 for d in days:
  if budget<=0:break
  day=([h for h in byday[d].values()],[m for m in mm[d].values()]); prior=[([h for h in hh if h['競走年月日']<d],[m for m in rr if m['競走年月日']<d]) for hh,rr in history]
  replay_now=datetime.strptime(d,'%Y%m%d').replace(tzinfo=now.tzinfo)+timedelta(days=1)
  pending=[m for m in day[1] if f'{d[:4]}-{d[4:6]}-{d[6:]}|{m["競馬場"]}|{int(m["レース番号"])}' not in replay]
  if not pending:continue
  chosen={key(m) for m in pending[:budget]}; subset=([h for h in day[0] if key(h) in chosen],[m for m in day[1] if key(m) in chosen]); rr=build(subset,prior,replay_now); enhance(rr,subset,prior,replay_now)
  for r in rr:
   k=rid(r); rows=[h for h in subset[0] if key(h)==(d,r['venue'],r['race'])]; winners=[str(h['馬番']) for h in rows if rank(h)==1]; r['horses']=[h for h in r['horses'] if any(int(x['馬番'])==h['no'] and rank(x) for x in rows)];
   for h in r['horses']:h['ratings'].pop('bias',None)
   if len(winners)!=1 or len(r['horses'])<3 or not {1,2,3}.issubset({rank(h) for h in rows}):continue
   f=simulate(r,1.,50000,42)
   if not f or winners[0] not in f['win']:continue
   p=f['win']; winner=winners[0]; replay[k]={'brier':sum((v-(no==winner))**2 for no,v in p.items()),'uniform_brier':1-1/len(p),'logloss':-math.log(max(1e-9,p[winner])),'hit':max(p,key=p.get)==winner}; budget-=1
   if budget<=0:break
 replay_stats={'n':len(replay),'brier':avg([x['brier'] for x in replay.values()]),'uniform_brier':avg([x['uniform_brier'] for x in replay.values()]),'top1':avg([int(x['hit']) for x in replay.values()]),'trials':50000,'note':'過去日付のみの再構成。確定出走馬・当日馬場と馬体重を使用、発走前保存ではない。'}
 summary={'updated_at':now.isoformat(),'settled':len(settled),'brier':avg(brier),'stats':stats,'scale':scale,'validation':validation,'forecast_count':len(ledger),'replay':replay_stats,'note':'発走前に保存した予測のみ。仮想各100円、取消・同着等は完全対応未検証。S/Aは検証条件を満たした場合のみ。信頼度は的中保証ではない。'}
 state['outcomes']={k:v for k,v in outcomes.items() if k in ledger}; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False));tmp.replace(path); return summary

# KeibaAI adaptive learning integration v1
from adaptive_learning import wrap_process as _wrap_adaptive_process
process = _wrap_adaptive_process(process, simulate)

# KeibaAI auto preview integration v1
from auto_preview import wrap_process as _wrap_auto_preview
process = _wrap_auto_preview(process)

# KeibaAI balanced raceflow-v2
from raceflow import wrap_review as _wrap_raceflow_review
process = _wrap_raceflow_review(process, simulate)

# KeibaAI verified-grade-v1 integration
from reliability import wrap as _wrap_reliability
process = _wrap_reliability(process)


# KeibaAI repeat simulation grades v1
def _repeat_grade(values,cov):
 lo,hi=min(values),max(values)
 spread=hi-lo
 if lo>=.80 and cov>=.90 and spread<=.02: g='S'
 elif lo>=.70 and cov>=.80 and spread<=.02: g='A'
 elif lo>=.55 and cov>=.65 and spread<=.03: g='B'
 elif lo>=.35 and cov>=.50 and spread<=.05: g='C'
 else: g='D'
 return {'grade':g,'p':float(sum(values)/len(values)), 'min':float(lo),'max':float(hi),'batches':len(values),'n_each':100000}

def _repeat_publish(original):
 def process(races,current,history,now,raw,history_dir,state_path):
  summary=original(races,current,history,now,raw,history_dir,state_path)
  try:
   ledger=json.loads(Path(state_path).read_text(encoding='utf-8')).get('forecasts',{})
   count=0
   for r in races:
    f=ledger.get(rid(r),{}); p=r.get('auto_preview')
    if r.get('completed') or f.get('at')!=now.isoformat() or f.get('engine_version')!='raceflow-v2':continue
    if datetime.fromisoformat(f['start'])<=datetime.now(now.tzinfo):continue
    data=f.get('repeat_stability')
    if not isinstance(data,dict):continue
    if not r.get('analysis') or set(f.get('win',{}))!={str(h['no']) for h in r['horses'] if not h.get('cancelled')}:continue
    r['repeat_stability']=data
    count+=1
    if not isinstance(p,dict) or p.get('at')!=f['at']:continue
    for category in ('horses','bets','outsiders'):
     for x in p.get(category,[]):
      z=data.get(x.get('kind'),{}).get(x.get('key'))
      if z and abs(z['p']-x['p'])<1e-9:x['repeat_grade']=z
   summary['repeat_simulation']={'races':count,'batches':5,'n_each':100000,'note':'暫定評価。モデル内の標本安定性のみ。実測検証A/Sとは別。'}
   print('REPEAT SIMULATION:',count,'races',flush=True)
  except Exception as e:
   print('REPEAT SIMULATION unavailable:',type(e).__name__,flush=True)
  return summary
 return process
process=_repeat_publish(process)

# KeibaAI class-group integration v1
from class_groups import safe_apply as _class_group_apply
_class_group_original_enhance = enhance
def enhance(races,current,history,now):
    result = _class_group_original_enhance(races,current,history,now)
    _class_group_apply(races,current,history,now)
    return result

# KeibaAI performance evidence v1
from performance_upgrade import wrap as _wrap_performance_upgrade
process = _wrap_performance_upgrade(process)

# KeibaAI V3 prospective integration v1
from keiba_v3 import wrap as _keiba_v3_wrap
process = _keiba_v3_wrap(process)

# KeibaAI prospective model comparison v1
from keiba_model_compare import wrap as _wrap_model_compare
process = _wrap_model_compare(process)

# KeibaAI accuracy first v1
from keiba_accuracy_first import wrap as _wrap_accuracy_first
process = _wrap_accuracy_first(process)

# KeibaAI favorite audit v2
from keiba_market_audit_v2 import wrap as _wrap_market_audit_v2
process = _wrap_market_audit_v2(process)
