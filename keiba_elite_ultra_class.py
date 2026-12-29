"""NAR class/field evidence, using supplied race/horse CSV and prior dates only."""
import math,re,unicodedata
from collections import defaultdict,Counter
from statistics import mean
from datetime import datetime
from bisect import bisect_left
def norm(s):return unicodedata.normalize('NFKC',str(s or '')).strip()
def num(s):
    try:
        x=float(norm(s).replace(',',''));return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None
def clamp(x,b):return max(-b,min(b,x))
def key(h):
    return (norm(h.get('競走年月日')).replace('-',''),norm(h.get('競馬場')),int(h.get('レース番号')))
def rid(k):return f'{k[0][:4]}-{k[0][4:6]}-{k[0][6:]}|{k[1]}|{k[2]}'
def ident(h):
    # No name-only joins. Pedigree plus date of birth avoids merging namesakes.
    a=tuple(norm(h.get(k)) for k in ('馬名','生年月日','父馬名','母馬名'))
    return a if a[0] and re.fullmatch(r'\d{8}',a[1]) else None
def get(h,*keys):
    d={norm(k):v for k,v in h.items()}
    return next((d[k] for k in keys if k in d and norm(d[k])),None)
def jpnum(s):
    if s.isdigit():return int(s)
    ns=dict(zip('一二三四五六七八九',range(1,10)))
    if '十' in s:
        a,b=s.split('十',1);return ns.get(a,1)*10+ns.get(b,0)
    return ns.get(s)
GROUP=r'[一二三四五六七八九十]+'
FLAT={'笠松','名古屋'}
def classify(m):
    title=norm(get(m,'レース名','競走名'));cond=norm(get(m,'条件','競走条件'));kind=norm(get(m,'競走種類名称','競走種類'));venue=norm(m.get('競馬場'))
    field=norm(get(m,'クラス','格付','競走クラス')); src=field+' '+title if field else title
    age='2歳' if re.search(r'2\s*歳(?!以上)',cond) else '3歳' if re.search(r'3\s*歳(?!以上)',cond) else '3歳以上' if '3歳以上' in cond else '4歳以上' if '4歳以上' in cond else '一般' if '一般' in cond else None
    if not age:
        ma=re.search(r'([234])\s*歳(以上)?',title);age=ma.group(1)+'歳'+(ma.group(2) or '') if ma else None
    grade=re.search(r'(?i)(Jpn|G)[\s・-]*(III|II|I|[123])(?![A-Za-z0-9])',src)
    div=[];groups=[]
    # Match repeated tokens such as B1B2 and C2C3. Flat local notation C18 is C18, not C1 group 8.
    ms=list(re.finditer(r'(?<![A-Za-z])([ABC])\s*(\d{1,2})(?!\d)',src,re.I))
    for i,ma in enumerate(ms):
        letter=ma.group(1).upper();n=int(ma.group(2)); tail=src[ma.end():ms[i+1].start() if i+1<len(ms) else len(src)]
        if venue not in FLAT and n>=10 and letter=='C' and not re.match(r'^組',tail):
            # Ambiguous compact token outside observed flat venues: retain literal, no split guess.
            pass
        if (letter,n) not in div:div.append((letter,n))
        if i==len(ms)-1 and venue not in FLAT:
            gm=re.match(r'^\s*[-－・/]?\s*('+GROUP+r'|\d{1,2}(?!\d|歳))',tail)
            if gm:
                g=jpnum(gm.group(1))
                if g and 1<=g<=99:
                    groups.append(g)
                    rem=tail[gm.end():]
                    while (gg:=re.match(r'^\s*組?\s*[-・/、 ]+\s*('+GROUP+r'|\d{1,2}(?!\d|歳))',rem)):
                        val=jpnum(gg.group(1))
                        if val and val not in groups:groups.append(val)
                        rem=rem[gg.end():]
    tags=[x for x in ('未勝利','新馬','未出走','未格付','選定馬','選抜','混合','オープン','特別','重賞') if x in title or x in kind]
    if grade:
        g=grade.group(2).upper();g={'1':'I','2':'II','3':'III'}.get(g,g);label=grade.group(1).upper().replace('JPN','Jpn')+g;category='重賞'
    elif div:
        label='/'.join(c+str(n) for c,n in div)
        if groups:label+=' '+ '/'.join(map(str,groups))+'組'
        category='格付'
    elif '未格付' in tags:label=(age or '')+'未格付';category='未格付'
    elif '未勝利' in tags or '新馬' in tags or '未出走' in tags:
        tag=next(x for x in ('未勝利','新馬','未出走') if x in tags);label=(age or '')+tag;category='年齢・条件'
        matches=list(re.finditer(r'(?:'+tag+r'|[234]歳)\s*('+GROUP+r'|\d{1,2}(?!\d|歳))',title))
        if matches:
            g=jpnum(matches[-1].group(1))
            if g:groups=[g];label+=' '+str(g)+'組'

    elif '重賞' in tags or 'オープン' in tags:label=(age or '')+('重賞' if '重賞' in tags else 'オープン');category='重賞・オープン'
    elif age in ('2歳','3歳'):
        ma=re.search(r'(?<!\d)'+age+r'\s*('+GROUP+r'|\d{1,2}(?!\d|歳))',title)
        groups=[jpnum(ma.group(1))] if ma and jpnum(ma.group(1)) else []
        label=age+(' '+str(groups[0])+'組' if groups else '');category='年齢・条件'
    else:label=kind or '条件表記なし';category='条件のみ' if kind or cond else '原資料欠損'
    if '選定馬' in tags and '選定馬' not in label:label+=' 選定馬'
    if '混合' in tags and len(div)>1:label+=' 混合'
    if '特別' in tags and category=='格付':label+=' 特別'
    prize=num(get(m,'1着賞金(円)','1着賞金'))
    return dict(label=label,category=category,divisions=[list(x) for x in div],groups=groups,age=age,tags=tags,venue=venue,title=title,condition=cond,race_kind=kind,prize=prize if prize and prize>0 else None,surface=norm(m.get('芝ダート区分')),source='NAR racelist.csv')
def ageband(c):return c['age'] if c['age'] in ('2歳','3歳') else '古馬混合'
def basekey(c):return (c['venue'],ageband(c),c['surface'])
def divkey(c):return tuple(tuple(x) for x in c['divisions'])
def classkeys(c):
    b=basekey(c);d=divkey(c)
    return [b+('label',c['category'],d,tuple(c['groups']),tuple(t for t in c['tags'] if t in ('未勝利','未格付','選定馬','選抜','新馬','オープン','重賞'))),b+('division',d)] if d else [b+('condition',c['label'])]
def nominal(old,new):
    if basekey(old)!=basekey(new):return None,'異なる競馬場・年齢区分・走路'
    a,b=divkey(old),divkey(new)
    if a==b and a:
        if old['groups']==new['groups']:return 0,'同格・同組'
        if old['groups'] and new['groups']:return None,'同格・組変更（組の数値は場別実績で評価）'
        return None,'同格・組指定差'
    if a and b:
        # Compare only disjoint nominal divisions within the same venue. Mixed overlapping is not automatically a class change.
        v=lambda q:(ord(q[0])-ord('A'),q[1])
        aa,bb=sorted(map(v,a)),sorted(map(v,b))
        if aa[-1]<bb[0]:
            return 1,'前走の格付が上（降級相当）'
        if bb[-1]<aa[0]:
            return -1,'前走の格付が下（昇級相当）'
        return None,'混合・格付範囲が重複'
    if old['label']==new['label']:return 0,'同条件'
    return None,'格付外条件の変更'
def time_sec(s):
    s=norm(s)
    if re.fullmatch(r'\d+:\d{1,2}(?:\.\d+)?',s):
        a,b=s.split(':');v=60*int(a)+float(b)
    elif re.fullmatch(r'\d{3,5}',s):
        # NAR 2043 = 2:04.3; 550 = 0:55.0; seconds field is base 60.
        x=int(s);minute=x//1000;sec=(x%1000)/10
        if sec>=60:return None
        v=60*minute+sec
    elif re.fullmatch(r'\d{2,3}\.\d+',s):v=float(s)
    else:return None
    return v if 25<=v<=400 else None
def counts(s):
    a=re.fullmatch(r'(\d+)[-−](\d+)[-−](\d+)[-−](\d+)',norm(s))
    if not a:return None
    v=list(map(int,a.groups()));n=sum(v)
    return {'starts':n,'wins':v[0],'seconds':v[1],'thirds':v[2],'other':v[3]} if n else None
class History:
    def __init__(self,history,day):
        self.hist=defaultdict(list);self.rating={};self.pools=defaultdict(list);self.venues=defaultdict(set);self.transitions=defaultdict(list);self.day=day
        groups=defaultdict(dict);meta={}
        for hs,rs in history:
            for m in rs:
                try:
                    k=key(m)
                    if k[0]<day:meta[k]=m
                except (ValueError,TypeError):continue
            for h in hs:
                try:
                    k=key(h);p=int(norm(h.get('着順')));no=str(int(h['馬番']));i=ident(h)
                    if k[0]>=day or p<1:continue
                except (ValueError,KeyError,TypeError):continue
                old=groups[k].get(no)
                if old is None or sum(bool(v) for v in h.values())>sum(bool(v) for v in old[0].values()):groups[k][no]=(h,p,i)
        self.clock=defaultdict(list);best_pool=defaultdict(dict);self.race_count=0
        byday=defaultdict(list)
        for k in groups:
            if k in meta:byday[k[0]].append(k)
        for d,ks in sorted(byday.items()):
            changes=defaultdict(list);pending=[]
            for k in sorted(ks):
                m=meta[k];c=classify(m);rows=groups[k];n=len(rows)
                declared=num(m.get('頭数'))
                if n<2 or not any(p==1 for h,p,i in rows.values()) or max(p for h,p,i in rows.values())>n or (declared and n>declared):continue
                self.race_count+=1
                entrants=[(no,h,p,i) for no,(h,p,i) in rows.items()]
                known={i:self.rating[i] for _,h,p,i in entrants if i and i in self.rating}
                # All race outcomes used to update rating AFTER its day, never its own field strength.
                priors={i:(r,nr) for i,(r,nr) in known.items() if nr>=1}
                strength=mean([v[0] for v in priors.values()]) if priors else None
                if strength is not None and len(priors)>=max(2,math.ceil(n*.4)):
                    for ck in classkeys(c):self.pools[ck].append((strength,len(priors),n))
                times={no:time_sec(h.get('タイム')) for no,h,p,i in entrants};wins=[times[no] for no,h,p,i in entrants if p==1 and times[no]]
                second=[times[no] for no,h,p,i in entrants if p==2 and times[no]]
                for no,h,p,i in entrants:
                    if not i:continue
                    if sum(z==i for _,_,_,z in entrants)>1:continue
                    rating,seen=self.rating.get(i,(1500.,0));other=[(j,q,self.rating.get(j,(1500.,0))[0]) for _,_,q,j in entrants if j and j!=i]
                    if other:
                        delta=mean([(1 if p<q else .5 if p==q else 0)-1/(1+10**((v-rating)/400)) for j,q,v in other])
                        changes[i].append((32 if seen<5 else 24)*delta)
                    other_known=[priors[j][0] for j,q,v in other if j in priors]
                    t=times[no];dist=num(m.get('距離'));gap=None
                    if t and wins:
                        if p==1 and second:gap=max(0,min(second)-t)
                        elif p!=1:gap=-max(0,t-min(wins))
                    ckey=(c['venue'],dist,c['surface'],norm(m.get('馬場')))
                    if t and dist:
                        v=dist/t;self.clock[ckey].append(v)
                        b=best_pool[ckey[:3]]
                        b[i]=max(v,b.get(i,0))
                    rec=dict(k=k,cls=c,day=d,rank=p,n=n,percent=100*(n-p)/(n-1),opponent=mean(other_known) if other_known else None,opponent_n=len(other_known),opponent_total=n-1,opponents={j:q for j,q,v in other},time=t,margin=gap,margin_raw=norm(h.get('着差')),speed=dist/t if t and dist else None,clock_key=ckey)
                    pending.append((i,rec))
                    last=self.hist[i][-1] if self.hist[i] else None
                    if last and last['cls']['venue']!=c['venue'] and last['cls']['surface']==c['surface']:
                        self.transitions[(last['cls']['venue'],c['venue'],ageband(c),c['surface'])].append(rec['percent']-last['percent'])
            for i,ds in changes.items():
                r,n=self.rating.get(i,(1500.,0));self.rating[i]=(r+sum(ds),n+len(ds))
            for i,r in pending:
                self.hist[i].append(r);self.hist[i]=self.hist[i][-5:];self.venues[i].add(r['cls']['venue'])
        # All reference rows are strictly before target day.
        self.clock={k:(a,max(.15,math.sqrt(mean([(x-a)**2 for x in v]))),len(v)) for k,v in self.clock.items() if len(v)>=10 for a in [mean(v)]}
        self.best_pool={k:(a,max(.15,math.sqrt(mean([(x-a)**2 for x in v.values()]))),len(v)) for k,v in best_pool.items() if len(v)>=10 for a in [mean(v.values())]}
    def ref(self,c):
        for idx,k in enumerate(classkeys(c)):
            v=self.pools.get(k,[])
            if len(v)>=3:return mean([x[0] for x in v]),len(v),'同場同区分・'+('同格同組' if idx==0 else '同格組混合')
        return None
    def features(self,h,m,rivals=None,prestart=False):
        i=ident(h);c=classify(m);p=list(reversed(self.hist.get(i,[])))[:5];rivals=rivals or {};effects={};nobs={};notes=[];rows=[];target=self.ref(c)
        strengths=[];class_scores=[];opp=[];margins=[];speeds=[];same_speeds=[];transfer=[];direct=[]
        for x in p:
            old=x['cls'];direction,reason=nominal(old,c);ref=self.ref(old);adjust=None;method=None
            if old['venue']==c['venue'] and ageband(old)==ageband(c) and old['surface']==c['surface']:
                if ref and target:adjust=clamp((ref[0]-target[0])/20,5);method=f'同場実績基準 {ref[1]}対{target[1]}R'
                elif direction is not None:adjust=2.5*direction;method='同場格付の明示比較'
                elif old['prize'] and c['prize']:adjust=clamp(1.5*math.log(old['prize']/c['prize']),2);method='同場賞金の参考指標'
            elif old['venue']!=c['venue']:
                a=self.transitions.get((old['venue'],c['venue'],ageband(c),c['surface']),[])
                if len(a)>=10 and old['surface']==c['surface']:transfer.append(clamp(mean(a)*len(a)/(len(a)+25)*.1,3))
            if adjust is not None:
                strengths.append(adjust);class_scores.append(max(0,min(100,x['percent']+4*adjust)))
            if x['opponent'] is not None:opp.append(clamp((x['opponent']-1500)/18,4)*x['opponent_n']/max(1,x['opponent_total']))
            if x['margin'] is not None:margins.append(2.5*math.tanh(x['margin']/1.5))
            refclock=self.clock.get(x['clock_key'])
            if refclock and x['speed'] and old['surface']==c['surface']:
                z=max(0,min(100,50+15*(x['speed']-refclock[0])/refclock[1]));speeds.append(z)
                if old['venue']==c['venue'] and x['clock_key'][1]==num(m.get('距離')):same_speeds.append(z)
            vs=[]
            for j,q in x['opponents'].items():
                if j in rivals and j!=i:
                    z=1 if x['rank']<q else -1 if x['rank']>q else 0
                    direct.append(z);vs.append({'no':rivals[j], 'rank':q,'result':'先着' if z>0 else '後着' if z<0 else '同着'})
            rows.append(dict(date=x['day'],venue=old['venue'],race=x['k'][2],class_label=old['label'],rank=x['rank'],starters=x['n'],time_sec=round(x['time'],2) if x['time'] is not None else None,margin_sec=round(x['margin'],2) if x['margin'] is not None else None,margin_raw=x['margin_raw'],relation=reason,class_method=method,class_adjust=round(adjust,2) if adjust is not None else None,opponent_n=x['opponent_n'],opponent_total=x['opponent_total'],opponent_strength=round(x['opponent'],1) if x['opponent'] is not None else None,head_to_head=vs))
        for k,a in [('class',strengths),('opponent',opp),('margin',margins),('transfer',transfer),('direct',direct)]:
            if a:
                nobs[k]=len(a)
                if k!='class':effects[k]=round((mean(a)*len(a)/(len(a)+2))*(2 if k=='direct' else 1),3)
        # Current entry aggregate only if genuinely pre-start; no aggregates from completed data.
        aggregate=counts(h.get('全成績')) if prestart else None
        if speeds:nobs['speed']=len(speeds)
        class_rating=round((sum(class_scores)+50*2)/(len(class_scores)+2),2) if class_scores else None
        speed_rating=round((sum(speeds)+50*2)/(len(speeds)+2),2) if speeds else None
        time_rating=round((sum(same_speeds)+50*2)/(len(same_speeds)+2),2) if same_speeds else speed_rating
        time_method='同場同距離の過去走時計' if same_speeds else '他条件の標準化時計' if speed_rating is not None else None
        if not same_speeds and prestart:
            d=num(m.get('距離'));best=time_sec(h.get('最高タイム'));bp=self.best_pool.get((c['venue'],d,c['surface']))
            if best and d and bp:
                z=max(0,min(100,50+15*(d/best-bp[0])/bp[1]))
                time_rating=round(50+(z-50)*.5,2);time_method=f'公式出馬表の最高タイム（同場同距離・{bp[2]}頭の過去ベスト時計基準／馬場混合）'
                nobs['best_time']=1
        if not p and aggregate:
            n=aggregate['starts'];quality=(aggregate['wins']+.6*aggregate['seconds']+.3*aggregate['thirds'])/n
            effects['career']=round(clamp((quality-.30)*5*n/(n+5),2),3);nobs['career']=n
        rating=self.rating.get(i)
        # A current field comparison requires overlap with the destination and enough measured opponents.
        field=[self.rating[j][0] for j in rivals if j!=i and j in self.rating and c['venue'] in self.venues[j]]
        if rating and c['venue'] in self.venues[i] and len(field)>=max(2,math.ceil((len(rivals)-1)*.4)):
            effects['field']=round(clamp((rating[0]-mean(field))/20,4)*rating[1]/(rating[1]+4),3);nobs['field']=len(field)

        status='過去走照合済み' if p else '出馬表通算成績のみ' if aggregate else '過去走が取得範囲外'
        if not i:status='馬名・生年月日の照合キー不足'
        return dict(adjust=round(clamp(sum(effects.values()),8),3),effects=effects,runs=len(p),evidence=nobs,jra_history=any(x['cls']['venue'] in {'東京','中山','京都','阪神','中京','新潟','福島','小倉','札幌','函館'} for x in p),class_now=c,prior=rows,class_rating=class_rating,speed_rating=speed_rating,time_rating=time_rating,time_method=time_method,history_status=status,career=aggregate,horse_rating=round(rating[0],1) if rating else None,horse_rating_runs=rating[1] if rating else 0,current_opponents_known=len(field),current_opponents_total=max(0,len(rivals)-int(i in rivals)),current_opponents_rating=round(mean(field),1) if field else None,source='公式ZIP・過去日付の確定成績')
