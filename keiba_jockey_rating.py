"""Pre-day rider evidence, opponent-adjusted ranking residual, not causal attribution."""
from collections import defaultdict
from datetime import date,datetime
import math
import numpy as np
import keiba_elite_ultra as u

CANDIDATES={'jockey_balanced_v1':0.85,'jockey_priority_v1':1.70}
BASE='jockey_ablation_base_v1'
# All rates are weighted towards recent observations. No current-race popularity, odds or results.
def rider(h):
    n=u.norm(h.get('騎手名'));a=u.norm(h.get('騎手所属'))
    return (n,a) if n and n not in ('不明','未定','－','-') else None
def dateval(d):return datetime.strptime(d,'%Y%m%d').date().toordinal()
def sty(book,h):
    past=list(book.hist.get(u.horseid(h),[]))[:5];a=[x['early'] for x in past if x.get('early') is not None]
    if not a:return None
    z=sum(a)/len(a);return 'front' if z>.30 else 'back' if z<-.30 else 'mid'
def conditions(h,m,book):
    v=u.norm(m.get('競馬場'));g=u.norm(m.get('馬場'));d=u.nval(m.get('距離'));s=sty(book,h)
    surf=u.norm(m.get('芝ダート区分'));dist=(int(d)//200)*200 if d and d>0 else None
    return (v,(v,surf,dist) if v and surf and dist else None,(v,g) if v and g else None,s)
class Decay:
    """Mass, residual sum, win/place counts; fixed 30/180d half-life, with raw n."""
    def __init__(self):
        self.stats=np.zeros((2,4));self.last=None;self.n=0
    def values(self,t):
        if self.last is None:return self.stats.copy()
        if t<self.last:raise ValueError('nonchronological rider history')
        return self.stats*np.exp2(-(t-self.last)/np.array([30.,180.]))[:,None]
    def add(self,t,res,win,place):
        self.stats=self.values(t)+np.array([1.,res,win,place]);self.last=t;self.n+=1
    def get(self,t,prior=0.,mass=20.,fast=False):
        a=self.values(t)[0 if fast else 1];n=float(a[0])
        return dict(value=float((a[1]+prior*mass)/(n+mass)),mass=n,n=self.n,
            win=float(a[2]/n) if n>1e-8 else None,place=float(a[3]/n) if n>1e-8 else None)
class JockeyBook:
    def __init__(self):
        self.data=defaultdict(Decay);self.last={}
    def observations(self,book,rows,m,d):
        # Compare realized rank with a horse-only, pre-day opponent-strength expectation.
        # The rating is an association/residual, not a causal estimate of the jockey.
        t=dateval(d);ids=[u.horseid(h) for h in rows];scores=[];known=[]
        for i in ids:
            p=list(book.hist.get(i,[]))[:5] if i else []
            known.append(bool(p));recent=sum(x['y'] for x in p)/(len(p)+3) if p else 0.
            scores.append(.75*book.elo.get(i,0.)+.5*recent if i else 0.)
        if sum(known)<len(rows)*.6:return []
        z=np.asarray(scores,float);expected=np.tanh((z[:,None]-z[None,:])*.5).sum(axis=1)/(len(z)-1)
        out=[];n=len(rows)
        for i,h in enumerate(rows):
            j=rider(h);rank=u.rank(h);hid=ids[i]
            if j is None or not known[i] or rank is None:continue
            v,c,g,s=conditions(h,m,book);keys=[('all',j)]
            if v:keys.append(('venue',j,v))
            if c:keys.append(('course',j,c))
            if g:keys.append(('going',j,g))
            if s:keys.append(('style',j,s))
            if hid:keys.append(('horse',j,hid))
            actual=1-2*(rank-1)/(n-1);res=float(np.clip(actual-expected[i],-1.,1.))
            out.append((t,keys,res,float(rank==1),float(rank<=(2 if n<=7 else 3)),hid,j))
        return out
    def apply(self,obs):
        for t,keys,res,w,p,hid,j in obs:
            for k in keys:self.data[k].add(t,res,w,p)
            if hid:self.last[hid]=j
    def lookup(self,k,t,prior=0.,mass=20.,fast=False):
        a=self.data.get(k);return a.get(t,prior,mass,fast) if a else dict(value=prior,mass=0.,n=0,win=None,place=None)
    def assess(self,book,h,m,d):
        j=rider(h);t=dateval(d);v,c,g,s=conditions(h,m,book);hid=u.horseid(h)
        a=self.lookup(('all',j),t);b=self.lookup(('all',j),t,a['value'],20.,True)
        local=self.lookup(('venue',j,v),t,a['value'],25.);course=self.lookup(('course',j,c),t,local['value'],25.)
        going=self.lookup(('going',j,g),t,local['value'],30.);style=self.lookup(('style',j,s),t,a['value'],25.)
        pair=self.lookup(('horse',j,hid),t,a['value'],10.) if hid else self.lookup(None,t,a['value'],10.)
        old=self.last.get(hid);change=None
        if old and old!=j and j and a['mass']>=10:
            o=self.lookup(('all',old),t)
            if o['mass']>=10:change=float(a['value']-o['value'])
        # Shrink contextual ratings towards common rider strength and average them, not sum repeated wins.
        score=.34*a['value']+.16*b['value']+.17*local['value']+.10*course['value']+.08*going['value']+.08*style['value']+.07*pair['value']
        if not j or a['mass']<5:score=0.
        return {'rider':j[0] if j else None,'affiliation':j[1] if j else None,'n':a['n'],'effective_n':a['mass'],
                'win_rate':a['win'],'place_rate':a['place'],'adjustment':float(np.clip(score,-.5,.5)),
                'overall':a['value'],'recent':b['value'],'venue':local['value'],'course':course['value'],'going':going['value'],
                'style':style['value'],'pair':pair['value'],'pair_n':pair['n'],'venue_n':local['n'],'course_n':course['n'],
                'going_n':going['n'],'style_n':style['n'],'change':change,'status':'OK' if j and a['mass']>=5 else '不足'}
def build(history,day):
    # One shared chronological traversal produces the same base Book plus independent rider evidence.
    byday=u.group_source(history,day);book=u.Book();jbook=JockeyBook()
    for d in sorted(byday):
        pending=[];riders=[]
        for k,m,rows in sorted(byday[d],key=lambda x:x[0]):
            riders.extend(jbook.observations(book,rows,m,d));pending.extend(book.observe(rows,m,d))
            # Keep previous rider even for races with insufficient residual evidence.
        book.apply(pending);jbook.apply(riders)
        for _,_,rows in byday[d]:
            for h in rows:
                i=u.horseid(h);j=rider(h)
                if i and j:jbook.last[i]=j
    return book,jbook
def scores(p,details):
    if not details or sum(a['status']=='OK' for a in details)<max(3,math.ceil(len(details)*.75)):return {}
    v=np.asarray([a['adjustment'] for a in details],float);p=np.asarray(p,float)
    if len(p)!=len(v) or not np.isfinite(p).all() or (p<=0).any() or not np.isfinite(v).all():return {}
    out={}
    for name,mult in CANDIDATES.items():
        z=np.log(p)+mult*v;z=np.exp(z-z.max());out[name]=z/z.sum()
    return out
