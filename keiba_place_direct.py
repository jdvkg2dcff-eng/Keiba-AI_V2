"""Independent top-k model. Historical screening is not prospective validation.
Only use race-relative pre-day features provided by ULTRA's Book.
"""
import math
import numpy as np
VERSION='place-direct-v1'
NAME='research_place_direct_v1'
def topk(n):return 2 if n<=7 else 3
def design(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=31 or not np.all(np.isfinite(x)):raise ValueError('unexpected feature schema')
    # ULTRA's history-derived class, direct competition, local/distance/going, pace and availability.
    idx=[0,2,3,4,5,6,7,9,12,13,17,22,23,24,25,26,29]
    rel=x[:,idx]-x[:,idx].mean(axis=0)
    interactions=np.column_stack([x[:,a]*x[:,b] for a,b in ((4,13),(0,29),(5,6),(12,24),(22,23),(0,19),(3,25),(0,20))])
    return np.clip(np.column_stack([x,rel,interactions]),-4,4)
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))
def normalize(logits,mask,k):
    # Each field has exactly k expected placings. Separate from win/pair probabilities.
    u=np.where(mask,np.clip(logits,-20,20),0.)
    lo=np.full((len(u),1),-60.);hi=-lo
    for _ in range(26):
        mid=(lo+hi)*.5
        s=(sigmoid(u+mid)*mask).sum(axis=1,keepdims=True)
        lo=np.where(s<k[:,None],mid,lo);hi=np.where(s<k[:,None],hi,mid)
    return sigmoid(u+(lo+hi)*.5)*mask
def pack(rows):
    n=max(len(r[2]) for r in rows);dim=design(rows[0][2]).shape[1]
    x=np.zeros((len(rows),n,dim));m=np.zeros((len(rows),n),bool);y=np.zeros((len(rows),n));k=[]
    for i,(d,v,a,order) in enumerate(rows):
        z=design(a);size=len(z);j=topk(size)
        x[i,:size]=z;m[i,:size]=True;y[i,list(order[:j])]=1;k.append(j)
    return x,m,y,np.array(k)
def fit(rows):
    x,m,y,k=pack(rows);dim=x.shape[2];w=np.zeros(dim);a=np.zeros(dim);b=np.zeros(dim);flat=x.reshape(-1,dim)
    # Race-weighted log loss, fixed L2 shrinkage; no search over many hyperparameters.
    scale=1/m.sum(axis=1,keepdims=True)
    for t in range(1,41):
        p=normalize(np.einsum('ijd,d->ij',x,w),m,k)
        g=np.einsum('ij,i->j',flat,((p-y)*scale).ravel())/len(rows)+.035*w
        a=.9*a+.1*g;b=.999*b+.001*g*g
        w-=.035*a/(1-.9**t)/(np.sqrt(b/(1-.999**t))+1e-8)
    if not np.all(np.isfinite(w)):raise ValueError('nonfinite weights')
    return w.tolist()
def predict(x,coef):
    z=design(x);w=np.asarray(coef,float)
    if w.shape!=(z.shape[1],) or not np.all(np.isfinite(w)):raise ValueError('weights schema')
    return normalize((z@w)[None,:],np.ones((1,len(z)),bool),np.array([topk(len(z))]))[0]
def score(ps,order):
    n=len(ps);y=np.zeros(n);y[list(order[:topk(n)])]=1
    p=np.clip(np.asarray(ps),1e-8,1-1e-8)
    return int(y[int(np.argmax(p))]),float(np.mean((p-y)**2)),float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
def prepare(rows,day,prior_func):
    # All input days must precede target day. Last 25% of days is untouched holdout.
    r=[r for r in rows if r[0]<day and len(r[2])>=5 and len(r[2])<=24]
    ds=sorted({r[0] for r in r});info={'status':'WAIT','n':len(r),'days':len(ds),'version':VERSION}
    if len(r)<450 or len(ds)<20:return None,info
    cut=ds[int(len(ds)*.75)];tr=[a for a in r if a[0]<cut];te=[a for a in r if a[0]>=cut]
    info.update(train_n=len(tr),test_n=len(te),test_from=cut)
    if len(tr)<300 or len(te)<100 or len({r[0] for r in te})<5:return None,info
    # Bound computational cost by using most recent 4000 training races.
    tr=sorted(tr,key=lambda a:a[0])[-4000:];info['train_n']=len(tr)
    w=fit(tr);a=[];b=[]
    for d,v,x,order in te:
        a.append(score(predict(x,w),order));b.append(score(prior_func(x),order))
    aa=np.mean(a,axis=0);bb=np.mean(b,axis=0)
    # Historical screen only against fixed prior. Actual switch requires separate prospective gate.
    info.update(candidate=dict(zip(('hit','brier','logloss'),map(float,aa))),prior=dict(zip(('hit','brier','logloss'),map(float,bb))))
    ok=aa[0]>=bb[0] and aa[1]<bb[1]-.001 and aa[2]<bb[2]-.001
    info['status']='SHADOW' if ok else 'KEEP'
    return ({'version':VERSION,'coef':w} if ok else None),info
def independent_candidate(x,nos,model):
    if not model or model.get('version')!=VERSION:return None
    p=predict(x,model['coef']);i=int(np.argmax(p))
    # No change to joint win/pair/wide probabilities.
    return {'choice':str(nos[i]),'p':float(p[i]),'version':VERSION}
