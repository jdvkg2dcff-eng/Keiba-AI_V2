"""Four-section stochastic race model. Units are relative, not measured race times."""
import numpy as np

def flow_times(scores,noise,styles,rng,b,distance=1400,pace="auto"):
    m=len(scores)
    try:d=float(distance)
    except (ValueError,TypeError):d=1400.
    if not np.isfinite(d) or d<=0:d=1400.
    endurance=np.clip(d/1400.,.65,1.6)
    st=-np.asarray(styles,dtype=float)/3.
    # Shared pace scenario, with stronger contention if more natural leaders.
    prob=min(.76,.20+.14*max(0,int(np.sum(st>0))-1))
    u=rng.random((b,1))
    p=np.where(u<prob,1.,np.where(u<prob+(1-prob)*.30,-1.,0.))
    if pace in ("high","slow","middle"):p=np.full((b,1),{"high":1.,"slow":-1.,"middle":0.}[pace])
    burst=np.clip(st+.65*rng.normal(size=(b,m)),-2,2)
    form=.78*rng.normal(size=(b,m))*noise
    delay=(rng.random((b,m))<.075)*rng.uniform(.6,2.4,(b,m))
    elapsed=np.zeros((b,m)); fatigue=np.zeros((b,m))
    for part in range(4):
        if part:
            gap=elapsed-elapsed.min(axis=1,keepdims=True)
            crowd=np.mean(gap<5.0,axis=1,keepdims=True)
            traffic=(rng.random((b,m))<np.clip(.07+.24*crowd+.035*(m-8)+.08*(st<0),.03,.55))*(gap>1.0)*(gap<12.0)*rng.uniform(.4,2.0,(b,m))
        else:
            gap=np.zeros((b,m)); traffic=delay
        # Different running roles across the race. The leader can tire; late runners can advance.
        role=(-2.25,-1.0,.55,1.35)[part]*burst
        speed=.22*(scores-50+form+.68*rng.normal(size=(b,m))*noise)
        cost=100-speed+role+traffic+(-1.5,-.9,.35,.9)[part]*p
        if part>=2:
            cost+=fatigue*(.60 if part==2 else 1.35)*endurance
            cost+=.75*p*st
        cost=np.clip(cost,70.,132.)
        elapsed+=cost
        if part<2:
            # Actual early position, early expenditure and shared pace affect later effort.
            g=elapsed-elapsed.min(axis=1,keepdims=True)
            fatigue+=np.maximum(0,.85*burst+.70*p+.5*(g<2.2)+.12*np.maximum(0,100-cost))
    return elapsed
