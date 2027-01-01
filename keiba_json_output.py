"""Normalize NumPy values at the public output boundary; no model or probability changes."""
import math
import numpy as np

def native(value,path='$'):
    if isinstance(value,np.bool_):return bool(value)
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.floating):value=float(value)
    if isinstance(value,np.ndarray):return native(value.tolist(),path)
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('非有限JSON数値: '+path)
        return value
    if isinstance(value,(list,tuple)):return [native(v,f'{path}[{i}]') for i,v in enumerate(value)]
    if isinstance(value,dict):
        out={}
        for k,v in value.items():
            if isinstance(k,np.integer):k=int(k)
            elif isinstance(k,np.bool_):k=bool(k)
            elif isinstance(k,np.floating):k=float(k)
            if k is not None and not isinstance(k,(str,int,float,bool)):raise TypeError('非対応JSONキー: '+path+' '+type(k).__name__)
            if isinstance(k,float) and not math.isfinite(k):raise ValueError('非有限JSONキー: '+path)
            # JSON keys are strings; detect coercion collisions rather than discard entries.
            import json
            ks=k if isinstance(k,str) else json.dumps(k,allow_nan=False)
            if ks in out:raise ValueError('JSONキー重複: '+path+'.'+ks)
            out[ks]=native(v,path+'.'+ks)
        return out
    raise TypeError('非対応JSON型: '+path+' '+type(value).__name__)

def wrap(original):
    def process(races,current,history,now,raw,history_dir,state_path):
        result=original(races,current,history,now,raw,history_dir,state_path)
        normalized_races=native(races,'races');normalized_result=native(result,'stats')
        # Validate both before updating either object; never alter historical ledger.
        races[:]=normalized_races
        return normalized_result
    return process
