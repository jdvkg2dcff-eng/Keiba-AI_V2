"""Opt-in live horse detection, OCR candidates, AP10K pose measurement.
Never turns unvalidated observations into fitness scores.
Run on an authorized video workstation, not the public Pages server.
"""
import argparse,json,os,time,re,math
from collections import defaultdict,Counter
from datetime import datetime,timezone
from pathlib import Path

def consensus(votes,allowed):
 c=Counter(v for v in votes if v in allowed)
 if not c:return None
 n,k=c.most_common(1)[0]
 return n if k>=4 and k/sum(c.values())>=.85 and sum(c.values())==len(votes) else None

def summarize(samples):
 import numpy as np
 if len(samples)<8:return None
 # AP10K: eyes, nose, neck, tail root, left/right front and rear limbs.
 # Image-plane joint angles, not a diagnosis or an assessment of fitness.
 arr=np.asarray(samples,float)
 result={}
 for label,ids in {'front_left':(5,6,7),'front_right':(8,9,10),'rear_left':(11,12,13),'rear_right':(14,15,16)}.items():
  a,b,c=(arr[:,i,:2] for i in ids); u=a-b;v=c-b; den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
  ok=(arr[:,list(ids),2].min(axis=1)>=.5)&(den>1e-6)
  if ok.sum()<8:continue
  ang=np.degrees(np.arccos(np.clip((u*v).sum(axis=1)[ok]/den[ok],-1,1)))
  result[label]={'samples':int(ok.sum()),'median_angle_deg':round(float(np.median(ang)),2),'angle_iqr_deg':round(float(np.percentile(ang,75)-np.percentile(ang,25)),2)}
 return result or None

def run(spec):
 import cv2,numpy as np,pytesseract
 from ultralytics import YOLO
 from rtmlib import RTMPose
 if os.getenv('VIDEO_USE_AUTHORIZED')!='yes':raise PermissionError('video permission not confirmed')
 source=spec['source']; source=source if source.startswith('https://') else str(Path(source).resolve())
 if not source.startswith('https://') and not Path(source).is_file():raise ValueError('direct authorized HTTPS stream or file required')
 start=datetime.fromisoformat(spec['start']); stop=datetime.fromisoformat(spec['stop']); now=datetime.now(timezone.utc)
 if start.tzinfo is None or stop.tzinfo is None or not start<=now<stop: return []
 if spec['field'] not in ('paddock','warmup'):raise ValueError('field')
 allowed={int(h['no']):h['name'] for h in spec['horses']}; detector=YOLO(spec.get('detector','yolo11n.pt'))
 pose=RTMPose(spec['pose_model'],model_input_size=(256,256),backend='onnxruntime',device='cpu')
 cap=cv2.VideoCapture(); votes=defaultdict(list); samples=defaultdict(list); last={}; begin=time.monotonic()
 try:
  if not cap.open(source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,10000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,10000]):raise RuntimeError('stream unavailable')
  while datetime.now(timezone.utc)<stop and time.monotonic()-begin<min(120,int(spec.get('seconds',45))):
   ok,frame=cap.read()
   if not ok:break
   if time.monotonic()-last.get('frame',-100)<.25:continue
   last['frame']=time.monotonic(); res=detector.track(frame,persist=True,classes=[17],verbose=False,conf=.55,tracker='bytetrack.yaml')[0]
   if res.boxes is None or res.boxes.id is None:continue
   for box,tid in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.id.int().cpu().tolist()):
    x,y,X,Y=map(int,box);x=max(0,x);y=max(0,y);X=min(frame.shape[1],X);Y=min(frame.shape[0],Y)
    crop=frame[y:Y,x:X]
    if crop.size==0 or min(crop.shape[:2])<64:continue
    # Configurable saddlecloth search ROI, relative to detected horse.
    a,b,c,d=spec.get('saddle_roi',[.25,.15,.75,.65]); H,W=crop.shape[:2]; roi=crop[int(b*H):int(d*H),int(a*W):int(c*W)]
    if roi.size:
     gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY); gray=cv2.resize(gray,None,fx=2,fy=2)
     data=pytesseract.image_to_data(gray,config='--psm 7 -c tessedit_char_whitelist=0123456789',output_type=pytesseract.Output.DICT,timeout=2)
     found=[int(t) for t,q in zip(data['text'],data['conf']) if re.fullmatch(r'\d{1,2}',t.strip()) and float(q)>=85]
     if len(found)==1:votes[tid].append(found[0])
    kp,sc=pose(frame,bboxes=[np.array([x,y,X,Y])]); kp=np.asarray(kp);sc=np.asarray(sc)
    if kp.shape==(1,17,2) and sc.shape==(1,17):samples[tid].append(np.concatenate([kp[0],sc[0,:,None]],axis=1).tolist())
 finally:cap.release()
 candidates={tid:consensus(v,allowed) for tid,v in votes.items()}; counts=Counter(n for n in candidates.values() if n is not None);out=[]
 for tid,n in candidates.items():
  if n is None or counts[n]!=1:continue
  metrics=summarize(samples[tid])
  if not metrics:continue
  out.append(dict(date=spec['date'],venue=spec['venue'],race=int(spec['race']),no=n,name=allowed[n],field=spec['field'],observed_at=datetime.now(timezone.utc).isoformat(),source='authorized live video / OCR candidate',evidence='AP10K image-plane joint angle measurements; identity not independently verified',score=None,metrics=metrics,status='identity candidate; uncalibrated'))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',default='live_observations.json');p.add_argument('--watch',action='store_true');a=p.parse_args();done=set();out=[]
 while True:
  specs=json.loads(Path(a.config).read_text()); now=datetime.now(timezone.utc)
  for s in specs:
   key=(s['date'],s['venue'],s['race'],s['field'],s['start'])
   if key in done:continue
   if datetime.fromisoformat(s['start'])<=now<datetime.fromisoformat(s['stop']):
    try:out.extend(run(s));done.add(key)
    except Exception as e:print('Video skipped:',type(e).__name__,flush=True);done.add(key)
    path=Path(a.out);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)
  if not a.watch:break
  if not specs or all(datetime.fromisoformat(s['stop'])<=datetime.now(timezone.utc) for s in specs):break
  time.sleep(10)
if __name__=='__main__':main()
