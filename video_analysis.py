"""Measure motion in an authorized single-horse clip or direct live stream.
Horse identity and crop must be independently verified. Motion is NOT fitness.
"""
import argparse,json,math,os
from pathlib import Path
from datetime import datetime

def measure(source,roi,seconds=15):
 import cv2,numpy as np
 cap=cv2.VideoCapture()
 try:
  if not cap.open(source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,10000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,10000]): raise ValueError('video unavailable')
  fps=cap.get(cv2.CAP_PROP_FPS)
  if not math.isfinite(fps) or not 2<=fps<=120: raise ValueError('unknown FPS')
  stride=max(1,round(fps/8)); prev=None; motion=[]; idx=0
  while idx<int(seconds*fps):
   ok,frame=cap.read()
   if not ok: break
   idx+=1
   if (idx-1)%stride: continue
   x,y,w,h=roi; H,W=frame.shape[:2]
   if min(x,y)<0 or min(w,h)<32 or x+w>W or y+h>H: raise ValueError('ROI outside video')
   gray=cv2.cvtColor(cv2.resize(frame[y:y+h,x:x+w],(160,96)),cv2.COLOR_BGR2GRAY)
   if prev is not None:
    flow=cv2.calcOpticalFlowFarneback(prev,gray,None,.5,3,15,3,5,1.2,0)
    # Remove median translation; remaining flow includes horse AND camera/scene effects.
    flow-=np.median(flow,axis=(0,1)); motion.append(float(np.median(np.linalg.norm(flow,axis=2))))
   prev=gray
  if len(motion)<24: raise ValueError('insufficient frames')
  a=np.asarray(motion); centered=a-a.mean(); power=np.abs(np.fft.rfft(centered))**2; freq=np.fft.rfftfreq(len(a),d=stride/fps); mask=(freq>=.5)&(freq<=3.5)
  peak=float(freq[mask][np.argmax(power[mask])]) if mask.any() and a.std()>1e-4 else None
  return {'samples':len(motion),'duration_seconds':round(len(motion)*stride/fps,2),'median_residual_motion':round(float(np.median(a)),4),'motion_variability':round(float(a.std()),4),'dominant_motion_frequency_hz':peak,'quality_note':'ROI内の光学フロー。歩様・健康・競走能力の判定ではない。カメラ移動、他馬、背景の影響あり。'}
 finally: cap.release()
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--roi',nargs=4,type=int,required=True);p.add_argument('--field',choices=['paddock','warmup'],required=True);p.add_argument('--date',required=True);p.add_argument('--venue',required=True);p.add_argument('--race',type=int,required=True);p.add_argument('--no',type=int,required=True);p.add_argument('--name',required=True);p.add_argument('--observed-at',required=True);p.add_argument('--seconds',type=int,default=15);p.add_argument('--out',default='video_metrics.json');a=p.parse_args()
 if os.environ.get('VIDEO_USE_AUTHORIZED')!='yes': raise SystemExit('Confirm rights to process the video first.')
 if not 5<=a.seconds<=60: raise ValueError('seconds must be 5–60')
 t=datetime.fromisoformat(a.observed_at)
 if t.tzinfo is None: raise ValueError('timezone required')
 if not (Path(a.source).is_file() or a.source.startswith('https://')): raise ValueError('local file or authorized direct HTTPS stream required')
 result=measure(a.source,a.roi,a.seconds)
 out=dict(date=a.date,venue=a.venue,race=a.race,no=a.no,name=a.name,field=a.field,observed_at=t.isoformat(),source='許諾済み映像・手動馬番照合',metrics=result,score=None,status='未校正・能力評価に未反映')
 Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
