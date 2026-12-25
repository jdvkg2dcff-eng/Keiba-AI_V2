"""Authorized per-horse clip scorer. Free local detector and motion proxy, NOT proven fitness.
No YouTube download, audio, or automatic betting. Runs as a separate shadow step.
"""
import base64, json, math, os, re, subprocess, tempfile, urllib.parse, urllib.request
from datetime import datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
JST=ZoneInfo('Asia/Tokyo')
def now():return datetime.now(JST)
def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(p)
def load(p,default):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return default
def valid_https(url):
    p=urllib.parse.urlsplit(url)
    if p.scheme!='https' or not p.hostname or p.username or p.password or p.port not in (None,443):raise ValueError('HTTPS source required')
    # Never attempt to turn a public streaming platform URL into a media file.
    if any(p.hostname==h or p.hostname.endswith('.'+h) for h in ('youtube.com','youtu.be','googlevideo.com','x.com','twitter.com','twimg.com','oddspark.com','keiba-lv-st.jp','keiba.go.jp','rakuten.co.jp','netkeiba.com')):raise ValueError('public viewing service is not an authorized direct feed')
    return p
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k):return None
def get_bytes(url,limit,token=None):
    valid_https(url)
    h={'User-Agent':'KeibaAI-authorized-vision/1'}
    if token:h['Authorization']='Bearer '+token
    with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(url,headers=h),timeout=12) as r:
        b=r.read(limit+1);ct=r.headers.get_content_type()
    if len(b)>limit:raise ValueError('source too large')
    return b,ct
def frame_extract(clip):
    # clip must be an individually identified, permission-cleared MP4 of the stated horse.
    b,ct=get_bytes(clip,15_000_000)
    if ct not in ('video/mp4','application/octet-stream') or len(b)<12 or b[4:8]!=b'ftyp':raise ValueError('MP4 only')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'clip.mp4';p.write_bytes(b)
        command=['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe','-i',str(p),'-t','6','-an','-vf','fps=4,scale=640:-2','-frames:v','24','-q:v','4',str(Path(d)/'f%02d.jpg')]
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20)
        frames=[p.read_bytes() for p in sorted(Path(d).glob('f*.jpg'))]
    if len(frames)<16:raise ValueError('less than four seconds of images')
    return frames
MODEL='ssdlite320-coco+opencv-flow+tesseract-v1'
MAX_RUN=6; MAX_DAY=120
_detector=None
def detect(images):
    global _detector
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
    if _detector is None:
        torch.set_num_threads(2)
        w=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        _detector=(ssdlite320_mobilenet_v3_large(weights=w).eval(),w.meta['categories'].index('horse'))
    model,label=_detector
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(images),4):
            ts=[torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255 for im in images[i:i+4]]
            for out in model(ts):
                boxes=[(float(s),[int(v) for v in b]) for b,l,s in zip(out['boxes'],out['labels'],out['scores']) if int(l)==label and float(s)>=.50]
                outputs.append(boxes)
    return outputs
def read_number(crop):
    import cv2,pytesseract
    from pytesseract import Output
    h,w=crop.shape[:2]
    # Approximate central torso only, not surroundings or published odds.
    roi=crop[int(.22*h):int(.85*h),int(.18*w):int(.82*w)]
    if roi.size==0:return None
    g=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    g=cv2.resize(g,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    d=pytesseract.image_to_data(g,config='--psm 11 -c tessedit_char_whitelist=0123456789',output_type=Output.DICT,timeout=3)
    nums=set()
    for x,c in zip(d['text'],d['conf']):
        x=x.strip()
        if re.fullmatch(r'[1-9][0-9]?',x) and float(c)>=85:nums.add(int(x))
    return next(iter(nums)) if len(nums)==1 else None
def analyze(frames,field,detector=detect,ocr=read_number):
    import cv2,numpy as np
    from collections import Counter
    images=[cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR) for b in frames]
    if any(im is None for im in images) or len(images)<16:return {}
    boxes=detector(images)
    if len(boxes)!=len(images):return {}
    previous=None;flows=[];votes=[];good=0
    for i,(im,bs) in enumerate(zip(images,boxes)):
        # Multiple detected horses are ambiguous even with a clear number.
        if len(bs)!=1 or bs[0][0]<.65:
            previous=None;continue
        _,(x,y,X,Y)=bs[0];h,w=im.shape[:2];x=max(0,x);y=max(0,y);X=min(w,X);Y=min(h,Y)
        bw,bh=X-x,Y-y
        if bw<100 or bh<75 or x<=1 or y<=1 or X>=w-1 or Y>=h-1:
            previous=None;continue
        crop=im[y:Y,x:X]
        g=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(192,128))
        if cv2.Laplacian(g,cv2.CV_64F).var()<35:
            previous=None;continue
        good+=1
        if i%2==0:
            n=ocr(crop)
            if n is not None:votes.append(n)
        hist=cv2.calcHist([g],[0],None,[32],[0,256]);cv2.normalize(hist,hist,alpha=1,norm_type=cv2.NORM_L1)
        if previous:
            old,oldhist,ob=previous
            ox,oy,oX,oY=ob;ow=oX-ox;oh=oY-oy
            ratio=bw*bh/(ow*oh)
            center=math.hypot((x+X-ox-oX)/2,(y+Y-oy-oY)/2)
            if .65<=ratio<=1.55 and center<=.45*max(bw,bh) and cv2.compareHist(hist,oldhist,cv2.HISTCMP_BHATTACHARYYA)<.25:
                flow=cv2.calcOpticalFlowFarneback(old,g,None,.5,3,15,3,5,1.2,0)[12:-12,16:-16]
                v=flow.reshape(-1,2);res=v-np.median(v,axis=0)
                flows.append(float(np.median(np.linalg.norm(res,axis=1))))
        previous=(g,hist,(x,y,X,Y))
    quality=round(100*min(good/len(images),len(flows)/(len(images)-1)))
    if len(votes)<4 or len(set(votes))!=1 or good<14 or len(flows)<12 or quality<75:return {}
    med=float(np.median(flows))
    if not .08<med<12:return {}
    variation=float(np.median(np.abs(np.array(flows)-med))/(med+.05))
    if not math.isfinite(variation):return {}
    return {'usable':True,'horse_number_visible':True,'horse_number':votes[0],'quality':quality,'samples':len(flows),'ocr_votes':len(votes),
            'motion_variability':variation,'median_residual_motion':med,
            'evidence':f'単独馬を検出。馬番候補{votes[0]}をOCRで{len(votes)}回一致。連続{len(flows)}区間の画像内残差運動の相対変動{variation:.2f}。',
            'limitations':'馬番・区分は配信元の確認も必要。動きの規則性の代理指標で、歩様・疲労・体調・競走能力の測定ではない。撮影条件にも依存。'}
def pct(v):return type(v) is int and 0<=v<=100
def score(result,horse_no):
    if not isinstance(result,dict) or result.get('usable') is not True or result.get('horse_number_visible') is not True:return None
    if type(result.get('horse_number')) is not int or result['horse_number']!=horse_no:return None
    if not pct(result.get('quality')) or result['quality']<75:return None
    v=result.get('motion_variability')
    if type(v) not in (int,float) or not math.isfinite(v) or v<0:return None
    if result.get('samples',0)<12 or result.get('ocr_votes',0)<4:return None
    value=round(50+max(-15,min(15,(.65-v)*15)),1)
    return {'score':value,'quality':result['quality'],'metrics':{k:result[k] for k in ('motion_variability','median_residual_motion','samples','ocr_votes')},'evidence':result['evidence'],'limitations':result['limitations'],'model':MODEL,'status':'PROVISIONAL'}
def race_start(r):
    t=str(r['time']).replace(':','').zfill(4)
    if not re.fullmatch(r'\d{4}',t):raise ValueError('time')
    return datetime.fromisoformat(r['date']+'T'+t[:2]+':'+t[2:]+':00').replace(tzinfo=JST)
def jobs(races,rows,t):
    candidates={}
    for r in races:
        try:
            start=race_start(r)
            if r.get('completed') or r['date']!=t.date().isoformat() or not t<start<=t+timedelta(minutes=60):continue
            for h in r['horses']:
                if not h.get('cancelled'):candidates[(r['date'],r['venue'],int(r['race']),int(h['no']),h['name'])]=start
        except (KeyError,ValueError,TypeError):continue
    found={}
    for x in rows:
        try:
            # Source contract: authenticated organizer/feed declares horse, phase, pre-race observed time, direct MP4 and permission.
            if x['analysis_authorized'] is not True or x['identity_verified'] is not True or x['phase_verified'] is not True:continue
            k=(x['date'],x['venue'],int(x['race']),int(x['no']),x['name']);start=candidates[k]
            f=x['field'];stamp=datetime.fromisoformat(x['observed_at'])
            if f not in ('paddock','warmup') or stamp.tzinfo is None or not start-timedelta(minutes=60)<stamp<=t<start:continue
            if stamp.astimezone(JST).date().isoformat()!=k[0]:continue
            if f=='warmup' and stamp<start-timedelta(minutes=20):continue
            valid_https(x['clip_url'])
            ident='|'.join(map(str,(*k,f)))
            if ident not in found or stamp>found[ident][1]:found[ident]=(x,stamp,start,k)
        except (TypeError,KeyError,ValueError,AttributeError):continue
    return sorted(found.items(),key=lambda a:a[1][2])
def collect(races,rows,cache,t,extract,judge,checkpoint=lambda:None,clock=now):
    pending=jobs(races,rows,t); calls=0;rec=cache.setdefault('records',{});attempts=cache.setdefault('attempts',{})
    for ident,(x,stamp,start,k) in pending:
        if ident in rec or attempts.get(ident,0)>=2 or calls>=MAX_RUN or cache['calls']>=MAX_DAY:continue
        if clock()>=start-timedelta(seconds=25):continue
        try:frames=extract(x['clip_url'])
        except Exception:
            attempts[ident]=attempts.get(ident,0)+1;checkpoint();continue
        if clock()>=start-timedelta(seconds=25):continue
        attempts[ident]=attempts.get(ident,0)+1;cache['calls']+=1;calls+=1;checkpoint()
        try:v=score(judge(frames,x['field']),k[3])
        except Exception:v=None
        saved=clock()
        if v is not None and saved<start:
            rec[ident]={**v,'observed_at':stamp.isoformat(),'scored_at':saved.isoformat(),'source':'許諾済み個別映像・局所運動参考点','date':k[0],'venue':k[1],'race':k[2],'no':k[3],'name':k[4],'field':x['field']}
            checkpoint()
    return len(pending),calls
def annotate(races,cache,status):
    for r in races:
        r['vision_scoring_status']=status
        for h in r.get('horses',[]):
            h.pop('vision_scores',None)
            for f in ('paddock','warmup'):
                ident='|'.join(map(str,(r.get('date'),r.get('venue'),r.get('race'),h.get('no'),h.get('name'),f)))
                x=cache.get('records',{}).get(ident)
                if x is not None:h.setdefault('vision_scores',{})[f]=x
def main():
    p=Path('data/races.json');c=Path('.phase6-state/vision-scoring-free-v1.json')
    if not p.exists():return
    races=load(p,None)
    if not isinstance(races,list):raise ValueError('races array required')
    t=now();day=t.date().isoformat();cache=load(c,{})
    if cache.get('day')!=day:cache={'day':day,'calls':0,'records':{},'attempts':{}}
    status='WAIT_AUTHORIZED_FEED'
    url=os.getenv('KEIBA_VIDEO_MANIFEST_URL','').strip()
    if not url:status='WAIT_AUTHORIZED_FEED'
    elif os.getenv('KEIBA_VISION_ENABLED')!='yes':status='DISABLED'
    else:
        try:
            data,ct=get_bytes(url,1_000_000,os.getenv('KEIBA_VIDEO_MANIFEST_TOKEN') or None)
            rows=json.loads(data)
            if not isinstance(rows,list):raise ValueError('manifest array required')
            n,calls=collect(races,rows,cache,t,frame_extract,analyze,lambda:atomic(c,cache))
            status='OBSERVATION_AVAILABLE' if cache['records'] else 'NO_VERIFIED_SCORE'
            print('Authorized clip candidates:',n,'; Local attempts:',calls,'; provisional scores:',len(cache['records']),flush=True)
        except Exception as e:
            status='FEED_OR_AI_ERROR';print('Video scoring skipped:',type(e).__name__,flush=True)
    annotate(races,cache,status);atomic(p,races);atomic(c,cache)
    print('Local video scoring:',status,'; no auto-forecast changes',flush=True)
if __name__=='__main__':main()
