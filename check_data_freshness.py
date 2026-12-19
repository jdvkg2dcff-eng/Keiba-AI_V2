"""Independent public-data health check; no NAR/Netkeiba requests."""
import json, os, sys, time
from datetime import datetime
from pathlib import Path
from urllib.request import Request,urlopen
from zoneinfo import ZoneInfo
URL="https://jdvkg2dcff-eng.github.io/Keiba-AI_V2/data/races.json"
JST=ZoneInfo("Asia/Tokyo")
P=Path(".freshness-result.json")
def check(now):
    try:
        req=Request(URL+"?health="+str(int(time.time())),headers={"User-Agent":"KeibaAI freshness checker","Cache-Control":"no-cache"})
        with urlopen(req,timeout=25) as r:
            raw=json.loads(r.read(20_000_001))
        if not isinstance(raw,list) or not raw:raise ValueError("empty or invalid race data")
        times=[]
        for row in raw:
            try:
                stamp=datetime.fromisoformat(row["updated_at"])
                if stamp.tzinfo is not None and row.get("date")==now.date().isoformat():times.append(stamp)
            except (KeyError,ValueError,TypeError):pass
        if not times:return True,"当日データの公開を確認できません（休催・元データ未公開の場合もあります）。"
        age=max(0,(now-max(times)).total_seconds()/60)
        return age>=20,f"公開データの最終更新は約{int(age)}分前です。"
    except Exception as e:
        return True,"公開データの確認失敗: "+type(e).__name__
def recover(now):
    if not 9<=now.hour<=21 or (now.hour==9 and now.minute<18):
        print("No recovery outside update window")
        return
    state=json.loads(P.read_text())
    if not state["stale"]:return
    token=os.environ.get("RECOVERY_TOKEN","")
    branch=os.environ.get("RECOVERY_BRANCH","")
    repo=os.environ.get("GITHUB_REPOSITORY","")
    if not token or not branch or repo!="jdvkg2dcff-eng/Keiba-AI_V2":
        raise SystemExit("Recovery configuration missing")
    api="https://api.github.com/repos/"+repo+"/actions/workflows/update-races.yml"
    headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","Content-Type":"application/json","User-Agent":"KeibaAI freshness recovery"}
    try:
        with urlopen(Request(api+"/runs?per_page=20",headers=headers),timeout=20) as r:
            runs=json.load(r).get("workflow_runs",[])
        if any(x.get("status")!="completed" for x in runs):
            print("Existing update is running or queued; no duplicate dispatch")
            return
        recent=[datetime.fromisoformat(x["created_at"].replace("Z","+00:00")) for x in runs]
        if recent and (now-max(recent)).total_seconds()<900:
            print("Update started within 15 minutes; no duplicate dispatch")
            return
        body=json.dumps({"ref":branch}).encode()
        with urlopen(Request(api+"/dispatches",headers=headers,data=body,method="POST"),timeout=20) as r:
            if not 200<=r.status<300:raise RuntimeError("dispatch rejected")
        print("Missed update recovery dispatched")
    except Exception as e:
        raise SystemExit("Recovery check failed: "+type(e).__name__) from None
def main():
    now=datetime.now(JST)
    if "--recover" in sys.argv:
        recover(now);return
    if "--notify" in sys.argv:
        report=json.loads(P.read_text())
        if not report["stale"]:return
        url=os.environ.get("DISCORD_WEBHOOK_URL","").strip()
        if not url.startswith(("https://discord.com/api/webhooks/","https://discordapp.com/api/webhooks/")):
            raise SystemExit("DISCORD_WEBHOOK_URL 未設定")
        content="【KeibaAI 自動更新警告】\n"+report["message"]+"\n自動取得・公開反映を確認してください。\nhttps://github.com/jdvkg2dcff-eng/Keiba-AI_V2/actions"
        body=json.dumps({"content":content,"allowed_mentions":{"parse":[]}},ensure_ascii=False).encode()
        try:
            with urlopen(Request(url,data=body,headers={"Content-Type":"application/json","User-Agent":"KeibaAI freshness checker"},method="POST"),timeout=30) as r:
                if not 200<=r.status<300:raise RuntimeError("notification rejected")
        except Exception as e:
            raise SystemExit("Discord通知失敗: "+type(e).__name__) from None
        marker=Path(".freshness-alert");marker.mkdir(exist_ok=True);(marker/"sent").write_text(now.isoformat())
        print("Freshness alert sent")
        return
    if os.environ.get("GITHUB_EVENT_NAME")=="schedule" and now.hour==9 and now.minute<18:
        stale,msg=False,"朝の更新待機時間"
    else:
        stale,msg=check(now)
    P.write_text(json.dumps({"stale":stale,"message":msg},ensure_ascii=False))
    print(msg)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:
            f.write("stale="+str(stale).lower()+"\nhour="+now.strftime("%Y%m%d%H")+"\n")
if __name__=="__main__":main()
