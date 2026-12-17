
import json
from pathlib import Path

source = Path("video_ai/observations.json")
target = Path("video_ai/condition_feed.json")

rows = []

if source.exists():

    data = json.loads(
        source.read_text(encoding="utf-8")
    )

    for obs in data.get("observations", []):

        if obs.get("identity_verified") is not True:
            continue

        if obs.get("model_approved") is not True:
            continue

        if obs.get("pre_race_verified") is not True:
            continue

        required = [
            "race_id",
            "horse_number",
            "horse_name",
            "observed_at",
            "evidence",
            "score",
            "video_type"
        ]

        if not all(
            obs.get(k) is not None
            for k in required
        ):
            continue

        if obs["video_type"] not in (
            "paddock", "warmup"
        ):
            continue

        try:
            date, venue, race = (
                obs["race_id"].split("|")
            )

            rows.append({
                "date": date,
                "venue": venue,
                "race": int(race),
                "no": int(obs["horse_number"]),
                "name": obs["horse_name"],
                "field": obs["video_type"],
                "score": float(obs["score"]),
                "observed_at": obs["observed_at"],
                "source": "KeibaAI_V2_video",
                "evidence": obs["evidence"]
            })

        except (ValueError, TypeError):
            continue

target.parent.mkdir(
    parents=True, exist_ok=True
)

target.write_text(
    json.dumps(
        rows,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ),
    encoding="utf-8"
)

print("Validated video observations:", len(rows))
