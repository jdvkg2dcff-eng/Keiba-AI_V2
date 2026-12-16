# KeibaAI V2
index.html をブラウザで開くか静的ホスティングに配置。実行はWeb Worker内で行い、サーバー不要。最初は架空データ。実データはJSONファイル読込、または data/races.json を同一サイトに置いて再取得。

JSON形式（配列）: [{"date":"2026-12-16","venue":"園田","race":1,"source":"取得元","updated_at":"ISO日時","horses":[{"no":1,"name":"馬名","style":"front","ratings":{"recent":70,"sp":60,"klass":50,"distance":60,"going":50,"time":55,"jockey":60,"pace":50,"bias":50,"gate":50,"weight":50},"condition":{"body":50,"training":50,"paddock":50,"rest":50,"comment":50,"warmup":50,"transport":50},"cancelled":false}]}]
実際は3頭以上。style は front/stalk/close。ratings と condition は0〜100の正規化済みスコアであり、生の馬体重や時計ではない。取得不能項目は null または省略。能力評価と当日補正の馬体重二重計上を避け、基本計算では weight を除き再正規化、当日補正に利用。未校正の正規分布モデルであり実際の勝率としての精度は未検証。固定シードで同条件の再現が可能。履歴は端末内直近10件、エクスポートは現セッション内全件。サイト公開、公式データ取得、正規化、ライブ更新、結果照合、Discord連携は未実装。既存Colabのデータ構造が不明のため接続アダプタは別途必要。
