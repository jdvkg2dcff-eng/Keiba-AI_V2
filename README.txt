Phase 8 — 追加観察情報統合版
1. index.html, update.py, phase6.py, observations.py をリポジトリ直下に配置。
2. update-races.yml を .github/workflows/ に配置。既存のNAR利用許諾設定を維持。
3. Run workflow で動作確認。Pages設定は GitHub Actions のまま。
追加データ配信元は未接続。許諾済みHTTPS JSON配信元がある場合のみ、ActionsのVariablesに CONDITION_FEED_URL, CONDITION_USE_AUTHORIZED=yes、認証が必要なら Secrets に CONDITION_FEED_TOKEN を設定。
JSONは配列。各要素は date (YYYY-MM-DD), venue, race, no, name, field (training/paddock/comment/warmup/body/transport), score (0–100), observed_at (タイムゾーン付きISO日時), source, evidence。現状は当日かつ発走前に観察された値だけを採用する。scoreは配信元で評価済みの数値であり、文章・映像から自動推定するモデルではない。公開に許可された情報のみ使用。
外部配信元がなくても既存NAR処理を継続する。サイト上で観察評価と根拠を入力して再計算可能。動画は端末内で再生のみ。手動評価は自動更新で消える場合があり、サーバー学習には反映されない。
無料の全場全馬対応の調教・コメント・パドック・返し馬データ配信元は未確保。映像AIや各サイト固有の自動取得器は未実装。
テスト: Python構文、JS構文、添付NAR ZIP 47レース489頭、追加情報の照合と未来日時排除（テスト用データ）。オンライン接続とブラウザ実動作は未検証。
