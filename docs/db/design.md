# DB 設計（実験データの保存）

関連 issue：#1（DB 選定）、#2（実験データの保存）、#6（生 EEG の記録）、#7（ライブ生成）、#8（時刻の基準）

## 方針

- **PostgreSQL** を `compose.yml` のサービスとして追加する。
- **重いデータはファイル、DB にはメタデータと時系列の値だけ**を置く。
  - 生 EEG：`data/eeg/<recording_id>/`（#6 で実装済み）
  - 生成音声：`data/audio/<session_id>/`（FLAC）
- **時刻は2種類を持つ。**
  - `offset_ms`：セッション開始からの経過時間（ms）。分析ではこちらを使い、EEG・推定値・音楽を同じ時間軸に並べる（#8）。
  - `*_at`：`timestamptz` 型の実時刻。参考用。DB の `timezone` を `Asia/Tokyo` にして、日本時間で表示する。
- **変わりやすい項目は JSONB** にまとめる（被験者の属性、プロンプトの各パラメータ、音響特徴量、設定値）。項目を増やしても、テーブルの変更は不要。
- 推定モデルが変わっても過去のデータが混ざらないよう、**推定値の1行ごとにどのモデルで出した値かを持たせる**。

## これまでに決めたこと

| 項目 | 決定 |
|---|---|
| 実験条件 | 未定。`sessions.condition` は文字列で持ち、値は後から決める |
| 主観評価 | 今は取らない。`ratings` テーブルだけ用意しておく |
| 音楽生成の方式 | ライブ生成（#7）と `/experiment/feedback`（60 秒ごとに 8 秒生成）の両方を保存できるようにする |
| 被験者の情報 | 仮名コードと属性。属性は自由記述（JSONB）。氏名は DB に入れない |
| テスト実行 | `sessions.is_test` で本番データと区別する（動作確認、`override_current`、中断したリハーサル） |
| 推定値の種類 | 実験中にフィードバックに使った値（online）と、後から別のモデルで推定し直した値（offline）を区別して両方残す |
| 同時実行 | MRT2 は同時に 1 セッションしか扱えないため、`running` のセッションは常に 1 つまでに制限する |

## テーブル一覧

```
participants ──< sessions >── emotion_models
                    │
                    ├──< eeg_recordings     生 EEG ファイルの場所（#6 の録画フォルダ）
                    ├──< va_estimates  >── emotion_models
                    ├──< music_segments     流れていた音楽の区間（両方の生成方式を共通の形で）
                    ├──< audio_files        生成音声ファイルの場所
                    ├──< events             開始・停止・目標の変更・エラーなど
                    └──< ratings            主観評価（今は使わない）
```

### participants（被験者）

| 列 | 型 | 説明 |
|---|---|---|
| id | serial PK | |
| code | text UNIQUE NOT NULL | 仮名コード（例：`P01`）。氏名との対応表は DB の外で管理する |
| attributes | jsonb NOT NULL DEFAULT '{}' | 属性を自由に記述する（例：`{"age_group": "20s", "handedness": "right", "music_training_years": 3}`） |
| memo | text | |
| created_at | timestamptz NOT NULL DEFAULT now() | |

### emotion_models（感情推定モデルのバージョン）

backend の起動時に、読み込んだ重みのハッシュで自動登録する（`INSERT ... ON CONFLICT DO NOTHING`）。構造か重みが変われば別の行になる。

| 列 | 型 | 説明 |
|---|---|---|
| id | serial PK | |
| weights_sha256 | text UNIQUE NOT NULL | Valence・Arousal の重みと前処理設定をまとめたハッシュ |
| name | text NOT NULL | 例：`mamba-256hz-2s` |
| architecture | text NOT NULL | 例：`Mamba_Bi` |
| files | jsonb NOT NULL | 各ファイル名とそれぞれのハッシュ |
| preprocess | jsonb NOT NULL | `preprocess.json` の内容（サンプルレート、窓、フィルタ、正規化、文脈・遅れ） |
| metrics | jsonb | 交差検証の結果（`training_meta.json` から） |
| code_version | text | 学習時の git コミット |
| notes | text | |
| registered_at | timestamptz NOT NULL DEFAULT now() | |

### sessions（実験 1 回分）

| 列 | 型 | 説明 |
|---|---|---|
| id | uuid PK | |
| participant_id | int → participants NULL | テスト実行では空でもよい |
| is_test | boolean NOT NULL DEFAULT false | |
| condition | text | 実験条件（自由記述） |
| generation_mode | text NOT NULL | `'live'` または `'feedback'` |
| music_model | text NOT NULL | 例：`mrt2_small` |
| online_model_id | int → emotion_models NOT NULL | 実験中のフィードバックに使った推定モデル |
| seed | bigint | 音楽生成のシード |
| init_target_v, init_target_a | real | 開始時の目標 V/A（途中の変更は events と music_segments に残る） |
| init_alpha | real | 開始時の補間係数 α |
| config | jsonb NOT NULL DEFAULT '{}' | その他の設定（チャンクの長さ、base_prompt、平滑化の秒数など） |
| status | text NOT NULL DEFAULT 'running' | `'running'` / `'completed'` / `'aborted'` |
| started_at | timestamptz NOT NULL DEFAULT now() | `offset_ms = 0` に当たる実時刻 |
| ended_at | timestamptz | |
| client_t0_ms | double precision | セッション開始時のブラウザの `performance.now()`（#8） |
| muse_t0_ms | double precision | セッション開始時点の muse-js タイムスタンプ。生 EEG を offset_ms に換算するために使う |
| memo | text | |

制約：`running` のセッションは 1 つまで（`CREATE UNIQUE INDEX ... ON sessions ((true)) WHERE status = 'running'`）。

### eeg_recordings（生 EEG ファイル）

#6 の録画フォルダ 1 つにつき 1 行。

| 列 | 型 | 説明 |
|---|---|---|
| id | serial PK | |
| recording_id | text UNIQUE NOT NULL | 録画フォルダ名（例：`20261130-160501-6aee71`） |
| session_id | uuid → sessions NULL | セッションに紐付かない録画（動作確認など）もあり得るので NULL を許す |
| path | text NOT NULL | `data/` からの相対パス |
| fs | int NOT NULL | 256 |
| channels | text[] NOT NULL | `{TP9,AF7,AF8,TP10}` |
| n_samples | bigint | |
| n_gaps | int | 欠損の件数（詳細はフォルダの `events.jsonl`） |
| first_muse_ts, last_muse_ts | double precision | 最初と最後のサンプルの muse-js タイムスタンプ |
| started_at, ended_at | timestamptz | |

### va_estimates（V/A 推定値の時系列）

| 列 | 型 | 説明 |
|---|---|---|
| id | bigserial PK | |
| session_id | uuid → sessions NOT NULL | |
| model_id | int → emotion_models NOT NULL | |
| kind | text NOT NULL | `'online'`（実験中）/ `'offline'`（後から推定し直したもの） |
| offset_ms | double precision NOT NULL | 推定に使った窓の**終わり**の時刻 |
| valence, arousal | real NOT NULL | 「高い側に入る確率」（窓の平均） |
| valence_smoothed, arousal_smoothed | real | 音楽生成に渡した平滑化後の値（online のみ） |
| n_windows | smallint | 平均した窓の数 |
| recording_id | text → eeg_recordings(recording_id) | 元にした生 EEG |
| window_end_sample | bigint | 録画ファイル内でのサンプル番号 |

一意制約：`(session_id, model_id, kind, offset_ms)`。索引：`(session_id, kind, offset_ms)`。
10 分のセッションで約 1,200 行（0.5 秒ごと）。

### music_segments（流れていた音楽の区間）

「時刻 t にどの音楽が流れていたか」を、2 つの生成方式で共通の形にする。

- **ライブ生成：** 1 本の連続した音声のうち、プロンプトを切り替えてから次に切り替えるまでが 1 区間。
- **feedback 方式：** 生成した 1 つのクリップが 1 区間（ループ再生されている間ずっと）。

| 列 | 型 | 説明 |
|---|---|---|
| id | bigserial PK | |
| session_id | uuid → sessions NOT NULL | |
| seq | int NOT NULL | セッション内の通し番号 |
| current_v, current_a | real | 生成時に使った現在の推定値 |
| target_v, target_a | real | 目標値 |
| alpha | real | |
| next_v, next_a | real | 補間後の値（プロンプトの元） |
| prompt | text NOT NULL | |
| prompt_params | jsonb | `{bpm, key, dynamics, instruments, texture}` |
| audio_file_id | bigint → audio_files | |
| audio_start_ms, audio_end_ms | double precision | 音声ファイル内での区間（feedback 方式では 0〜クリップの長さ） |
| play_start_offset_ms | double precision | 被験者が聴き始めた時刻（ブラウザからの再生イベント） |
| play_end_offset_ms | double precision | 次の区間に切り替わった時刻 |
| requested_offset_ms | double precision | 生成を依頼した時刻 |
| gen_ms | real | 生成にかかった時間 |
| reset | boolean | MRT2 の状態をリセットしたか |
| audio_features | jsonb | 区間ごとの音響特徴量（`{rms_mean, centroid_mean, tempo, mode, ...}`） |

一意制約：`(session_id, seq)`。

### audio_files（生成音声ファイル）

| 列 | 型 | 説明 |
|---|---|---|
| id | bigserial PK | |
| session_id | uuid → sessions NOT NULL | |
| path | text NOT NULL | `data/` からの相対パス（例：`audio/<session_id>/stream.flac`、`audio/<session_id>/0003.flac`） |
| format | text NOT NULL | `'flac'` |
| sample_rate | int NOT NULL | 48000 |
| channels | smallint NOT NULL | |
| duration_ms | double precision | |

ライブ生成ではセッションに 1 ファイル、feedback 方式ではクリップごとに 1 ファイル。

### events（イベント）

| 列 | 型 | 説明 |
|---|---|---|
| id | bigserial PK | |
| session_id | uuid → sessions NOT NULL | |
| offset_ms | double precision NOT NULL | |
| type | text NOT NULL | `start` / `stop` / `target_change` / `playback` / `error` / `note` など |
| payload | jsonb NOT NULL DEFAULT '{}' | |
| created_at | timestamptz NOT NULL DEFAULT now() | |

### ratings（主観評価、今は使わない）

| 列 | 型 | 説明 |
|---|---|---|
| id | bigserial PK | |
| session_id | uuid → sessions NOT NULL | |
| timing | text NOT NULL | `'pre'` / `'post'` / `'during'` |
| offset_ms | double precision | `during` のときの時刻 |
| valence, arousal, dominance | real | |
| extra | jsonb NOT NULL DEFAULT '{}' | |

## 書き込みの順序と整合性

- ファイルを書き終えてから、DB の行をコミットする。DB の行が指すファイルは、必ず存在する状態にする。
- 録画は、WebSocket の最初のメッセージで受け取った `session_id` と結び付ける。セッション外の録画（動作確認など）は、`session_id = NULL` のまま残す。
- バックアップは、`pg_dump` と `data/` フォルダを**同じタイミングで**取る。

## 分析での使い方（例）

区間ごとに、その音楽を聴いていた間の V/A の平均を出す。

```sql
SELECT m.seq, m.prompt_params->>'bpm' AS bpm, m.target_v, m.target_a,
       avg(v.valence) AS v_mean, avg(v.arousal) AS a_mean
FROM music_segments m
JOIN va_estimates v
  ON v.session_id = m.session_id
 AND v.kind = 'online'
 AND v.offset_ms >= m.play_start_offset_ms
 AND v.offset_ms <  m.play_end_offset_ms
WHERE m.session_id = $1
GROUP BY m.seq, m.prompt_params, m.target_v, m.target_a
ORDER BY m.seq;
```

## 実装の段取り（案）

1. `compose.yml` に `postgres:17` サービス、名前付きボリューム、ヘルスチェックを追加し、`db/init/001_schema.sql` にこの設計の DDL を書く。
2. backend に DB 接続（`asyncpg` で SQL を直接書く）と、起動時の `emotion_models` 自動登録を入れる。
3. セッションの開始と終了の API を作り、`/eeg_emotion/ws` で `session_id` を受け取って `eeg_recordings`・`va_estimates` に書き込む。
4. 音楽生成（`/experiment/feedback` と、#7 のライブ生成）から `music_segments`・`audio_files` に書き込む。

## 実装状況

| 段取り | 状態 | 場所 |
|---|---|---|
| 1. PostgreSQL とスキーマ | 済 | `compose.yml`（`db` サービス）、`db/init/001_schema.sql` |
| 2. DB 接続とモデルの自動登録 | 済 | `backend/word_haku_api/expdb.py`（セッション開始時にモデルを登録） |
| 3. セッション API と EEG の書き込み | 済 | `routers/route_sessions.py`（`/sessions`）、`/eeg_emotion/ws` に `session_id` を渡すと `eeg_recordings`・`va_estimates` に書き込む。画面は「Session」パネル |
| 4. 音楽の区間の書き込み | 未 | #7（ライブ生成）と一緒に実装する |
| 平滑化した V/A（`*_smoothed`） | 未 | 平滑化の秒数が決まってから |

### 使い方

- `docker compose up -d` で `db` も起動する。スキーマは `pgdata` ボリュームが空のとき（初回）だけ適用される。
  スキーマを作り直すときは `docker compose down` の後に `docker volume rm neurobeet_pgdata`（**データも消える**）。
- 手元から接続：`psql postgresql://neurobeet:neurobeet@localhost:5432/neurobeet`、
  pandas なら `pd.read_sql(sql, "postgresql://neurobeet:neurobeet@localhost:5432/neurobeet")`。
- API：`POST /sessions`（開始）、`POST /sessions/{id}/end`（終了）、`GET /sessions/running`、`GET /sessions`、`POST /sessions/{id}/events`。
  `running` のセッションがあるときに開始しようとすると 409 が返る。
- `DATABASE_URL` を設定しなければ DB は使われず、システムは今までどおり動く。DB への書き込みに失敗しても推論は止まらない（ログに残るだけ）。

## 未決事項

- `condition` の値（実験計画が決まり次第）
- 主観評価を取るか、取るなら尺度（SAM の 9 段階など）
- 平滑化の秒数（学習結果の `voteN_acc` を見て決める）
