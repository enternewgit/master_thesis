# study — 感情推定モデルの学習

MEEG データセットから、Muse S2 で使える V/A 推定モデルを学習し、backend にそのまま置ける形で書き出す。
Colab と大学の GPU サーバのどちらでも同じコマンドで動く。

## 旧学習コードからの変更点

| 項目 | 旧コード | このコード |
|---|---|---|
| サンプルレート | 1000Hz の生データを 200Hz と思い込んで使用 | 1000Hz → **256Hz**（Muse と同じ） |
| フィルタ | なし | **1–50Hz バンドパス**（ゼロ位相 Butterworth、1000Hz の段階で適用） |
| 窓 | 100 サンプル（実際は 0.1 秒） | **2 秒**（設定で変更可）、stride 1 秒 |
| チャンネル | AF3, AF4, T7, T8 | **Muse の並び順** TP9, AF7, AF8, TP10 ← T7, AF3, AF4, T8 |
| 正規化 | 学習データ全体の平均・標準偏差（stats.joblib） | **窓ごと・チャンネルごとの z-score**（機器による差の影響を減らす） |
| 被験者の分割 | 外側は被験者単位、内側は試行単位 | 外側・内側とも**被験者単位**（未知の被験者への汎化を評価） |
| 評価 | 試行単位の多数決のみ | 窓単位 / 試行単位 / **N 窓で多数決したときの精度** |
| 本番用モデル | テスト精度が最も高い fold の重み | CV の結果（ハイパーパラメータの中央値）で**全被験者を使って学習し直したもの** |

ラベルは配布時点で二値化されている（0/1）。モデルの出力は「高い側に入る確率」。

## ファイル

| ファイル | 役割 |
|---|---|
| `configs/mamba_256hz_2s.json` | すべての設定（パス、前処理、窓、HPO、CV） |
| `prepare_data.py` | MEEG の `sample_N.dat` → 4ch・256Hz・フィルタ済みの `sample_N.npz` |
| `train.py` | 被験者単位の交差検証 + 本番用モデルの書き出し |
| `check_parity.py` | backend のリアルタイム前処理が学習時と一致しているかを確認 |
| `common.py` / `models.py` | 共通処理とモデル定義（Mamba_Bi / Transformer / AT-DGNN） |

## 実行方法

### Colab

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone <このリポジトリ> /content/neurobeet   # または study/ を Drive に置く
%cd /content/neurobeet/study
!pip install -q optuna mamba-ssm causal-conv1d --no-build-isolation
```

`configs/mamba_256hz_2s.json` の `raw_dir`、`prepared_dir`、`output_dir` を自分の Drive のパスに合わせる
（既定値は `/content/drive/MyDrive/Graduation_Research/...`）。

```bash
python prepare_data.py --config configs/mamba_256hz_2s.json      # 1回だけ（数分）
python train.py --config configs/mamba_256hz_2s.json --quick     # 動作確認（数分）
python train.py --config configs/mamba_256hz_2s.json             # 本番
```

途中で接続が切れても、同じコマンドを再実行すれば終わった fold は飛ばして続きから再開する。

### 大学の GPU サーバ

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # ドライバに合う CUDA 版を選ぶ
pip install -r requirements.txt --no-build-isolation
python prepare_data.py --config configs/mamba_256hz_2s.json --raw-dir /data/MEEG --prepared-dir /data/MEEG_256
nohup python train.py --config configs/mamba_256hz_2s.json --prepared-dir /data/MEEG_256 --output-dir ./runs > train.log 2>&1 &
```

`mamba-ssm` のビルドに失敗する場合は、torch と CUDA のバージョンに合うビルド済み wheel を
https://github.com/state-spaces/mamba/releases から直接入れる（backend の Dockerfile と同じ方法）。

### 評価条件を比べる（論文の条件との比較）

| | コマンド | データの分け方 | 目的 |
|---|---|---|---|
| ① | `python train.py --config configs/paper_32ch_4s.json` | 32ch・**試行単位**・4秒窓・10 fold | 論文（AT-DGNN）とほぼ同じ条件。パイプラインが正しいかの確認 |
| ② | `python train.py --config configs/mamba_256hz_2s.json --cv trial --window-seconds 4 --stride-seconds 4` | 4ch・**試行単位**・4秒窓 | 32ch → 4ch で精度がどれだけ落ちるか |
| 基準 | `python train.py --config configs/mamba_256hz_2s.json` | 4ch・**被験者単位**・2秒窓 | 実際の運用（初めて使う人）に近い条件 |

- ①は 32ch のデータが別に必要なので、先に `python prepare_data.py --config configs/paper_32ch_4s.json` を1回実行する（出力先は `MEEG_prepared_256hz_32ch`）。
- **試行単位**では、テストの人の別の試行が学習に入るうえ、全員が同じ20曲を聴いているため、同じ曲を聴いた別の人のデータも学習に入る。そのため精度は高く出やすく、**初めて使う人に対する精度ではない**。
- ①と②は比較用なので、backend 用のモデルは書き出さない（`[export] skipped` と表示される）。結果は `runs/paper-32ch-4s-cvtrial/`、`runs/mamba-256hz-2s-4s-cvtrial/` に保存される。
- ①で論文の AT-DGNN と比べたい場合は `--models Mamba_Bi AT-DGNN` を付ける（`models.py` の AT-DGNN は旧コードの簡易版で、論文の実装そのものではない）。

### 窓の長さを比較する

```bash
python train.py --config configs/mamba_256hz_2s.json --window-seconds 1 --stride-seconds 0.5
python train.py --config configs/mamba_256hz_2s.json --window-seconds 4 --stride-seconds 2
python train.py --config configs/mamba_256hz_2s.json --models Mamba_Bi Transformer AT-DGNN --skip-final
```

結果は `<output_dir>/<name>-<窓の秒数>s/` に分かれて保存される。

## 出力

```
runs/mamba-256hz-2s-2s/
├── config_used.json      実際に使った設定
├── folds.csv             fold ごとの結果（窓 / 試行 / voteN の精度、ハイパーパラメータ、混同行列）
├── summary.csv           モデル × ラベルごとの平均と標準偏差
└── export/Mamba_Bi/
    ├── prod_Mamba_Bi_4ch_Valence.pth
    ├── prod_Mamba_Bi_4ch_Arousal.pth
    ├── preprocess.json   backend の前処理設定（このファイルで推論の条件が決まる）
    └── training_meta.json  学習条件、CV の結果、git コミット
```

### 読み方

- `window_acc`：0.5〜数秒の窓 1 個での精度。**リアルタイム推定の実力に一番近い値**
- `trial_acc`：1 分の試行全体を平均したときの精度。論文で他手法と比べる値
- `voteN_acc`：連続する N 窓の確率を平均したときの精度。
  backend で V/A を何秒分平滑化すればよいかの根拠になる
  （N 窓がカバーする時間 = 窓の長さ + (N−1) × stride）

## backend への反映

1. `export/Mamba_Bi/` の中身（`.pth` 2つと `preprocess.json`）を、リポジトリの `models/` にコピーする
2. backend を再起動する。ログに `loaded config 'mamba-256hz-2s' from /models/preprocess.json` と出れば反映されている
   （`curl localhost:8001/eeg_emotion/status` の `preprocess` でも確認できる）
3. 古い `prod_*_stats.joblib` は使われなくなる（正規化が `window_zscore` のため）

backend が読み込めるのは Mamba_Bi（`d_model=64`）だけ。Transformer と AT-DGNN は比較用。

## 学習と推論が一致しているかの確認

```bash
python check_parity.py --config configs/mamba_256hz_2s.json \
    --export-dir runs/mamba-256hz-2s-2s/export/Mamba_Bi --subjects 1 2 3 --label Valence
```

同じモデル・同じ試行に対して、学習時の前処理と、backend のリアルタイム前処理（0.5 秒ごとに送られる塊）の
両方で精度を出して比べる。`MISMATCH` と出たら推論側の前処理がずれている。

**既知の注意点：** backend は送られてきた短い塊（2 秒の窓なら 2 秒分）ごとにバンドパスをかけるため、
1Hz の high-pass が塊の両端で歪む。このスクリプトで差が大きく出た場合は、
サーバ側で直近数秒分をバッファしてからフィルタをかける方式（issue #6）に切り替える。

## 限界

- MEEG は研究用の 32ch 機器（Neuracle）で計測されている。Muse とは基準電極も信号特性も違うので、
  CV の精度がそのまま Muse で出るとは限らない
- 4ch は Muse に近い位置（T7, AF3, AF4, T8）で代用しており、同じ位置ではない
