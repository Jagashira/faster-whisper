# Local Transcriber

`faster-whisper` を使って、音声/動画ファイルをローカルで文字起こしする Python CLI です。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 使い方

入力ファイルと同じ場所に `txt` を保存します。

```bash
python transcribe.py /path/to/audio.mp3
```

日本語として文字起こしする場合:

```bash
python transcribe.py /path/to/audio.mp3 --language ja
```

先頭5分だけ文字起こし:

```bash
python transcribe.py /path/to/audio.mp3 --minutes 5
```

2分目から3分間だけ文字起こし:

```bash
python transcribe.py /path/to/audio.mp3 --start-minutes 2 --minutes 3
```

進捗バーと予測残り時間を必ず表示する:

```bash
python transcribe.py /path/to/audio.mp3 --progress always
```

実行中は次のように、処理対象の音声時間、経過時間、予測残り時間が表示されます。

```text
[█████████████████▋                        ]  42.0% audio 02:06/05:00 elapsed 00:28 ETA 00:39
```

バーは白色で表示され、0.1秒ごとに補間更新されます。さらに細かくしたい場合:

```bash
python transcribe.py /path/to/audio.mp3 --progress always --progress-interval 0.05
```

文字起こし本文だけをターミナルへ出す:

```bash
python transcribe.py /path/to/audio.mp3 --stdout
```

字幕ファイルも作る:

```bash
python transcribe.py /path/to/audio.mp3 --format srt
```

`txt`, `srt`, `vtt`, `json` をまとめて作る:

```bash
python transcribe.py /path/to/audio.mp3 --format all --output transcripts
```

ディレクトリ内の音声/動画をまとめて処理:

```bash
python transcribe.py /path/to/media_dir --recursive --output transcripts
```

## よく使うオプション

- `--model small`: モデル名またはローカルモデルディレクトリ。既定は `small`。
- `--language ja`: 日本語として処理。未指定なら自動判定。
- `--minutes 5`: 指定分だけ処理。
- `--start-minutes 2`: 指定分から開始。
- `--progress auto|always|never`: 進捗バーと予測残り時間を表示。既定は `auto`。
- `--progress-interval 0.1`: 進捗バーの更新間隔を秒で指定。
- `--format txt|srt|vtt|json|all`: 出力形式。
- `--timestamps`: `txt` に時刻を含める。
- `--stdout`: 文字起こし本文だけを標準出力へ表示。
- `--device cpu`: CPUを明示。
- `--compute-type int8`: CPUで軽めに動かす設定。
- `--local-files-only`: 既にローカルにあるモデルだけ使う。

初回実行時は、指定したモデルが Hugging Face のキャッシュにない場合だけモデルのダウンロードが発生します。完全にローカルファイルだけで動かしたい場合は、モデルを先に用意して `--model /path/to/model_dir --local-files-only` を指定してください。
