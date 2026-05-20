#!/usr/bin/env python3
"""Local audio/video transcription CLI using faster-whisper."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence, TextIO


MEDIA_EXTENSIONS = {
    ".aac",
    ".aiff",
    ".flac",
    ".m4a",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
    ".wma",
}


@dataclass(frozen=True)
class SegmentRecord:
    id: int | None
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptRecord:
    source: str
    model: str
    task: str
    language: str | None
    language_probability: float | None
    duration: float | None
    duration_after_vad: float | None
    segments: list[SegmentRecord]

    @property
    def plain_text(self) -> str:
        return "\n".join(segment.text.strip() for segment in self.segments if segment.text.strip())


@dataclass
class ProgressReporter:
    total_seconds: float | None
    start_seconds: float
    enabled: bool
    stream: TextIO = sys.stderr
    width: int = 28

    def __post_init__(self) -> None:
        self.started_at = time.monotonic()
        self.last_line_length = 0

    def update(self, current_audio_end: float) -> None:
        if not self.enabled:
            return

        processed_seconds = self.processed_seconds(current_audio_end)
        elapsed_seconds = time.monotonic() - self.started_at
        line = self.render_line(processed_seconds, elapsed_seconds)
        padding = max(0, self.last_line_length - len(line))
        self.stream.write("\r" + line + (" " * padding))
        self.stream.flush()
        self.last_line_length = len(line)

    def finish(self) -> None:
        if not self.enabled:
            return

        if self.total_seconds is not None:
            self.update(self.start_seconds + self.total_seconds)
        self.stream.write("\n")
        self.stream.flush()

    def processed_seconds(self, current_audio_end: float) -> float:
        if current_audio_end >= self.start_seconds:
            processed = current_audio_end - self.start_seconds
        else:
            processed = current_audio_end

        if self.total_seconds is None:
            return max(0.0, processed)
        return min(max(0.0, processed), self.total_seconds)

    def render_line(self, processed_seconds: float, elapsed_seconds: float) -> str:
        if self.total_seconds is None or self.total_seconds <= 0:
            return (
                f"progress audio {format_duration(processed_seconds)} "
                f"elapsed {format_duration(elapsed_seconds)} ETA --:--"
            )

        ratio = min(processed_seconds / self.total_seconds, 1.0)
        done = int(round(self.width * ratio))
        bar = "#" * done + "-" * (self.width - done)
        percent = ratio * 100
        eta_seconds = estimate_eta(elapsed_seconds, ratio)
        return (
            f"[{bar}] {percent:5.1f}% "
            f"audio {format_duration(processed_seconds)}/{format_duration(self.total_seconds)} "
            f"elapsed {format_duration(elapsed_seconds)} ETA {format_duration(eta_seconds)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="指定した音声/動画ファイルをローカルで文字起こしします。",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="文字起こしする音声/動画ファイル、またはメディアファイルを含むディレクトリ",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="出力ファイル、または出力ディレクトリ。未指定なら入力ファイルと同じ場所に保存します。",
    )
    parser.add_argument(
        "--format",
        choices=("txt", "srt", "vtt", "json", "all"),
        default="txt",
        help="出力形式。既定は txt。",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="保存に加えて、文字起こし本文だけを標準出力へ出します。",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="txt 出力にセグメントごとの時刻を含めます。",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        help="文字起こしする長さを分で指定します。例: --minutes 5",
    )
    parser.add_argument(
        "--start-minutes",
        type=float,
        default=0.0,
        help="開始位置を分で指定します。例: --start-minutes 2 --minutes 3",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="path がディレクトリの場合、サブディレクトリも処理します。",
    )
    parser.add_argument(
        "--progress",
        choices=("auto", "always", "never"),
        default="auto",
        help="進捗バーと予測残り時間の表示。既定は auto。",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="faster-whisper のモデル名、またはローカルモデルディレクトリ。既定は small。",
    )
    parser.add_argument(
        "--language",
        help='音声の言語コード。日本語なら "ja"。未指定なら自動判定します。',
    )
    parser.add_argument(
        "--task",
        choices=("transcribe", "translate"),
        default="transcribe",
        help='transcribe はそのまま文字起こし、translate は英訳します。既定は "transcribe"。',
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="推論デバイス。既定は auto。",
    )
    parser.add_argument(
        "--compute-type",
        default="default",
        help='計算精度。CPUなら "int8"、GPUなら "float16" など。既定は default。',
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="デコード時の beam size。既定は 5。",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="無音区間を除く VAD を使わずに処理します。",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="モデルが未キャッシュの場合もダウンロードせず、ローカルファイルだけを使います。",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.minutes is not None and args.minutes <= 0:
        raise SystemExit("--minutes は 0 より大きい値を指定してください。")
    if args.start_minutes < 0:
        raise SystemExit("--start-minutes は 0 以上の値を指定してください。")
    if not args.path.exists():
        raise SystemExit(f"入力パスが見つかりません: {args.path}")


def find_media_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]

    pattern = "**/*" if recursive else "*"
    files = [
        candidate
        for candidate in path.glob(pattern)
        if candidate.is_file() and candidate.suffix.lower() in MEDIA_EXTENSIONS
    ]
    return sorted(files)


def build_clip_timestamps(start_minutes: float, minutes: float | None) -> str:
    start_seconds = start_minutes * 60
    if minutes is None and start_seconds == 0:
        return "0"
    if minutes is None:
        return format_seconds_arg(start_seconds)

    end_seconds = start_seconds + minutes * 60
    return f"{format_seconds_arg(start_seconds)},{format_seconds_arg(end_seconds)}"


def format_seconds_arg(seconds: float) -> str:
    if seconds.is_integer():
        return str(int(seconds))
    return f"{seconds:.3f}".rstrip("0").rstrip(".")


def progress_enabled(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    return sys.stderr.isatty()


def planned_audio_seconds(info, args: argparse.Namespace) -> float | None:
    duration = getattr(info, "duration", None)
    start_seconds = args.start_minutes * 60

    if args.minutes is not None:
        requested_seconds = args.minutes * 60
        if duration is None:
            return requested_seconds
        return min(requested_seconds, max(0.0, float(duration) - start_seconds))

    if duration is None:
        return None
    return max(0.0, float(duration) - start_seconds)


def estimate_eta(elapsed_seconds: float, ratio: float) -> float | None:
    if ratio <= 0:
        return None
    return max(0.0, (elapsed_seconds / ratio) - elapsed_seconds)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"

    rounded_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(rounded_seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def load_model(args: argparse.Namespace):
    try:
        from faster_whisper import WhisperModel
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "faster-whisper が見つかりません。先に `python -m pip install -r requirements.txt` "
            "を実行してください。"
        ) from exc

    return WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        local_files_only=args.local_files_only,
    )


def transcribe_file(model, path: Path, args: argparse.Namespace) -> TranscriptRecord:
    segments_iter, info = model.transcribe(
        str(path),
        language=args.language,
        task=args.task,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        clip_timestamps=build_clip_timestamps(args.start_minutes, args.minutes),
    )

    total_seconds = planned_audio_seconds(info, args)
    if total_seconds is not None:
        print_status(f"estimated audio length: {format_duration(total_seconds)}")

    progress = ProgressReporter(
        total_seconds=total_seconds,
        start_seconds=args.start_minutes * 60,
        enabled=progress_enabled(args.progress),
    )
    progress.update(args.start_minutes * 60)

    segments: list[SegmentRecord] = []
    try:
        for segment in segments_iter:
            segments.append(
                SegmentRecord(
                    id=getattr(segment, "id", None),
                    start=float(segment.start),
                    end=float(segment.end),
                    text=segment.text.strip(),
                )
            )
            progress.update(float(segment.end))
    finally:
        progress.finish()

    print_status(f"completed in: {format_duration(time.monotonic() - progress.started_at)}")

    return TranscriptRecord(
        source=str(path),
        model=args.model,
        task=args.task,
        language=getattr(info, "language", None),
        language_probability=getattr(info, "language_probability", None),
        duration=getattr(info, "duration", None),
        duration_after_vad=getattr(info, "duration_after_vad", None),
        segments=segments,
    )


def target_formats(format_name: str) -> tuple[str, ...]:
    if format_name == "all":
        return ("txt", "srt", "vtt", "json")
    return (format_name,)


def resolve_output_path(
    source: Path,
    output: Path | None,
    output_format: str,
    total_inputs: int,
    total_formats: int,
) -> Path:
    if output is None:
        return source.with_suffix(f".{output_format}")

    output_is_directory = (
        output.exists() and output.is_dir()
    ) or total_inputs > 1 or total_formats > 1 or output.suffix == ""

    if output_is_directory:
        return output / f"{source.stem}.{output_format}"

    if output.suffix:
        return output

    return output.with_suffix(f".{output_format}")


def write_outputs(
    record: TranscriptRecord,
    source: Path,
    args: argparse.Namespace,
    total_inputs: int,
) -> list[Path]:
    formats = target_formats(args.format)
    written: list[Path] = []

    for output_format in formats:
        output_path = resolve_output_path(
            source=source,
            output=args.output,
            output_format=output_format,
            total_inputs=total_inputs,
            total_formats=len(formats),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            render(record, output_format, args.timestamps),
            encoding="utf-8",
        )
        written.append(output_path)

    return written


def render(record: TranscriptRecord, output_format: str, timestamps: bool) -> str:
    if output_format == "txt":
        return render_txt(record.segments, timestamps)
    if output_format == "srt":
        return render_srt(record.segments)
    if output_format == "vtt":
        return render_vtt(record.segments)
    if output_format == "json":
        return json.dumps(asdict(record), ensure_ascii=False, indent=2) + "\n"
    raise ValueError(f"Unsupported output format: {output_format}")


def render_txt(segments: Sequence[SegmentRecord], timestamps: bool) -> str:
    if timestamps:
        lines = [
            f"[{format_timestamp(segment.start, decimal='.')} --> "
            f"{format_timestamp(segment.end, decimal='.')}] {segment.text}"
            for segment in segments
            if segment.text
        ]
    else:
        lines = [segment.text for segment in segments if segment.text]

    return "\n".join(lines).strip() + "\n"


def render_srt(segments: Sequence[SegmentRecord]) -> str:
    blocks = []
    for index, segment in enumerate(non_empty_segments(segments), start=1):
        blocks.append(
            f"{index}\n"
            f"{format_timestamp(segment.start, decimal=',')} --> "
            f"{format_timestamp(segment.end, decimal=',')}\n"
            f"{segment.text}"
        )
    return "\n\n".join(blocks).strip() + "\n"


def render_vtt(segments: Sequence[SegmentRecord]) -> str:
    blocks = ["WEBVTT"]
    for segment in non_empty_segments(segments):
        blocks.append(
            f"{format_timestamp(segment.start, decimal='.')} --> "
            f"{format_timestamp(segment.end, decimal='.')}\n"
            f"{segment.text}"
        )
    return "\n\n".join(blocks).strip() + "\n"


def non_empty_segments(segments: Iterable[SegmentRecord]) -> list[SegmentRecord]:
    return [segment for segment in segments if segment.text]


def format_timestamp(seconds: float, decimal: str) -> str:
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal}{millis:03d}"


def print_status(message: str) -> None:
    print(message, file=sys.stderr)


def main() -> int:
    args = parse_args()
    validate_args(args)

    inputs = find_media_files(args.path, args.recursive)
    if not inputs:
        raise SystemExit(f"処理できるメディアファイルが見つかりません: {args.path}")

    print_status(f"loading model: {args.model}")
    model = load_model(args)

    for index, source in enumerate(inputs, start=1):
        print_status(f"[{index}/{len(inputs)}] transcribing: {source}")
        record = transcribe_file(model, source, args)
        written = write_outputs(record, source, args, total_inputs=len(inputs))

        if args.stdout:
            print(record.plain_text)

        for output_path in written:
            print_status(f"saved: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
