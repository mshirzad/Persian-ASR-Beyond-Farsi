#!/usr/bin/env python3
"""
Audio Folder Analyzer
---------------------
Scans an audio folder and writes:
  - audio_report.json : detailed per-file metadata and dataset statistics
  - README.md         : human-readable summary and quality checks

Optional dependencies:
  pip install soundfile numpy mutagen

For best format coverage, install FFmpeg and make sure `ffprobe` is on PATH.
Usage:
  python audio_folder_analyzer.py "D:/path/to/audio"
  python audio_folder_analyzer.py "./audios" --recursive
  python audio_folder_analyzer.py "./audios" --output-dir "./reports"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac",
    ".wma", ".aiff", ".aif", ".ape", ".alac", ".webm", ".mp4",
    ".amr", ".caf", ".wv"
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_ffprobe(path: Path) -> dict[str, Any] | None:
    """Read metadata using FFprobe when available."""
    if not shutil.which("ffprobe"):
        return None
    command = [
        "ffprobe", "-v", "error", "-show_format", "-show_streams",
        "-of", "json", str(path)
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=True
        )
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        return None


def analyze_samples(path: Path) -> dict[str, Any]:
    """Compute signal statistics if SoundFile and NumPy can decode the file."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return {"analysis_available": False,
                "note": "Install soundfile and numpy for signal-level analysis."}

    try:
        info = sf.info(str(path))
        # Read in blocks to avoid loading large recordings entirely into memory.
        block_frames = max(1, int(info.samplerate * 10))
        total_frames = 0
        sum_squares = 0.0
        sample_count = 0
        peak = 0.0
        clipped_count = 0
        near_silent_count = 0
        for block in sf.blocks(
            str(path), blocksize=block_frames, dtype="float32",
            always_2d=True
        ):
            if block.size == 0:
                continue
            absolute = np.abs(block)
            total_frames += block.shape[0]
            sum_squares += float(np.sum(np.square(block, dtype=np.float64)))
            sample_count += int(block.size)
            peak = max(peak, float(np.max(absolute)))
            clipped_count += int(np.count_nonzero(absolute >= 0.999))
            near_silent_count += int(np.count_nonzero(absolute <= 1e-4))

        if sample_count == 0:
            return {"analysis_available": True, "decoded_samples": 0}

        rms = math.sqrt(sum_squares / sample_count)
        # dBFS values are relative to full scale; -inf is represented as null.
        rms_dbfs = 20 * math.log10(rms) if rms > 0 else None
        peak_dbfs = 20 * math.log10(peak) if peak > 0 else None
        return {
            "analysis_available": True,
            "decoded_frames": total_frames,
            "decoded_samples": sample_count,
            "peak_amplitude": round(peak, 8),
            "peak_dbfs": round(peak_dbfs, 3) if peak_dbfs is not None else None,
            "rms_amplitude": round(rms, 8),
            "rms_dbfs": round(rms_dbfs, 3) if rms_dbfs is not None else None,
            "clipped_samples": clipped_count,
            "clipped_sample_percent": round(100 * clipped_count / sample_count, 6),
            "near_silent_sample_percent": round(100 * near_silent_count / sample_count, 4),
            "possible_clipping": clipped_count > 0,
            "mostly_silent_signal": (near_silent_count / sample_count) >= 0.95,
        }
    except Exception as exc:
        return {"analysis_available": False, "note": f"Could not decode samples: {exc}"}


def inspect_audio(path: Path, root: Path, do_signal_analysis: bool) -> dict[str, Any]:
    size = path.stat().st_size
    record: dict[str, Any] = {
        "file_name": path.name,
        "relative_path": path.relative_to(root).as_posix(),
        "extension": path.suffix.lower(),
        "file_size_bytes": size,
        "file_size_mb": round(size / (1024 * 1024), 4),
        "sha256": sha256_file(path),
        "duration_seconds": None,
        "sample_rate_hz": None,
        "channels": None,
        "bit_depth": None,
        "bitrate_bps": None,
        "codec": None,
        "container_format": None,
        "metadata_source": None,
        "warnings": [],
    }

    probe = run_ffprobe(path)
    if probe:
        fmt = probe.get("format", {})
        streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        if fmt.get("duration") is not None:
            try:
                record["duration_seconds"] = float(fmt["duration"])
            except (ValueError, TypeError):
                pass
        if fmt.get("bit_rate") is not None:
            try:
                record["bitrate_bps"] = int(fmt["bit_rate"])
            except (ValueError, TypeError):
                pass
        record["container_format"] = fmt.get("format_name")
        if streams:
            stream = streams[0]
            record["codec"] = stream.get("codec_name")
            record["sample_rate_hz"] = int(stream["sample_rate"]) if stream.get("sample_rate") else None
            record["channels"] = stream.get("channels")
            record["bit_depth"] = stream.get("bits_per_sample") or stream.get("bits_per_raw_sample")
            if record["bitrate_bps"] is None and stream.get("bit_rate"):
                try:
                    record["bitrate_bps"] = int(stream["bit_rate"])
                except (ValueError, TypeError):
                    pass
        record["metadata_source"] = "ffprobe"

    # SoundFile fallback / additional reliable properties for supported formats.
    try:
        import soundfile as sf
        info = sf.info(str(path))
        record["duration_seconds"] = record["duration_seconds"] or float(info.duration)
        record["sample_rate_hz"] = record["sample_rate_hz"] or int(info.samplerate)
        record["channels"] = record["channels"] or int(info.channels)
        if record["bit_depth"] is None:
            subtype = str(info.subtype or "")
            if "PCM_16" in subtype:
                record["bit_depth"] = 16
            elif "PCM_24" in subtype:
                record["bit_depth"] = 24
            elif "PCM_32" in subtype or "FLOAT" in subtype:
                record["bit_depth"] = 32
        record["container_format"] = record["container_format"] or info.format
        record["codec"] = record["codec"] or info.subtype
        record["metadata_source"] = record["metadata_source"] or "soundfile"
    except ImportError:
        pass
    except Exception:
        pass

    # WAV standard-library fallback.
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wav:
                frames = wav.getnframes()
                rate = wav.getframerate()
                record["duration_seconds"] = record["duration_seconds"] or (
                    frames / rate if rate else None
                )
                record["sample_rate_hz"] = record["sample_rate_hz"] or rate
                record["channels"] = record["channels"] or wav.getnchannels()
                record["bit_depth"] = record["bit_depth"] or (wav.getsampwidth() * 8)
                record["metadata_source"] = record["metadata_source"] or "python-wave"
        except (wave.Error, OSError):
            record["warnings"].append("WAV header could not be read.")

    # Mutagen can provide metadata for formats FFprobe/SoundFile did not handle.
    try:
        from mutagen import File as MutagenFile
        audio = MutagenFile(str(path))
        if audio is not None and getattr(audio, "info", None):
            info = audio.info
            if record["duration_seconds"] is None and getattr(info, "length", None) is not None:
                record["duration_seconds"] = float(info.length)
            if record["bitrate_bps"] is None and getattr(info, "bitrate", None) is not None:
                record["bitrate_bps"] = int(info.bitrate)
            if record["sample_rate_hz"] is None and getattr(info, "sample_rate", None) is not None:
                record["sample_rate_hz"] = int(info.sample_rate)
            if record["channels"] is None and getattr(info, "channels", None) is not None:
                record["channels"] = int(info.channels)
            record["metadata_source"] = record["metadata_source"] or "mutagen"
    except ImportError:
        pass
    except Exception:
        pass

    duration = record["duration_seconds"]
    if size == 0:
        record["warnings"].append("Empty file (0 bytes).")
    if duration is None:
        record["warnings"].append("Duration could not be determined; install FFmpeg/FFprobe.")
    elif duration <= 0:
        record["warnings"].append("Duration is zero or invalid.")
    elif duration < 0.5:
        record["warnings"].append("Very short clip (< 0.5 seconds).")
    elif duration > 60:
        record["warnings"].append("Long clip (> 60 seconds); check if this is expected.")
    if record["sample_rate_hz"] is not None and record["sample_rate_hz"] < 16000:
        record["warnings"].append("Sample rate below 16 kHz; check ASR requirements.")
    if record["channels"] and record["channels"] > 2:
        record["warnings"].append("More than 2 channels.")
    if do_signal_analysis:
        record["signal_analysis"] = analyze_samples(path)
        signal = record["signal_analysis"]
        if signal.get("possible_clipping"):
            record["warnings"].append("Possible clipping detected in decoded samples.")
        if signal.get("mostly_silent_signal"):
            record["warnings"].append("Signal is mostly near-silent.")
    return record


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "Unknown"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def build_report(root: Path, files: list[Path], output_dir: Path,
                 recursive: bool, signal_analysis: bool) -> tuple[dict[str, Any], str]:
    records = []
    for index, path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] Analyzing: {path.relative_to(root)}")
        try:
            records.append(inspect_audio(path, root, signal_analysis))
        except Exception as exc:
            records.append({
                "file_name": path.name,
                "relative_path": path.relative_to(root).as_posix(),
                "extension": path.suffix.lower(),
                "file_size_bytes": path.stat().st_size if path.exists() else None,
                "error": str(exc),
                "warnings": ["Analysis failed for this file."]
            })

    durations = [r["duration_seconds"] for r in records
                 if isinstance(r.get("duration_seconds"), (int, float))]
    total_duration = sum(durations)
    total_size = sum(r.get("file_size_bytes") or 0 for r in records)
    extension_counts = Counter(r.get("extension", "unknown") for r in records)
    sample_rates = Counter(str(r.get("sample_rate_hz") or "Unknown") for r in records)
    channel_counts = Counter(str(r.get("channels") or "Unknown") for r in records)
    hashes = Counter(r.get("sha256") for r in records if r.get("sha256"))
    duplicate_groups: dict[str, list[str]] = {}
    for r in records:
        h = r.get("sha256")
        if h and hashes[h] > 1:
            duplicate_groups.setdefault(h, []).append(r["relative_path"])

    warning_count = sum(bool(r.get("warnings")) for r in records)
    report = {
        "report_generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_folder": str(root.resolve()),
        "recursive_scan": recursive,
        "signal_analysis_enabled": signal_analysis,
        "file_count": len(records),
        "files_with_unknown_duration": sum(r.get("duration_seconds") is None for r in records),
        "files_with_warnings": warning_count,
        "total_duration_seconds": round(total_duration, 3),
        "total_duration_readable": fmt_duration(total_duration),
        "total_size_bytes": total_size,
        "total_size_mb": round(total_size / (1024 * 1024), 3),
        "average_duration_seconds": round(statistics.mean(durations), 3) if durations else None,
        "median_duration_seconds": round(statistics.median(durations), 3) if durations else None,
        "min_duration_seconds": round(min(durations), 3) if durations else None,
        "max_duration_seconds": round(max(durations), 3) if durations else None,
        "extension_counts": dict(sorted(extension_counts.items())),
        "sample_rate_counts": dict(sorted(sample_rates.items())),
        "channel_counts": dict(sorted(channel_counts.items())),
        "exact_duplicate_file_groups": list(duplicate_groups.values()),
        "files": records,
    }

    json_path = output_dir / "audio_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Audio Dataset Analysis Report", "",
        f"- **Source folder:** `{root.resolve()}`",
        f"- **Report generated (UTC):** {report['report_generated_utc']}",
        f"- **Recursive scan:** {'Yes' if recursive else 'No'}",
        f"- **Signal-level analysis:** {'Enabled' if signal_analysis else 'Disabled'}", "",
        "## Dataset overview", "",
        "| Metric | Value |", "|---|---:|",
        f"| Audio files | {len(records)} |",
        f"| Total duration | {fmt_duration(total_duration)} ({total_duration / 3600:.3f} hours) |",
        f"| Total size | {total_size / (1024 * 1024):.3f} MB |",
        f"| Average clip duration | {statistics.mean(durations):.3f} seconds |" if durations else "| Average clip duration | Unknown |",
        f"| Median clip duration | {statistics.median(durations):.3f} seconds |" if durations else "| Median clip duration | Unknown |",
        f"| Shortest clip | {min(durations):.3f} seconds |" if durations else "| Shortest clip | Unknown |",
        f"| Longest clip | {max(durations):.3f} seconds |" if durations else "| Longest clip | Unknown |",
        f"| Files with warnings | {warning_count} |",
        f"| Files with unknown duration | {report['files_with_unknown_duration']} |", "",
        "## File formats", "",
        "| Extension | Count |", "|---|---:|"
    ]
    lines.extend(f"| `{ext}` | {count} |" for ext, count in sorted(extension_counts.items()))
    lines += ["", "## Sample rates", "", "| Sample rate (Hz) | Files |", "|---:|---:|"]
    lines.extend(f"| {rate} | {count} |" for rate, count in sorted(sample_rates.items()))
    lines += ["", "## Channel counts", "", "| Channels | Files |", "|---:|---:|"]
    lines.extend(f"| {channels} | {count} |" for channels, count in sorted(channel_counts.items()))
    lines += ["", "## Exact duplicate files", ""]
    if duplicate_groups:
        for i, group in enumerate(duplicate_groups.values(), 1):
            lines.append(f"{i}. " + ", ".join(f"`{p}`" for p in group))
    else:
        lines.append("No exact byte-for-byte duplicates were detected.")
    lines += ["", "## Files requiring attention", "",
              "The following files have warnings or could not be analyzed:", ""]
    flagged = [r for r in records if r.get("warnings") or r.get("error")]
    if flagged:
        for r in flagged:
            lines.append(f"- **`{r['relative_path']}`**")
            for warning in r.get("warnings", []):
                lines.append(f"  - {warning}")
            if r.get("error"):
                lines.append(f"  - Error: {r['error']}")
    else:
        lines.append("No warnings were generated by the configured checks.")
    lines += [
        "", "## Per-file inventory", "",
        "| File | Duration | Sample rate | Channels | Size (MB) | Warnings |",
        "|---|---:|---:|---:|---:|---|"
    ]
    for r in records:
        duration = r.get("duration_seconds")
        duration_text = f"{duration:.3f}s" if isinstance(duration, (int, float)) else "Unknown"
        rate = f"{r['sample_rate_hz']}" if r.get("sample_rate_hz") else "Unknown"
        channels = str(r.get("channels") or "Unknown")
        size_mb = (r.get("file_size_bytes") or 0) / (1024 * 1024)
        warnings = "; ".join(r.get("warnings", [])) or "—"
        # Keep the Markdown table readable if filenames contain pipe characters.
        name = r.get("relative_path", r.get("file_name", "unknown")).replace("|", r"\\|")
        warnings = warnings.replace("|", r"\\|")
        lines.append(f"| `{name}` | {duration_text} | {rate} | {channels} | {size_mb:.3f} | {warnings} |")
    lines += [
        "", "## Interpretation notes", "",
        "- SHA-256 identifies exact byte-for-byte duplicates. Re-encoded copies of the same audio may have different hashes.",
        "- Clipping and silence checks are approximate signal-level indicators, not a full audio-quality assessment.",
        "- Bit depth and bitrate depend on the codec/container and may be unavailable.",
        "- Metadata fields that could not be read are reported as `null` in JSON rather than guessed.",
        "- For better format coverage, install FFmpeg and ensure `ffprobe` is available on your system.",
        "- Signal-level analysis for supported formats requires `soundfile` and `numpy`.",
        ""
    ]
    readme = "\n".join(lines)
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return report, readme


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze audio files in a folder and create JSON + Markdown reports."
    )
    parser.add_argument("folder", help="Folder containing audio files")
    parser.add_argument("--recursive", action="store_true",
                        help="Include audio files in all subfolders")
    parser.add_argument("--output-dir", default=None,
                        help="Report output directory (default: <folder>/audio_analysis_reports)")
    parser.add_argument("--no-signal-analysis", action="store_true",
                        help="Skip clipping/silence/peak/RMS analysis")
    args = parser.parse_args()

    root = Path(args.folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        print(f"Error: folder does not exist or is not a directory: {root}", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else root / "audio_analysis_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    iterator = root.rglob("*") if args.recursive else root.iterdir()
    files = sorted(
        p for p in iterator
        if p.is_file()
        and p.suffix.lower() in AUDIO_EXTENSIONS
        and output_dir not in p.parents
    )
    if not files:
        print(f"No supported audio files found in: {root}")
        print("Supported extensions:", ", ".join(sorted(AUDIO_EXTENSIONS)))
        print("If your files use another extension, add it to AUDIO_EXTENSIONS in the script.")
        return 0

    report, _ = build_report(
        root, files, output_dir, args.recursive, not args.no_signal_analysis
    )
    print("\nAnalysis complete.")
    print(f"Audio files: {report['file_count']}")
    print(f"Total duration: {report['total_duration_readable']}")
    print(f"Total size: {report['total_size_mb']:.3f} MB")
    print(f"JSON report: {output_dir / 'audio_report.json'}")
    print(f"README:      {output_dir / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
