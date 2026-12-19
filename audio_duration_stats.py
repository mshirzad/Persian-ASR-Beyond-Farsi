import json
from pathlib import Path
import statistics
from mutagen import File

DATA_DIR = Path("./")
OUTPUT_MD = DATA_DIR / "dataset_stats.md"
OUTPUT_JSON = DATA_DIR / "dataset_stats.json"

LANGUAGES = [
    "persian-dari",
    "persian-farsi",
    "persian-herati",
    "persian-hazaragi",
]

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg",
    ".opus", ".m4a", ".aac", ".wma",
    ".aiff", ".aif", ".mp4", ".webm",
}


def get_duration(path: Path):
    try:
        audio = File(path)
        if audio is not None and audio.info is not None:
            duration = float(audio.info.length)
            if duration > 0:
                return duration
    except Exception as exc:
        print(f"Could not read {path}: {exc}")

    return None


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes)}m {secs:.2f}s"


def compute_stats(durations: list[float]) -> dict | None:
    if not durations:
        return None

    total_sec = sum(durations)
    avg_sec = statistics.mean(durations)
    min_sec = min(durations)
    max_sec = max(durations)

    return {
        "readable_files": len(durations),
        "average_seconds": round(avg_sec, 4),
        "minimum_seconds": round(min_sec, 4),
        "maximum_seconds": round(max_sec, 4),
        "total_seconds": round(total_sec, 4),
        "total_hours": round(total_sec / 3600, 4),
        "average_formatted": format_duration(avg_sec),
        "minimum_formatted": format_duration(min_sec),
        "maximum_formatted": format_duration(max_sec),
        "total_formatted": format_duration(total_sec),
    }


def main():
    all_durations: list[float] = []
    total_files = 0
    failed_files = 0
    per_language_stats: dict[str, dict] = {}

    for language in LANGUAGES:
        audio_dir = DATA_DIR / language / "audios"

        if not audio_dir.is_dir():
            print(f"Missing folder: {audio_dir}")
            per_language_stats[language] = {
                "missing_folder": True,
                "readable_files": 0,
                "stats": None,
            }
            continue

        durations: list[float] = []

        for path in audio_dir.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue

            duration = get_duration(path)
            if duration is None:
                failed_files += 1
                continue

            durations.append(duration)

        total_files += len(durations)
        all_durations.extend(durations)

        lang_summary = compute_stats(durations)
        per_language_stats[language] = {
            "missing_folder": False,
            "readable_files": len(durations),
            "stats": lang_summary,
        }

        print(f"\n{language}")
        print(f"Readable audio files: {len(durations)}")
        if lang_summary:
            print(f"Average: {lang_summary['average_formatted']}")
            print(f"Minimum: {lang_summary['minimum_formatted']}")
            print(f"Maximum: {lang_summary['maximum_formatted']}")
            print(f"Total:   {lang_summary['total_formatted']}")

    overall_summary = compute_stats(all_durations)

    print("\n" + "=" * 45)
    print("OVERALL STATISTICS — ALL LANGUAGES")
    print("=" * 45)
    print(f"Total readable audio files: {total_files}")
    print(f"Files that failed to read:  {failed_files}")

    if overall_summary:
        print(f"Average duration:          {overall_summary['average_formatted']}")
        print(f"Minimum duration:          {overall_summary['minimum_formatted']}")
        print(f"Maximum duration:          {overall_summary['maximum_formatted']}")
        print(f"Combined duration:         {overall_summary['total_formatted']}")
        print(f"Combined duration in hours:{overall_summary['total_hours']:.2f}")
    else:
        print("No readable audio files found.")

    results_payload = {
        "overall": {
            "total_readable_files": total_files,
            "failed_files": failed_files,
            "stats": overall_summary,
        },
        "languages": per_language_stats,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# Dataset Statistics",
        "",
        "## Overall Statistics",
        "",
        f"- **Total readable audio files:** {total_files}",
        f"- **Files that failed to read:** {failed_files}",
    ]

    if overall_summary:
        md_lines.extend([
            f"- **Average duration:** {overall_summary['average_formatted']}",
            f"- **Minimum duration:** {overall_summary['minimum_formatted']}",
            f"- **Maximum duration:** {overall_summary['maximum_formatted']}",
            f"- **Combined duration:** {overall_summary['total_formatted']}",
            f"- **Combined duration (hours):** {overall_summary['total_hours']:.2f}",
        ])
    else:
        md_lines.append("- No readable audio files found.")

    md_lines.extend([
        "",
        "## Per-Language Breakdown",
        "",
        "| Language | Readable Files | Average | Minimum | Maximum | Total | Total (Hours) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for language, info in per_language_stats.items():
        stats = info["stats"]
        if info["missing_folder"]:
            md_lines.append(f"| {language} | 0 (missing folder) | - | - | - | - | - |")
        elif stats:
            md_lines.append(
                f"| {language} | {stats['readable_files']} | "
                f"{stats['average_formatted']} | {stats['minimum_formatted']} | "
                f"{stats['maximum_formatted']} | {stats['total_formatted']} | "
                f"{stats['total_hours']:.2f} |"
            )
        else:
            md_lines.append(f"| {language} | 0 | - | - | - | - | - |")

    OUTPUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved Markdown report to: {OUTPUT_MD}")
    print(f"Saved JSON report to:     {OUTPUT_JSON}")


if __name__ == "__main__":
    main()