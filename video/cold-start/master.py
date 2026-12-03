"""Mux the Russian narration, timed subtitles and named chapters without transcoding."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
SCRATCH = PROJECT.parents[1] / "results" / "cold-start-video"
MASTER = PROJECT / "credit-cold-start.ru.mp4"


def metadata_value(value):
    return "".join(("\\" if char in "\\=;#\n" else "") + char for char in value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silent", type=Path, default=SCRATCH / "silent.mp4")
    parser.add_argument("--output", type=Path, default=MASTER)
    args = parser.parse_args()
    timing = json.loads((PROJECT / "timing.json").read_text(encoding="utf-8"))
    episode = json.loads((PROJECT / "episode.json").read_text(encoding="utf-8"))
    fps = timing["fps"]
    chapters = timing["chapters"]
    frame_count = round(timing["duration_sec"] * fps)
    rows = [";FFMETADATA1", "title=" + metadata_value(episode["title"])]
    for ch in chapters:
        rows.extend(("[CHAPTER]", f"TIMEBASE=1/{fps}",
                     f"START={round(ch['start_sec'] * fps)}",
                     f"END={round(ch['end_sec'] * fps)}",
                     "title=" + metadata_value(ch["title"])))
    audio = PROJECT / "audio" / "mix.m4a"
    subtitles = PROJECT / "captions" / "ru.srt"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp)
        meta = folder / "chapters.txt"
        meta.write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
        output = folder / "film.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(args.silent), "-i", str(audio),
            "-i", str(subtitles), "-f", "ffmetadata", "-i", str(meta),
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
            "-map_metadata", "3", "-map_chapters", "3", "-c:v", "copy", "-c:a", "copy",
            "-c:s", "mov_text", "-metadata:s:a:0", "language=rus",
            "-metadata:s:s:0", "language=rus", "-metadata:s:s:0", "handler_name=Русский",
            "-t", f"{frame_count / fps:.9f}", "-movflags", "+faststart", str(output)
        ], check=True)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-show_format",
            "-of", "json", str(output)
        ]))
        streams = {s["codec_type"]: s for s in probe["streams"]}
        video = streams["video"]
        if (int(video["nb_frames"]) != frame_count
                or (video["width"], video["height"]) != (episode["width"], episode["height"])
                or abs(float(probe["format"]["duration"]) - frame_count / fps) > 0.04
                or streams["audio"]["tags"]["language"] != "rus"
                or streams["subtitle"]["codec_name"] != "mov_text"
                or streams["subtitle"]["tags"]["language"] != "rus"):
            raise ValueError("Master streams deviate from the episode timing or language.")
        actual = probe["chapters"]
        if (len(actual) != len(chapters)
                or any(a["tags"]["title"] != e["title"] or
                       abs(float(a["start_time"]) - e["start_sec"]) > .002
                       for a, e in zip(actual, chapters))):
            raise ValueError("Named chapter markers do not match the editorial timeline.")
        os.replace(output, args.output)
    # Timeline contract consumed by the independent research-video-review checker.
    exported = PROJECT / "renderer" / "src" / "episode.generated.json"
    exported.parent.mkdir(parents=True, exist_ok=True)
    segments = []
    for ch in chapters:
        start = round(ch["start_sec"] * fps)
        segments.append({"id": ch["id"], "from": start,
                         "duration": round(ch["end_sec"] * fps) - start,
                         "lead": round(ch["voice_start_sec"] * fps) - start})
    timeline = {"storyboard": False, "fps": fps, "duration": frame_count, "scenes": segments}
    exported.write_bytes((json.dumps(timeline, indent=2) + "\n").encode("utf-8"))
    print(f"{args.output}: {frame_count} frames, {len(chapters)} chapters")


if __name__ == "__main__":
    main()
