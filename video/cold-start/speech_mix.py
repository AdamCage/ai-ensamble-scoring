"""Assemble narration, word-anchored captions and an original sound bed."""
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import textwrap
import wave

import numpy as np

from speech_router import ROOT, RECORD, chapters, clean_json, read, sha, spoken_lines, write


FPS = 30
RATE = 48000
FRAME = RATE // FPS
LEAD_FRAMES = 22
TAIL_FRAMES = 15
ALIAS = {"roc": "эроуси", "auc": "эйюси", "tdecision": "тидесижн",
         "episteme": "эпистеме", "tabicl": "табайсиэл"}


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-hide_banner", *map(str, args)])


def word_token(text):
    text = "".join(char for char in text.casefold().replace("ё", "е") if char.isalnum())
    return ALIAS.get(text, text)


def recognise(path, secs, ident):
    info = read(RECORD / "asr" / f"{ident}.json")
    source = sha(path.read_bytes())
    raw = RECORD / "transcripts" / f"{ident}.json"
    if (info["request"]["input_audio"]["sha256"] != source
            or info["response_sha256"] != sha(raw.read_bytes())):
        raise ValueError(f"unbound timestamp file {ident}")
    results = []
    previous = 0
    for row in read(raw)["words"]:
        token = word_token(row["word"])
        start, end = float(row["start"]), float(row["end"])
        if not (math.isfinite(start) and math.isfinite(end) and previous <= start <= end <= secs + .30):
            raise ValueError(f"invalid word timestamps {ident}")
        previous = start
        if token and start < min(secs, end):
            results.append((token, start, min(secs, end)))
    return [(text, start, min(end, results[i + 1][1]) if i + 1 < len(results) else end)
            for i, (text, start, end) in enumerate(results)
            if i + 1 == len(results) or start < min(end, results[i + 1][1])]


def align(authored, detected, duration):
    matcher = SequenceMatcher(None, [word_token(w) for w in authored],
                              [w[0] for w in detected], autojunk=False)
    times = [None] * len(authored)
    matched = set()
    for a, b, count in matcher.get_matching_blocks():
        for off in range(count):
            times[a + off] = detected[b + off][1:]
            matched.add(a + off)
    stops = [-1, *sorted(matched), len(authored)]
    for left, right in itertools.pairwise(stops):
        count = right - left - 1
        if count:
            start = times[left][1] if left >= 0 else 0
            end = times[right][0] if right < len(authored) else duration
            # Interpolate only within the neighbouring ASR anchors.
            for step in range(count):
                times[left + 1 + step] = (start + step * (end - start) / count,
                                          start + (step + 1) * (end - start) / count)
    return times, matched


def split_subtitles(words, beat_ends):
    first = 0
    for stop in beat_ends:
        while first < stop:
            end = first + 1
            while end < stop:
                candidate = " ".join(words[first:end + 1])
                if len(candidate) > 74 or len(textwrap.wrap(candidate, 42)) > 2:
                    break
                if re.search(r"[.!?…][»”)]?$", words[end - 1]):
                    break
                end += 1
            yield first, end, "\n".join(textwrap.wrap(" ".join(words[first:end]), 42,
                                                     break_long_words=False, break_on_hyphens=False))
            first = end


def stamp(seconds, vtt=False):
    ms = round(seconds * 1000)
    hours, ms = divmod(ms, 3_600_000)
    mins, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    sep = "." if vtt else ","
    return f"{hours:02}:{mins:02}:{secs:02}{sep}{ms:03}"


def subtitles(cues, duration):
    directory = ROOT / "captions"
    directory.mkdir(exist_ok=True)
    for left, right in itertools.pairwise(cues):
        left["end_sec"] = min(left["end_sec"], right["start_sec"])
    if any(not 0 <= cue["start_sec"] < cue["end_sec"] <= duration for cue in cues):
        raise ValueError("subtitle times are invalid")
    for kind in ("srt", "vtt"):
        is_vtt = kind == "vtt"
        out = ["WEBVTT\n"] if is_vtt else []
        for i, cue in enumerate(cues, 1):
            period = f"{stamp(cue['start_sec'], is_vtt)} --> {stamp(cue['end_sec'], is_vtt)}"
            out.append(("" if is_vtt else f"{i}\n") + period + "\n" + cue["text"] + "\n")
        (directory / f"ru.{kind}").write_text("\n".join(out), encoding="utf-8", newline="\n")
    write(directory / "ru.json", cues)


def source_inputs():
    full = []
    timeline, cues, audit = [], [], []
    frames = 0
    script_hash = sha((ROOT / "script.json").read_bytes())
    if read(RECORD / "production_estimate.json")["script_sha256"] != script_hash:
        raise ValueError("script was changed after the paid compilation")
    for row in chapters():
        ident = row["id"]
        path = ROOT / "audio" / "raw" / f"{ident}.mp3"
        tts = read(RECORD / "tts" / f"{ident}.json")
        expected = "\n\n".join(spoken_lines(row))
        if tts["request"]["input"] != expected or tts["response_sha256"] != sha(path.read_bytes()):
            raise ValueError(f"archived voice for {ident} differs from the paid script")
        data = ffmpeg("-v", "error", "-i", path, "-map", "0:a:0", "-ar", RATE, "-ac", 1,
                      "-f", "f32le", "pipe:1")
        take = np.frombuffer(data, dtype="<f4").copy()
        secs = len(take) / RATE
        start = frames / FPS
        voice_start = (frames + LEAD_FRAMES) / FPS
        voice_frames = math.ceil(len(take) / FRAME)
        tail_frames = TAIL_FRAMES if len(timeline) < 7 else TAIL_FRAMES + 17
        frames += LEAD_FRAMES + voice_frames + tail_frames
        end = frames / FPS
        # Gentle treatment of the two clip edges, with no change to speech timing.
        fade = min(480, len(take) // 2)
        take[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        take[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        padded = np.pad(take, (LEAD_FRAMES * FRAME, (voice_frames + tail_frames) * FRAME - len(take)))
        full.append(padded)
        recognised = recognise(path, secs, ident)
        script = [line.split() for line in row["lines"]]
        words = list(itertools.chain.from_iterable(script))
        times, anchors = align(words, recognised, secs)
        ends = list(itertools.accumulate(map(len, script)))
        beats = []
        for index, (a, b) in enumerate(zip([0, *ends[:-1]], ends)):
            beats.append({"index": index, "text": row["lines"][index],
                          "start_sec": round(voice_start + times[a][0], 6),
                          "end_sec": round(voice_start + times[b - 1][1], 6)})
        for a, b, caption in split_subtitles(words, ends):
            cues.append({"text": caption, "chapter_id": ident,
                         "start_sec": round(voice_start + max(0, times[a][0] - .055), 6),
                         "end_sec": round(voice_start + min(secs, max(times[a][0] + .05, times[b - 1][1] + .10)), 6)})
        timeline.append({"id": ident, "title": row["title"], "start_sec": start, "end_sec": end,
                         "voice_start_sec": voice_start, "voice_end_sec": voice_start + secs,
                         "lines": beats})
        audit.append({"id": ident, "raw_sha256": tts["response_sha256"], "samples": len(take),
                      "duration_sec": secs, "anchor_fraction": len(anchors) / len(words),
                      "unmatched_words": [word for i, word in enumerate(words) if i not in anchors],
                      "first_word_sec": recognised[0][1], "last_word_sec": recognised[-1][2],
                      "needs_review": len(anchors) / len(words) < .80})
    length = frames / FPS
    timing = {"schema_version": 1, "fps": FPS, "duration_sec": length,
              "duration_frames": frames, "chapters": timeline}
    subtitles(cues, length)
    write(RECORD / "alignment.json", {"chapters": audit, "cue_count": len(cues), "script_sha256": script_hash})
    write(ROOT / "timing.json", timing)
    return np.concatenate(full), timing


def place(track, audio, start, gains):
    count = min(len(audio), len(track) - start)
    if count > 0:
        track[start:start + count] += audio[:count, None] * np.asarray(gains, dtype=np.float32)


def bed_voice(track, pitch, when, length, gain, pan, soft=True):
    count = round(length * RATE)
    t = np.arange(count, dtype=np.float32) / RATE
    hz = 440 * 2 ** ((pitch - 69) / 12)
    a = 2 * np.pi * hz * t
    if soft:
        env = np.minimum(t / .9, 1) * np.clip((length - t) / 1.2, 0, 1)
        tone = .74 * np.sin(a) + .19 * np.sin(a * 2.003) + .07 * np.sin(a * 3.001)
        tone *= .88 + .12 * np.sin(2 * np.pi * .32 * t)
    else:
        env = np.minimum(t / .04, 1) * np.exp(-t * 3.1) * np.clip((length - t) / .12, 0, 1)
        tone = .77 * np.sin(a) + .14 * np.sin(a * 2.01) + .09 * np.sin(a * 3.997)
    place(track, (tone * env * gain).astype(np.float32), round(when * RATE),
          (math.sqrt((1 - pan) / 2), math.sqrt((1 + pan) / 2)))


def sound_bed(length, timeline):
    """Seedless original score, slow chamber pads and sparse electric-piano notes."""
    bed = np.zeros((length, 2), dtype=np.float32)
    chord_book = ((45, 52, 59, 64), (41, 48, 55, 60), (48, 55, 62, 67), (43, 50, 57, 62),
                  (50, 57, 64, 69), (46, 53, 60, 65), (53, 60, 67, 72), (48, 55, 62, 67))
    for bar, when in enumerate(np.arange(0, length / RATE, 6.4)):
        chord = chord_book[(bar + (bar // 8) * 2) % len(chord_book)]
        for j, (pitch, gain) in enumerate(zip(chord, (.019, .013, .014, .008))):
            bed_voice(bed, pitch, float(when), 7.3, gain, (-.22, -.08, .17, .31)[j])
        for at, j in ((1.6, 2), (3.8, 3), (5.4, 1)) if bar % 3 else ((2.0, 3),):
            bed_voice(bed, chord[j] + 12, float(when + at), 1.6, .009, (-.30, .25)[j % 2], soft=False)
    duck = np.ones(length, dtype=np.float32)
    for chapter in timeline:
        start = round(chapter["voice_start_sec"] * RATE)
        end = round(chapter["voice_end_sec"] * RATE)
        width = min(round(.30 * RATE), start, length - end)
        duck[start - width:start] = np.linspace(1, .28, width, dtype=np.float32)
        duck[start:end] = .28
        duck[end:end + width] = np.linspace(.28, 1, width, dtype=np.float32)
    bed *= duck[:, None]
    for chapter in timeline[1:]:
        pos = chapter["start_sec"] + .055
        bed_voice(bed, 76, pos, .48, .032, -.25, soft=False)
        bed_voice(bed, 81, pos + .085, .48, .023, .25, soft=False)
    intro = round(.65 * RATE)
    outro = round(1.55 * RATE)
    bed[:intro] *= np.linspace(0, 1, intro, dtype=np.float32)[:, None]
    bed[-outro:] *= np.linspace(1, 0, outro, dtype=np.float32)[:, None]
    return bed


def write_wave(path, audio, mono=False):
    pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as buffer:
        buffer.setparams((1 if mono else 2, 2, RATE, 0, "NONE", "not compressed"))
        buffer.writeframes(pcm.tobytes())


def loudness(path, filt):
    proc = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path),
                           "-af", filt, "-f", "null", "-"],
                          capture_output=True, check=True, encoding="utf-8", errors="replace")
    return json.loads(re.findall(r"\{[^{}]+\}", proc.stderr)[-1])


def finish(voice, timing):
    audio_dir = ROOT / "audio"
    plain = audio_dir / "narration.wav"
    write_wave(plain, voice, mono=True)
    bed = sound_bed(len(voice), timing["chapters"])
    write_wave(audio_dir / "music-and-sfx.wav", bed)
    bed += voice[:, None] * np.float32(.76)
    pre = ROOT / "audio" / "mix-premaster.wav"
    write_wave(pre, bed)
    target = "loudnorm=I=-16:TP=-1.5:LRA=11"
    measured = loudness(pre, target + ":print_format=json")
    adaptive = target + f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}" + (
        f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
        f":offset={measured['target_offset']}:linear=true:print_format=json")
    output = audio_dir / "mix.m4a"
    ffmpeg("-v", "error", "-y", "-i", pre, "-af", adaptive, "-ar", RATE, "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", output)
    encoded = loudness(output, target + ":print_format=json")
    ffmpeg("-v", "error", "-i", output, "-map", "0:a:0", "-f", "null", "-")
    if abs(float(encoded["input_i"]) + 16) > 1 or float(encoded["input_tp"]) > -.9:
        raise ValueError("encoded audio missed loudness/true-peak tolerance")
    ledger = [json.loads(line) for line in (RECORD / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    totals = defaultdict(float)
    for record in ledger:
        totals[record["stage"]] += float(record["catalog_estimate_rub"])
    write(RECORD / "mastering.json", {"duration_sec": timing["duration_sec"], "first_pass": measured,
                                     "encoded": encoded, "catalog_estimate_rub": dict(totals),
                                     "booked_upper_rub": sum(float(r["booked_upper_rub"]) for r in ledger),
                                     "full_decode": "passed",
                                     "files_sha256": {p.relative_to(ROOT).as_posix(): sha(p.read_bytes())
                                                      for p in [output, plain, audio_dir / "music-and-sfx.wav",
                                                                ROOT / "timing.json", ROOT / "captions" / "ru.srt",
                                                                ROOT / "captions" / "ru.vtt"]}})
    print(f"{timing['duration_sec']:.2f} s; {encoded['input_i']} LUFS; {encoded['input_tp']} dBTP", flush=True)


if __name__ == "__main__":
    finish(*source_inputs())
