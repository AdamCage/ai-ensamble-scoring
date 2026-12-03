"""Render a timed, silent 1080p editorial video or inspect narration-aligned stills."""

import argparse
import bisect
import json
import subprocess
from pathlib import Path

from PIL import Image

from graphics import BASE, H, W, draw_frame


def load_timing(path):
    data=json.loads(path.read_text(encoding="utf-8-sig"))
    fps=data["fps"]
    chapters=data["chapters"]
    if [int(c["id"][:2]) for c in chapters] != list(range(1,9)):
        raise ValueError("Expected the eight editorial chapters in order")
    positions=[round(c["start_sec"]*fps) for c in chapters]
    ends=[round(c["end_sec"]*fps) for c in chapters]
    if positions[0] != 0 or positions[1:] != ends[:-1] or ends[-1] != round(data["duration_sec"]*fps):
        raise ValueError("Non-contiguous frame ranges in timing")
    return fps, chapters, positions, ends


def previews(chapters, destination):
    destination.mkdir(parents=True,exist_ok=True)
    contact=Image.new("RGB",(1920,1080),"#101722")
    for i,ch in enumerate(chapters):
        samples=[line["start_sec"]+.7 for line in ch.get("lines",[])]
        samples.append(ch["start_sec"]+.91*(ch["end_sec"]-ch["start_sec"]))
        for j,sec in enumerate(samples):
            image=draw_frame(ch,min(ch["end_sec"]-.033,sec))
            image.save(destination / f"{ch['id']}-{j+1}.jpg",quality=91,subsampling=0)
        contact.paste(image.resize((480,270),Image.Resampling.LANCZOS),((i%4)*480,(i//4)*270+270))
    contact.crop((0,270,1920,810)).save(destination/"contact.jpg",quality=92)


def render(fps,chapters,positions,ends,output,encoder):
    output.parent.mkdir(parents=True,exist_ok=True)
    incomplete=output.with_suffix(".partial.mp4")
    ffmpeg=["ffmpeg","-y","-hide_banner","-loglevel","error","-f","rawvideo","-pixel_format","rgb24",
            "-video_size",f"{W}x{H}","-framerate",str(fps),"-i","pipe:0","-an","-pix_fmt","yuv420p",
            "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709"]
    opts=(
        ["-c:v","h264_nvenc","-preset","p5","-tune","hq","-rc","vbr","-cq","17","-b:v","0"]
        if encoder=="h264_nvenc" else ["-c:v","libx264","-preset","veryfast","-crf","17"]
    )
    with subprocess.Popen(ffmpeg+opts+["-movflags","+faststart",str(incomplete)],stdin=subprocess.PIPE) as proc:
        try:
            for i in range(ends[-1]):
                idx=bisect.bisect_right(positions,i)-1
                if i==positions[idx] or i%1200==0:
                    print(f"{i}/{ends[-1]}  {chapters[idx]['id']}",flush=True)
                proc.stdin.write(draw_frame(chapters[idx],i/fps).tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg exited with status {proc.returncode}")
    probe=subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(incomplete)])
    streams=json.loads(probe)["streams"]
    if (len(streams)!=1 or streams[0]["codec_type"]!="video"
        or int(streams[0]["nb_frames"])!=ends[-1]
        or (streams[0]["width"],streams[0]["height"])!=(W,H)):
        raise ValueError("Encoded frame count or geometry does not match the master timing")
    incomplete.replace(output)
    print(f"{output} ({ends[-1]} frames at {fps} fps)",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preview","render"])
    parser.add_argument("--timing",type=Path,default=BASE/"timing.json")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--encoder",choices=["h264_nvenc","libx264"],default="libx264")
    args=parser.parse_args()
    fps,chapters,positions,ends=load_timing(args.timing)
    result=BASE.parents[1]/"results/cold-start-video"
    if args.action=="preview":
        previews(chapters,args.output or result/"preview")
    else:
        render(fps,chapters,positions,ends,args.output or result/"silent.mp4",args.encoder)


if __name__ == "__main__":
    main()
