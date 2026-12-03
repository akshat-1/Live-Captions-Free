"""Scripted feature tour for recording a demo (Linux, KDE Wayland).

  python scripts/demo.py            # builds the demo video, starts a demo daemon + caption bar, plays it
  python scripts/demo.py --build    # only build the video

Start your screen recorder (Spectacle: Meta+Shift+R, or "Record screen"), then run this. It:
  1. makes demo.mp4 from a 4-person AMI meeting excerpt (CC BY 4.0, testdata/ES2004a.Mix-Headset.wav)
     plus German and Spanish LibriVox readings (public domain, downloaded once), with the step
     being shown written at the top;
  2. starts a separate lcf-daemon (its own sessions DB in scratch/demo: your saved voices and
     transcripts are not touched; German and Spanish preloaded so switching is instant) and the
     caption bar;
  3. plays the video in mpv, and at fixed points: attaches mpv, names two speakers, opens the
     transcript panel, changes text size, switches language to German, Spanish and back;
  4. exports the transcript to Markdown and stops everything.
Actions a user would click are sent through the daemon's control API (the same one lcf-ctl uses).
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lcf import platform  # noqa: E402

OUT = ROOT / "scratch" / "demo"
AMI = ROOT / "testdata" / "ES2004a.Mix-Headset.wav"
# LibriVox readings (public domain): (url, start s, length s)
CLIPS = {
    "de": ("https://archive.org/download/sammlung_deutscher_gedichte_018_1506_librivox/"
           "deutschegedichte018_04_schlesischeweber_fm_64kb.mp3", 8.3, 13.4),   # Heine, Die schlesischen Weber
    "es": ("https://archive.org/download/fabulas_esopo_01_librivox/fabula_01_012_esopo_64kb.mp3",
           16.2, 10.6),                                                         # Esopo, La zorra y las uvas
}
FONT = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
W, H = 1280, 720
AMI_START, AMI_LEN = 245.0, 70.0

# (start, end, text) — narration drawn at the top of the video
CARDS = [
    (0, 4, "Live Captions Free  —  real-time captions, who said what, fully offline"),
    (4, 20, "Captioning one app (mpv): a 4-person meeting  ·  other apps and system sounds are ignored"),
    (20, 34, "Grey = live words (~1 s)  ·  then the line gets its speaker label"),
    (34, 46, "You give the names: click Speaker 1’s label, type “Alex”"),
    (46, 56, "Then “Sam” for Speaker 2  ·  their voices are recognised in later sessions"),
    (56, 66, "Searchable transcript of the whole session"),
    (66, 74, "Text size"),
    (74, 91.6, "Switch to Deutsch (preloaded: instant)  ·  Heine, Die schlesischen Weber"),
    (91.6, 106.8, "Español  ·  Esopo, La zorra y las uvas"),
    (106.8, 120, "Export Markdown / SRT / WebVTT  ·  github.com/akshat-1/Live-Captions-Free"),
]
# (video time, action)
ACTIONS = [
    (1.0, "attach"),
    (36.0, "name1"),
    (47.5, "name2"),
    (57.0, "transcript"),
    (64.5, "transcript"),
    (67.0, "bigger"),
    (71.5, "smaller"),
    (74.0, "de"),
    (91.7, "es"),
    (106.9, "en"),
]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def build() -> Path:
    """demo.mp4: silence 4 s | meeting 70 s | 4 s (language model loads) | German | 4.5 s | Spanish | 4 s."""
    OUT.mkdir(parents=True, exist_ok=True)
    if not AMI.exists():
        raise SystemExit(f"missing {AMI} (see testdata/README.md)")
    clip = {}
    for lang, (url, _, _) in CLIPS.items():
        clip[lang] = OUT / "clips" / url.rsplit("/", 1)[1]
        if not clip[lang].exists():
            clip[lang].parent.mkdir(parents=True, exist_ok=True)
            print("downloading", url)
            run(["curl", "-fsSL", "-o", str(clip[lang]), url])
    audio = OUT / "demo.wav"
    sil = lambda d: ["-f", "lavfi", "-t", str(d), "-i", "anullsrc=r=16000:cl=mono"]  # noqa: E731
    run(["ffmpeg", "-y", *sil(4.0), "-ss", str(AMI_START), "-t", str(AMI_LEN), "-i", str(AMI),
         *sil(4.0), "-ss", str(CLIPS["de"][1]), "-t", str(CLIPS["de"][2]), "-i", str(clip["de"]),
         *sil(4.5), "-ss", str(CLIPS["es"][1]), "-t", str(CLIPS["es"][2]), "-i", str(clip["es"]), *sil(4.0),
         "-filter_complex",
         "[1]aformat=channel_layouts=mono,loudnorm=I=-20:TP=-2,aresample=16000[m];"
         "[3]aformat=channel_layouts=mono,loudnorm=I=-20:TP=-2,aresample=16000[d];"
         "[5]aformat=channel_layouts=mono,loudnorm=I=-20:TP=-2,aresample=16000[e];"
         "[0][m][2][d][4][e][6]concat=n=7:v=0:a=1[a]",
         "-map", "[a]", str(audio)])
    total = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                           "-of", "csv=p=0", str(audio)]).strip())
    # end the last card at the end of the audio
    cards = [(a, min(b, total) if i < len(CARDS) - 1 else total) for i, (a, b, _) in enumerate(CARDS)]
    draw = []
    for (a, b), (_, _, text) in zip(cards, CARDS):
        t = text.replace(":", r"\:").replace("'", "’")
        draw.append(f"drawtext=fontfile={FONT}:text='{t}':fontsize=30:fontcolor=white:x=(w-tw)/2:y=48:"
                    f"box=1:boxcolor=0x1f6feb@0.85:boxborderw=18:enable='between(t,{a},{b})'")
    vf = (f"[0:a]showspectrum=s={W}x300:slide=scroll:mode=combined:color=cool:scale=log:fscale=lin:legend=0,fps=30,format=rgba[wv];"
          f"color=c=0x0d1117:s={W}x{H}:r=30[bg];[bg][wv]overlay=0:200:shortest=1,"
          f"drawtext=fontfile={FONT}:text='AMI Meeting Corpus ES2004a (CC BY 4.0)  ·  "
          f"LibriVox (public domain)':fontsize=18:fontcolor=0x8b949e:x=24:y=h-36," + ",".join(draw) + "[v]")
    video = OUT / "demo.mp4"
    run(["ffmpeg", "-y", "-i", str(audio), "-filter_complex", vf, "-map", "[v]", "-map", "0:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-shortest", str(video)])
    print(f"built {video} ({total:.0f} s)")
    return video


class Mpv:
    def __init__(self, video: Path) -> None:
        self.sock = OUT / "mpv.sock"
        self.sock.unlink(missing_ok=True)
        self.p = subprocess.Popen(["mpv", "--no-terminal", "--pause", "--ontop", f"--input-ipc-server={self.sock}",
                                   f"--geometry={W}x{H}", "--autofit=1280x720", "--keep-open=no",
                                   "--title=Team meeting — mpv", str(video)])
        for _ in range(100):
            if self.sock.exists():
                break
            time.sleep(0.1)
        self.s = socket.socket(socket.AF_UNIX)
        self.s.connect(str(self.sock))
        self.f = self.s.makefile("r")

    def cmd(self, *args):
        self.s.sendall((json.dumps({"command": list(args)}) + "\n").encode())
        while True:
            m = json.loads(self.f.readline())
            if "event" not in m:
                return m.get("data")

    def time(self) -> float | None:
        try:
            return self.cmd("get_property", "time-pos")
        except (OSError, ValueError):
            return None


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--build", action="store_true", help="only build the video")
    a.add_argument("--cpu", action="store_true")
    args = a.parse_args()
    video = build()
    if args.build:
        return

    from lcf.cli.ctl import call
    from lcf.server import discover
    if discover.read():
        raise SystemExit("an lcf-daemon is already running; stop it first (the demo starts its own)")
    bin_ = Path(sys.executable).parent
    conf = OUT / "demo.toml"
    db = OUT / "demo-sessions.db"
    db.unlink(missing_ok=True)
    # German and Spanish are preloaded at start ([runtime] preload_languages), so the switches are instant
    conf.write_text(f'[server]\nsessions_db = "{db}"\n\n[runtime]\npreload_languages = ["de", "es"]\n')
    procs = []
    try:
        d = subprocess.Popen([str(bin_ / "lcf-daemon"), "--config", str(conf), "--lang", "en",
                              *(["--cpu"] if args.cpu else [])],
                             stdout=open(OUT / "daemon.log", "w"), stderr=subprocess.STDOUT)
        procs.append(d)
        port = None
        for _ in range(240):
            port = discover.read()
            if port or d.poll() is not None:
                break
            time.sleep(0.5)
        if not port:
            raise SystemExit("daemon did not start; see " + str(OUT / "daemon.log"))
        print("daemon on port", port)
        procs.append(subprocess.Popen([str(bin_ / "lcf-overlay")], stdout=open(OUT / "overlay.log", "w"),
                                      stderr=subprocess.STDOUT))
        time.sleep(3)
        mpv = Mpv(video)
        procs.append(mpv.p)
        time.sleep(2)
        mpv.cmd("set_property", "pause", False)
        named: list[str] = []

        def speakers_by_recency() -> list[str]:
            lines = call(port, {"op": "transcript", "limit": 60})
            seen = []
            for ln in reversed(lines):
                if ln["speaker"].startswith("SPEAKER_") and ln["speaker"] not in seen:
                    seen.append(ln["speaker"])
            return seen

        todo = list(ACTIONS)
        while todo and mpv.p.poll() is None:
            t = mpv.time()
            if t is None or t < todo[0][0]:
                time.sleep(0.05)
                continue
            _, act = todo.pop(0)
            try:
                if act == "attach":
                    r = call(port, {"op": "attach", "kind": "app", "target": "mpv"})
                elif act in ("name1", "name2"):
                    cand = [s for s in speakers_by_recency() if s not in named]
                    if not cand:
                        print("no unnamed speaker yet"); continue
                    named.append(cand[0])
                    r = call(port, {"op": "name_speaker", "speaker": cand[0],
                                    "name": "Alex" if act == "name1" else "Sam"})
                elif act in ("transcript", "bigger", "smaller"):
                    r = call(port, {"op": "ui", "action": act})
                else:
                    r = call(port, {"op": "set_language", "code": act}, timeout=60)
                print(f"{t:6.1f} s  {act}: {r}")
            except SystemExit as e:
                print(f"{t:6.1f} s  {act} failed: {e}")
        mpv.p.wait(timeout=60)
        md = OUT / "demo-transcript.md"
        r = call(port, {"op": "export", "format": "md", "session": "current"})
        md.write_text(r["text"])
        print("transcript:", md)
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    if not shutil.which("mpv"):
        raise SystemExit("needs mpv")
    main()
