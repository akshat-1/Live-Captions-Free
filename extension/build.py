"""Assemble the browser extensions: dist/firefox and dist/chrome (+ .zip for each).

    python3 extension/build.py

Firefox (also FireDragon / LibreWolf): about:debugging -> This Firefox -> Load Temporary Add-on ->
dist/firefox/manifest.json   (or install the signed .xpi once published).
Chrome: chrome://extensions -> Developer mode -> Load unpacked -> dist/chrome
"""
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = ["captions.js", "popup.html", "popup.css", "popup.js", "daemon.js"] + \
         [f"icon{n}.png" for n in (16, 32, 48, 64, 96, 128)]
TARGETS = {"firefox": ["manifest.json", "background.js"],
           "chrome": ["manifest.json", "background.js", "offscreen.html", "offscreen.js", "pcm-worklet.js"]}


def build() -> None:
    for name, files in TARGETS.items():
        out = HERE / "dist" / name
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for f in SHARED:
            shutil.copy2(HERE / "shared" / f, out / f)
        for f in files:
            shutil.copy2(HERE / name / f, out / f)
        z = HERE / "dist" / f"live-captions-{name}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.iterdir()):
                zf.write(p, p.name)
        print(f"{out}  ({len(list(out.iterdir()))} files)  {z.name}")


if __name__ == "__main__":
    build()
