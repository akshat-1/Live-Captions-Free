#!/bin/bash
# Run on the LOGIN node (compute nodes have no internet). Downloads only — no installs, no compute.
set -euo pipefail
ROOT="$HOME/scratch"
PYB="$HOME/miniforge3/envs/venv_gpu/bin/python"     # only used to run `pip download`
W="$ROOT/lcf_wheels"; M="$ROOT/lcf_models"; D="$ROOT/lcf_data"; T="$ROOT/lcf_tools"
mkdir -p "$W" "$M" "$D" "$T"

"$PYB" -m pip download -q -d "$W" --only-binary=:all: --platform manylinux2014_x86_64 \
  --python-version 3.11 --implementation cp \
  "numpy==1.26.4" "onnxruntime==1.16.3" "sherpa-onnx==2.0.3" "sherpa-onnx-core==2.0.3" \
  "pydantic>=2.7" "rich>=13" "soundfile>=0.12" pytest setuptools wheel

if [[ ! -x "$T/ffmpeg" ]]; then
  curl -sfL -o "$T/ffmpeg.tar.xz" https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
  tar xJf "$T/ffmpeg.tar.xz" -C "$T" && mv "$T"/ffmpeg-*-static/ffmpeg "$T/ffmpeg" && rm -rf "$T"/ffmpeg-*-static "$T/ffmpeg.tar.xz"
fi

FAILED=()
get() {   # get URL DEST — retries, never aborts the whole script
  [[ -s "$2" ]] && return 0
  mkdir -p "$(dirname "$2")"
  if curl -sfL --retry 5 --retry-delay 5 --connect-timeout 30 --max-time 900 -o "$2.part" "$1"; then mv "$2.part" "$2"
  else rm -f "$2.part"; FAILED+=("$2"); fi
}
HF=https://huggingface.co
N=$HF/csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25/resolve/main
for f in encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt test_wavs/0.wav; do get "$N/$f" "$M/nemotron-160ms-int8/$f"; done
get "$HF/cgus/diar_streaming_sortformer_4spk-v2.1-onnx/resolve/main/diar_streaming_sortformer_4spk-v2.1.onnx" "$M/sortformer/diar_streaming_sortformer_4spk-v2.1.onnx"
get https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx "$M/silero/silero_vad.onnx"

for m in IS1009a IS1009b IS1009c IS1009d ES2004a ES2004b ES2004c ES2004d TS3003a TS3003b TS3003c TS3003d EN2002a EN2002b EN2002c EN2002d; do
  get "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$m.Mix-Headset.wav" "$D/$m.wav"
  get "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/rttms/test/$m.rttm" "$D/$m.rttm"
done
echo "failed downloads: ${#FAILED[@]} ${FAILED[*]:-}"
ls "$W" | wc -l; du -sh "$W" "$M" "$D" "$T"; md5sum "$M"/*/*.onnx "$D/ES2004a.wav" || true
echo FETCH_DONE
