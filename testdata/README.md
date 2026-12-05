# Test audio (not committed — download / generate with the commands below)

| File | What it tests | How to get it |
|---|---|---|
| `ES2004a.Mix-Headset.wav` (17.5 min, 4 speakers) | speaker accuracy, latency | `curl -L -o testdata/ES2004a.Mix-Headset.wav https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2004a/audio/ES2004a.Mix-Headset.wav` |
| `ES2004a.rttm` (committed) | answer key: who spoke when | from [pyannote/AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup) `only_words/rttms/test/ES2004a.rttm` |
| `silence_music.wav` (3 min quiet noise + 3 min synthetic music) | no made-up words | see command below |
| `pauses_es2004a.wav` (11.6 min: 10 min of ES2004a + 18 pauses of 2–8 s) | speech resuming after pauses (G2b diarizer gating) | `python scripts/make_pause_clip.py` (needs ES2004a; deterministic, writes the `.rttm` / `.json` committed here) |

```bash
ffmpeg -y -f lavfi -t 180 -i "anoisesrc=color=pink:amplitude=0.002:sample_rate=16000" \
 -f lavfi -t 180 -i "aevalsrc='0.18*sin(2*PI*(220+110*floor(mod(t,8)/2))*t)*exp(-3*mod(t,0.5))+0.12*sin(2*PI*330*t)*(0.6+0.4*sin(2*PI*0.25*t))+0.1*sin(2*PI*440*t+3*sin(2*PI*2*t))+0.08*sin(2*PI*55*t)*exp(-6*mod(t,0.25))':s=16000" \
 -filter_complex "[0][1]concat=n=2:v=0:a=1,aformat=sample_rates=16000:channel_layouts=mono" testdata/silence_music.wav
```

Note: the music half is synthetic. For a stronger hallucination test, replace it with a real
instrumental track (`--silence your_track.wav`).
