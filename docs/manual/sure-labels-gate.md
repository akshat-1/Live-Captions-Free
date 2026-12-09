# Sure labels gate — "label a speaker only when sure" (fixed 2026-12-09, before any code or run)

**The user's requirement (2026-12-09):** "Make sure that there is no mislabel. If you are unsure,
then don't label it. Label only when sure." Pass marks chosen by the user the same day:

* **at most 0.5 % wrong labels** among the words that get a speaker label;
* **stop rule:** if meeting that bar leaves more than **25 %** of words without a label on the
  meeting test set, stop and show the trade-off table before going further.

Verdicts come only from this file. Changes after the first run are added as dated amendments at
the end, never edited in place.

## Why (what was seen)

Live session 20261209-004940 (a TV episode, gpu profile). The speaker model (Sortformer) tracks at
most 4 voices per session, numbered SPEAKER_01–04, and remembers them for the whole session. All 4
numbers were in use after 80 s. In a later two-person scene, played twice, one sentence by one
person ("took her care package, candies and magazines and stuff") was split between SPEAKER_01
and SPEAKER_04 both times, and the two people swapped numbers between the plays. Line confidence
in that scene was mostly 0.3–0.7 (0.9–1.0 in the first scene), but one wrong line had 0.92.

Saved ES2004a replays (4 speakers, before any change): a cut-off on *line* confidence alone does
not remove every wrong label — at 0.90, 85 % of words keep a label and 5 of 1,816 are wrong; at
0.95, 65 % keep one and 1 is wrong. Hence two independent checks below.

## Words used here

| Word | Meaning |
|---|---|
| label | the speaker number shown on a caption line (Speaker 1, 2 …) or a name given to it |
| unlabelled | a line or word shown without a speaker (internally `SPEAKER_??` with the flag `unsure`) |
| word share | for one word, the top speaker's share of all speaker activity during the word (0–1) |
| voice fingerprint | a short vector describing what a voice sounds like (the model already used for saved names) |
| label voice | the running average fingerprint of a label, built only from lines that were labelled *sure* |
| wrong rate | wrong labelled words ÷ labelled words (words with exactly one reference speaker; best one-to-one mapping of labels to reference speakers, computed on labelled words) |
| unlabelled share | unlabelled words ÷ scored words (words with exactly one reference speaker) |

## What changes (two switches, each measured alone)

**(a) Word cut-off — `[fusion] sure_share` (0 = off).** A word keeps its speaker only if its word
share is ≥ `sure_share`; otherwise it is unsure. A caption line is split where sure words of one
speaker meet unsure words, so a line is either labelled (all its words sure, one speaker) or
unlabelled. Each committed word carries its word share (`share`) and an `unsure` flag, so every
run can be re-scored at other cut-offs without re-running.

**(b) Voice check — `[fusion] voice_check = on|off`.** For a labelled line with ≥ 1.5 s of clean
speech (no second speaker active), make a voice fingerprint of the line and compare it with every
label voice on the stream. The line stays labelled only if its own label voice is the closest and
the similarity is ≥ `voice_min` and ≥ `voice_margin` ahead of the next label voice; otherwise the
line becomes unlabelled. A label voice needs ≥ 6 s of sure speech before it can confirm anything;
until then lines of that label are judged by (a) alone. This also covers "all four numbers taken":
a new voice that sounds like none of the four fails the check and is left unlabelled instead of
being squeezed into an existing number.

**Showing labels:** a line's label appears only after both checks have decided (no label shown
and then taken away). Unlabelled lines show no speaker pill. Names only attach to labelled lines,
and saved voices learn only from labelled, clean speech.

**Not in this round:** freeing a speaker number for a new voice ("Speaker 5"). Considered later.

## Data

* **AMI tuning half** (settings are chosen here): EN2002a, EN2002b, ES2004a, ES2004b, IS1009a,
  IS1009b, TS3003a, TS3003b.
* **AMI test half** (one run with the chosen settings, no re-tuning): EN2002c, EN2002d, ES2004c,
  ES2004d, IS1009c, IS1009d, TS3003c, TS3003d. (The same people appear in both halves of a series;
  no setting is tied to a voice.)
* **More-than-4-voices test ("relay"),** built by `scripts/make_relay.py` (deterministic): minutes
  10–20 of one meeting followed by minutes 10–20 of a meeting of another series, so 4 new voices
  arrive after 4 others have used all speaker numbers. Reference turns keep distinct speaker ids.
  Tuning relays: EN2002a→IS1009a, ES2004a→TS3003a. Test relays: EN2002c→IS1009c, ES2004c→TS3003c.
  With 4 numbers for 8 people, at most 4 people can be labelled correctly; everyone else must be
  left unlabelled to stay under the bar.
* **ES2004a in real time** (existing gate 2 clip + silence) and **Gate 4a** (naming).

All AMI and relay runs: max-speed replay, same profile, same branch, empty temporary voice store.

## Run order

1. **Baseline:** current code, both switches off, on all sets (wrong rate, unlabelled share = 0).
2. **Tuning** (tuning half + tuning relays only): (a) alone over `sure_share` ∈ {0.6, 0.7, 0.8,
   0.85, 0.9, 0.95} (re-scored from one run's per-word shares); (b) alone; (a)+(b). Pick the
   combination with the **lowest unlabelled share whose wrong rate is ≤ 0.4 %** on both the tuning
   half and the tuning relays (0.1 pt below the bar to leave room for the test half).
3. **Test:** the chosen setting, once, on the test half, test relays, ES2004a real time, Gate 4a.

## Pass marks (test runs)

| Check | Pass |
|---|---|
| AMI test half: wrong rate (word-weighted over 8 meetings) | ≤ 0.5 % |
| AMI test half: unlabelled share | ≤ 25 % — else **stop** and show the trade-off table |
| Test relays: wrong rate | ≤ 0.5 % |
| Test relays: unlabelled share | reported |
| ES2004a real time: wrong rate | ≤ 0.5 % |
| ES2004a real time: speaker-labelled line p95 (after word ends) | ≤ 1.8 s (unchanged gate 2 bar) |
| ES2004a real time: silence + music words, engine lag p95 | 0 words, < 300 ms (unchanged) |
| Gate 4a | 0 wrong names, 0 strangers named |
| Full test suite | green |

If no setting reaches ≤ 0.4 % on the tuning sets, or any test check fails: stop and report the
trade-off table (per setting: wrong rate and unlabelled share on each set, label latency p95,
wrong names). The bar is not moved and the test half is not used for tuning.

## Reports (committed)

`reports/sure/summary.json` + `summary.md`: every run with wrong rate, unlabelled share, words,
per meeting and per set, plus the setting chosen and why. Raw event logs stay uncommitted.

## Amendment 1 (2026-12-09, before any run)

Details the text above left open, fixed before the first run:

* **Profile `gpu`** (speech model and diarizer on the GPU: the setup the live problem was seen
  on) for every AMI, relay and ES2004a run, including the baseline.
* **Relays:** "minutes 10–20" means 10 minutes from minute 10, or the last 10 minutes when a
  meeting is shorter than 20 minutes (IS1009a is 14 min: minutes 4–14). Built by
  `scripts/make_relay.py`; each relay has 8 distinct reference speakers.
* **Runner:** `scripts/sure_gate.py`. Offline re-scoring at a cut-off works per word (a word whose
  recorded share is below the cut-off counts as unlabelled); it is used only to pick candidate
  cut-offs. The chosen setting is then run for real on the tuning sets before the test run, and
  must reach ≤ 0.4 % there too. Words of lines changed by a later relabel count as unlabelled in
  the offline re-scoring (their recorded share belongs to the old speaker).
* The scorer reproduces the published ES2004a gpu result (18 wrong of 1,816 words = 0.991 %).
