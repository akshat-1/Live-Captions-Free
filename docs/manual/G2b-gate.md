# G2b gate — round 2 (fixed 2026-12-05, committed before any round-2 code or run)

Round 1 (below) ended with the battery test: on battery `auto-cpufreq` caps this i5-13420H at
~2.1 GHz with turbo off, the CPU diarizer falls behind, and nearly every word got a guessed
speaker (pin-spin 97.9 %, pin-nospin 98.5 % guessed; pin-nospin also lost 2,764 blocks).
Round 2 adds a safeguard and makes pinning + spinning depend on the power source.
Verdicts are computed only from this file. Changes after the first round-2 run are added as
dated amendments, never edited in place.

## What ships (two independent switches, two commits)

**(a) Safeguard** — `[diar] safeguard = on` (default), active on every real-time source,
independent of `[fusion] adaptive_wait` (which stays available, default off, like pause gating).

* Backlog = newest audio received − end of speaker evidence (frames or skipped spans), sampled
  every 1 s.
* **Warning:** when the backlog is above `max_wait` in at least 20 of the last 25 samples and
  rising over them (least-squares slope > 0), or at any skip-ahead; at most once per 5 min.
  The notice offers a one-click switch to the GPU for speaker labels (the `gpu` profile).
* **Skip-ahead:** when the backlog passes `[diar] max_backlog_s` (default 10 s), the diarizer jumps
  to the newest audio (keeps the last 1 s), through the existing cut mapping
  (`diar_segments` / `diar_to_ring`) and a `diar_skip` coverage event. The diarizer is not reset.
* Words overlapping a skipped span get the explicit unknown label `SPEAKER_??` (flag `unknown`),
  never a guess. While the backlog is above `max_wait`, fusion does not guess at `max_wait`; it
  waits until `max_backlog_s + 2 s` (by then real frames or a skip have arrived).
* The diarizer never causes a lost block: it reads at most 1 s at a time, so the skip check runs
  long before the 30 s ring buffer could overrun.
* After any skip-ahead the speaker identifier withdraws all names on that stream (automatic and
  user-given) and assigns a saved name again only when a fingerprint made from speech *after* the
  skip matches at full confidence (similarity ≥ `early_threshold` 0.50 and `margin` 0.05 ahead of
  the next voice — the strict first-decision bar).

**(b) Pinning + spinning on AC only** — `[diar] pin_cores = auto`, `allow_spinning = auto`:
diarizer pinned to one thread per performance core and ONNX Runtime spinning on when the laptop is
on mains power (or the power source is unknown); not pinned and spinning off on battery. Checked
every 2 s; on a change the diarizer's ONNX session is rebuilt in the background and swapped in
between two steps (its speaker state lives outside the session, so labels continue).

## Per-word flags (every report)
Every committed word carries `t0`, `t1`, `speaker`, `guessed` (speaker guessed at `max_wait` when it
was first shown) and `unknown` (in a skipped span). Every report lists them (`words` in the JSON).

## AC gate (per run; ES2004a in real time + 3 min noise + 3 min music, `gpu-lite`)

Primary:

| check | pass |
|---|---|
| speaker-labelled line p95 (after word end) | ≤ 2.5 s |
| diarizer backlog p95 | ≤ 2.5 s |
| backlog trend: least-squares slope over the whole run | ≤ 1 ms/s (no upward trend) |
| words with a guessed speaker | < 1.0 % |
| word → speaker accuracy | ≥ 99.0 % |

Also hard: 0 lost blocks, engine lag p95 < 300 ms, 0 words on noise + music.
Reported only: diarizer step p50 / p95 and step p95 / step length, unknown %, warnings, names,
caption WER, temperature, P-core clock, package energy (intel-rapl) and mean package power.
A configuration passes only if **every** run of it passes, with at least 2 runs.

## Battery gate (per run; ES2004a in real time, no noise/music, unplugged)

| check | pass |
|---|---|
| lost blocks | 0 |
| first warning | ≤ 30 s after the backlog first exceeds `max_wait` (2.5 s); none needed if it never does |
| backlog max | ≤ `max_backlog_s` + 2 s = 12 s |
| word → speaker accuracy on labelled words (not `SPEAKER_??`) | ≥ 97.0 % |
| words with a guessed speaker | ≤ 1.0 % |
| unknown % (`SPEAKER_??`) | reported |
| wrong names / strangers named | 0 / 0 |
| caption WER | ≤ mean WER of the round-2 AC `pin-spin` runs + 0.5 pt |
| plug-in run: backlog after the charger is connected | < 2.5 s within 60 s of plug-in |

* **Names:** each ES2004a run (battery and AC) uses a voice store enrolled from the first 600 s of
  ES2004b (max speed, each diarizer label named after its majority reference speaker, as in
  Gate 4a) **except FEE013** (the person with the most speech in ES2004a), who is the stranger.
  Wrong name = a label named as someone who is not its majority reference speaker in that run, at
  any time. Stranger named = any name on a label whose majority speaker is FEE013.
* **Caption WER:** committed words of the meeting part against the AMI manual word transcript of
  ES2004a (`ami_public_manual_1.6.2`, all four speakers merged by start time, punctuation tokens
  dropped), lower case, punctuation stripped (`lcf.bench.wer.simple_norm`), one sequence per run.
* Battery runs start at the charge given below and abort below 20 %.

## Runs, in order

Battery (each must be started by unplugging; the script waits):
1. `batt-turbo-off`: auto-cpufreq default on battery (turbo off), start ≥ 90 %.
2. `batt-turbo-on`: `sudo auto-cpufreq --turbo always` before, `--turbo auto` after; start ≥ 60 %.
3. `batt-plugin`: turbo default; the charger is plugged in at minute 10 (time read from the
   power-supply state, not assumed); start ≥ 45 %.

AC (2 min cooldown before each):
4. `pin-spin-r2-1`, `baseline-r2-1`, `pin-nospin-r2-1`, `pin-spin-r2-2`, `baseline-r2-2`,
   `pin-nospin-r2-2`, `pin-spin-r2-3` (pin-spin ×3 interleaved with baseline ×2; pin-nospin ×2 for
   the energy comparison). `baseline` = not pinned, spinning on (round-1 definition), safeguard on.
5. `pin-spin-60min`: ES2004c + the first 21.1 min of ES2004d (60 min, same four people), AC gate
   without the noise/music check.
6. Spin vs no-spin energy: package energy (intel-rapl) per run and per audio minute, pin-spin vs
   pin-nospin runs of step 4.
7. Pause clip under the shipped default (gating off): post-pause accuracy ≥ `pauses-ungated` − 1.0 pt,
   speaker changes after pauses not in the reference ≤ `pauses-ungated`, first word after every
   pause retained (Amendment 1 rule).
8. AMI subset (IS1009a, IS1009c, ES2004b, TS3003a), max speed, `baseline` vs shipped default:
   word-weighted ≥ baseline − 0.3 pt, every meeting ≥ its baseline − 1.0 pt, guessed ≤ 0.1 %.
9. If clean: the full 16 AMI meetings (reported against 93.7 %).
10. Gate 4a under the shipped default: 0 wrong names, 0 strangers named.

Recorded every second in every run: CPU package temperature, mean P-core clock, throttle events,
other processes' CPU, power source; battery energy (battery runs); package energy (AC runs).

**Not cited:** the round-1 17 % spin-vs-no-spin battery energy figure (it compares a run that
dropped 2,764 blocks with one that did not).

**Stop rule (unchanged):** if a change pushes accuracy below its threshold, fails the AMI-subset
clean criteria or the pause-clip checks, or produces a wrong name, stop and report the trade-off
table instead of shipping.

## Amendment 2 (2026-12-05, while writing the code, before any round-2 run)

The warning rule above ("above `max_wait` in 20 of the last 25 samples **and rising**") would never
warn on a backlog that stays flat above `max_wait`, which the battery rule requires to warn.
New rule: above `max_wait` in at least 20 of the last 25 samples (fewer samples at the start of a
feed count as not above), **unless clearly recovering** (least-squares slope over those samples
< −50 ms/s); or at any skip-ahead. Brief slips under 20 s still never warn.

## Amendment 3 (2026-12-05, before any measured round-2 run)

Found with an enrolment attempt and a 90 s smoke run (deleted, not a measurement):
1. **Enrolment:** in the first 600 s of ES2004b no diarizer label has FEE016 or MEO015 as its
   majority speaker, so only MEE014 got enrolled. The voice store is now enrolled from the **whole**
   ES2004b (39 min). Result (`reports/g2b/voices-r2.json`): MEO015 and FEE016 enrolled with voices;
   MEE014 named but without a voice (its label had no clean solo speech), so it cannot be
   recognised; FEE013 left out (stranger). The name checks are unchanged.
2. **Safeguard reads one diarizer step (0.48 s) at a time, not 1 s:** with 1 s reads at 2× slower
   than real time the backlog overshot to 13.4 s (> limit + 2 s) between two skip checks.
3. **While behind, fusion's last-resort guess comes at `max_backlog_s` + 5 s** (was + 2 s), so a
   skip-ahead always arrives first; the smoke run guessed 18 % of words at + 2 s.
4. **Caption WER** uses only the part of the reference the run heard (only matters for a
   shortened run).

## Amendment 4 (2026-12-05, after `batt-turbo-off` stopped the protocol; before any code change)

`batt-turbo-off` (first measured round-2 run) failed: guessed 4.7 % (a safeguard bug: the no-guess
hold was released as soon as the backlog fell after a skip-ahead, and words from just before the
cut, already waiting ~11 s, were guessed at once), and 1 wrong name / stranger named (after a
skip-ahead FEE013 matched FEE016's saved voice at 0.537 > 0.50 with margin; shown ~8 s). Unpinned on
battery the diarizer step was 781 ms p50 (pinned, round 1: 489–541 ms). The run is kept and
reported; the changes below apply from the next run on.

**Guessing hold (any configuration).** The hold starts when the backlog exceeds `max_wait` or at any
skip-ahead. While it holds, no word is guessed. It is released only when all of these hold:
backlog ≤ 0.8 × `max_wait`; no waiting word has passed `max_wait`; every word that started before
the end of the last cut has been committed (with real diarizer coverage or as `SPEAKER_??`); and
coverage has reached past the last cut and up to `now − max_wait` (the fusion horizon). Words
overlapping a cut are `SPEAKER_??`. Backstop for a diarizer that stops altogether: a word still
waiting `max_backlog_s` + 30 s is committed as `SPEAKER_??` (never as a guess).

**Pinning:** the diarizer and its ONNX Runtime workers are pinned to the performance cores on AC
and on battery. Spinning: on AC only.

**degraded_diarization** (per stream), entered at the first skip-ahead. While degraded:
no automatic saved-name assignment (including restoring a user-given name); names are removed from
captions committed from the cut on, and earlier captions keep the names they were shown with
(names now carry `valid_from`: UIs, transcript and exports resolve a line's name by its start
time); `SPEAKER_??` where speaker evidence is missing; a name is never carried over through a
diarizer label reused across a cut; guessing is off; a notice says speaker labels are limited and
offers plugging in or switching to the GPU (one click).

**Leaving degraded_diarization** — the stream: no skip-ahead for ≥ 60 s and the backlog below 2.5 s
continuously for ≥ 30 s. Then a label gets a saved name again only when, counted from the last
skip-ahead: ≥ 10 s of clean voiced speech of that label; ≥ 2 fingerprints from separate pieces of
that speech each have the same enrolled person as best match, each with similarity ≥
`early_threshold` (0.50) and ≥ `margin` (0.05) ahead of the runner-up; and the label's combined
fingerprint passes the same bar. Saved voices are not updated while degraded.

**Tests before any hardware run (deterministic):** a word ending just before a cut, a word spanning
a cut, a word just after a cut, cuts every 20 s, recovery once the simulated diarizer is real-time
again. Every word gets real evidence or `SPEAKER_??`; guessed, wrong names, strangers named all 0.

**Battery gate (per run, unchanged):** lost blocks 0; first warning ≤ 30 s after the backlog first
exceeds `max_wait`; backlog max ≤ 12 s; labelled-word accuracy ≥ 97 %; guessed ≤ 1 %; wrong names 0;
strangers named 0; unknown % reported. Caption WER reported (and compared with AC when AC runs
exist). `batt-plugin` also: backlog < 2.5 s within 60 s of plug-in.

**Order:** `batt-turbo-off`, `batt-turbo-on`, `batt-plugin` (battery → AC recovery). Stop at once on
any wrong name, stranger named, lost block or guessed-speaker failure (and, as before, on accuracy
or pause-clip failures). The AC runs start only after all three battery runs pass.

## Amendment 5 (2026-12-05, after `batt-plugin` stopped the protocol; before any code change)

`batt-plugin` stopped on labelled-word accuracy 94.64 % (< 97 %). After the plug-in the diarizer used
one label for both MEO015 and MEE014 (61 / 51 words after the last skip-ahead); accuracy was 100 %
before 150 s and 720–790 s, 96 % on battery, 90 % after 790 s. The run also showed a name the
epoch-majority check missed: `SPEAKER_04` was named MEO015 at 996.8 s and every single-speaker word
it carried afterwards was MEE014's (7 words). The charger was also in for the first 153 s, so the run
was not a clean battery start. All three reports are kept.

**Names are judged word by word.** For each name shown on a label, the words shown under it are
that label's words from the moment the name appears until it is withdrawn or replaced (words with
one reference speaker only; `SPEAKER_??` excluded). A shown name is **wrong** if another person has
≥ 3 words under it, or the named person is not the majority of them. A **stranger** is named if
FEE013 has ≥ 3 words under any name. Names with no single-speaker word under them are listed and
counted as "unverified" (not wrong). Earlier reports are re-scored with this rule.

**Names while shown (code).** On a stream that has skipped ahead at least once, every new fingerprint
of a named label (automatic names) is checked against the named voice at the full bar
(`early_threshold`, `margin` ahead of the runner-up). At the first miss the name is withdrawn from
the following lines and the label goes back to the recovery rule of amendment 4.

**Cut-replay experiment (before more battery runs).** ES2004a replayed at full speed on the CPU
diarizer with skip-aheads forced at fixed audio positions; the identifier is told the diarizer has
recovered 60 s of audio after the last cut (the replay has no wall clock). Cut patterns: the three
round-2 battery runs' own cut times (`batt-turbo-off`, `batt-turbo-on`, `batt-plugin`). Candidates:

| candidate | change |
|---|---|
| `as-is` | 1 s kept after a cut (current) |
| `keep5` | 5 s kept after a cut (cut end moved back 4 s) |
| `reset` | the diarizer's state (speaker cache, FIFO) cleared when it recovers; treated as a cut for names |
| `backlog20` | `max_backlog_s` = 20: a synthetic pattern from the measured battery speed (0.78×), cuts about every 86 s skipping 19 s, instead of about every 41 s skipping 9 s (a 10 s pattern of the same speed is run as its baseline) |

Reported per run: labelled-word accuracy (global label mapping, as the gate), accuracy after the last
cut, unknown %, wrong names / strangers / unverified names (word-by-word rule). First `as-is` on the
`batt-plugin` pattern must reproduce the mixed label (labelled accuracy < 97 %); if it does not, that
is reported and the experiment says nothing about the fix. A candidate is accepted only if on **every**
pattern: labelled accuracy ≥ 97 %, 0 wrong names, 0 strangers named. Among accepted candidates the
one with the lowest unknown % wins. If none is accepted: stop and report the table.

Then the three battery runs are repeated with the chosen candidate (charger out at the start of
`batt-plugin`), with the same gate and stop rule; then the AC runs as planned.

**Result (2026-12-06).** A bug in the replay was found and fixed first (`99de2da`): at the end of the
file the rest of the audio was fed in one piece and later cuts were never applied (turbo-off: 20 of
28). With the fix the replay reproduces the live runs (turbo-off 99.18 % vs 99.03 % live, unknown
25.8 % vs 25.8 %). No candidate was accepted: every candidate failed `batt-plugin` (as-is 81.38 %,
keep5 82.60 %, reset 88.65 %). backlog20 passed only its synthetic pattern, which has no recovery
period and so does not contain the failure. Two failure modes were seen. (1) During the cuts,
on `batt-plugin` only, MEO015 and MEE014 share labels (about 15 % of their words, live and replay).
(2) After recovery the diarizer runs continuously on a state built across many cuts and merges
people, differently live (2 people) and in the replay (4 people). The `reset` run also had about
450 words with `SPEAKER_??` not marked unknown. That was an experiment-hook bug: `fs.recover()` was
called from the diarizer thread, before the queued skip event reached fusion. Table:
`reports/g2b/cut-replay.md`.

## Amendment 6 (2026-12-06, user's choice "option 2"; before any code change)

**Change (default for live feeds whenever the safeguard is on).**
1. **Reset at every skip-ahead.** The diarizer finishes its current frame and flushes, so every
   frame before the cut is emitted. Then its state (speaker cache, FIFO) is cleared and it starts
   again after the cut.
2. **Reset again at recovery**, when degraded_diarization ends. The reset is done on the diarizer
   thread and does not put fusion back into degraded mode.
3. **Fresh label numbers after every reset.** The diarizer's speakers are shifted past every label
   used before: SPEAKER_05–08 after the first reset, SPEAKER_09–12 after the second, and so on. A
   label is never reused for audio after a reset, so it can't join two people across a cut. Names
   already follow the amendment-4 rules: every label after a skip is strict. The ring-overrun
   restart also moves to fresh labels.
4. **5 s kept after a cut** (`keep5`) instead of 1 s, so the fresh diarizer starts with some speech.

**Experiment (replay, before any battery run).** As in amendment 5, plus synthetic patterns that
follow the live dynamics for the kept length. `syn10` keeps 1 s and `syn10k5` keeps 5 s; with 5 s
kept, cuts come more often. This matters because keep5 on a battery run's own cut times keeps the
same cut starts and so understates how often live cuts would come.

| candidate | change |
|---|---|
| `as-is` | current (kept as the baseline, no reset) |
| `opt2` | items 1–4 |

Patterns:
- `batt-plugin`, `batt-turbo-off` and `batt-turbo-on`, with cut ends moved back 4 s for `opt2`;
- `syn10` for `as-is`;
- `syn10k5` for `opt2`.

Reported per run, as in amendment 5:
- labelled-word accuracy (global label mapping);
- accuracy after the last cut;
- unknown %;
- names judged word by word;
- additionally, the number of distinct labels shown.

**Acceptance:** `opt2` passes on **every** pattern: labelled accuracy ≥ 97 %, 0 wrong names, 0
strangers named, 0 guessed. If it fails: stop and report the table. If it passes: the three battery
runs are repeated live (charger out at the start of `batt-plugin`, plug in at minute 10) with the
battery gate of amendment 4 and the stop rule. Then the AC runs.

**Known cost, reported, not gated:** on battery, labels renumber after every cut (about every
25–40 s), so "Speaker 5" and "Speaker 9" may be the same person. This is shown in the README.

## Amendment 7 (2026-12-06, after the first `opt2` replays; before rerunning)

**What the first `opt2` replays showed.** Implementation `c95f4aa`. Two problems, neither an
`opt2` result:

1. **The gate's accuracy cannot score renumbered labels.** It uses the best one-to-one mapping of
   labels to people. With 49–89 labels on 4 people it gave 10–28 %. The per-label majority mapping
   is the other extreme: too lenient, because a label with 3 words is always pure.
2. **Max-speed replay artifact.** After the last cut (or a recovery) the diarizer read all of the
   buffered audio in one piece, up to 274 s, and emitted every frame together. Fusion's speaker
   timeline keeps 120 s, so frames for the earlier part were pruned before their words were labelled.
   Those words then inherited the running speaker (or became `SPEAKER_??` not marked unknown, in the
   amendment-5 `reset` run). This also affects the as-is `batt-plugin` "after last cut" number
   (65 %). It cannot happen live (one step per read), but it can happen in any max-speed replay
   where the diarizer is more than 120 s behind.

**Changes.**
- **Metric.** Labelled-word accuracy uses the best one-to-one mapping **within each block of 4
  labels** (one block per diarizer restart: SPEAKER_01–04, 05–08, …). With no restart this equals
  the gate's metric. This applies to the cut replays and to the battery gate (amendment 4's
  ≥ 97 %). The plain mapping and the per-label majority mapping are reported beside it.
- **Engine.** When not live, the diarizer reads at most 10 s per piece, so frames reach fusion in
  order with their words.

**Rerun.** All cut-replay rows that ran after the last cut or a recovery are rerun with the fixed
engine:
- `as-is` and `opt2` on `batt-plugin`, `batt-turbo-off` and `batt-turbo-on`;
- `syn10` (`as-is`) and `syn10k5` (`opt2`).

The amendment-5 rows (`keep5`, `reset`, `syn20`) are kept as they are, marked as run before this fix.

**Acceptance:** unchanged from amendment 6, with the block metric. `opt2` must reach ≥ 97 % on
every pattern, with 0 wrong names, 0 strangers and 0 guessed. Otherwise stop and report.

**Result (`4affee1`).** `opt2` failed: block accuracy 98.11 % (`batt-plugin`), 95.19 %
(`batt-turbo-off`), 97.78 % (`batt-turbo-on`), 95.80 % (`syn10k5`). It had 0 wrong names,
strangers and guessed words. `opt2` hit the stop rule and is not pursued. The bar is not moved, and
the voice-match threshold is not lowered. The `as-is` rows with the fixed engine: 98.42 / 99.18 /
99.31 / 99.21 %.

## Amendment 8 (2026-12-06, after the amendment-7 replays; before any `keep5` rerun)

**Candidate `keep5`, which becomes the engine default now:**
- no diarizer restart at a skip-ahead (labels keep their numbers);
- 5 s kept at each skip-ahead, capped at `max_backlog // 2`;
- one restart, with fresh labels, when `degraded_diarization` ends (recovery).

It is committed before the rerun. If it fails, the default goes back to `as-is` (1 s kept, no
restart) and we ship that.

**Why it is worth a rerun.** Amendment 6 replaced `keep5` because of the 82.6 % `batt-plugin` row.
That row came from the replay's reading problem (amendment 7). The pre-fix `keep5` turbo rows were
99.14 % and 99.41 %.

**Replays.** `keep5` on `batt-plugin`, `batt-turbo-off`, `batt-turbo-on` (each run's cut times
moved 4 s earlier at the far end, as in amendment 5) and on `syn10k5`. Engine `715b811` reading,
plus this default.

**Pre-registered conditions. `keep5` ships only if every one holds; otherwise we ship `as-is`:**
1. **Block accuracy ≥ 97 %** on all four patterns.
2. **No more than 1.0 pp below `as-is`.** The bars are fixed numbers taken from the `as-is` rows at
   `4affee1`, on the block metric. They are not re-derived from any new `as-is` run and not
   revisited after the results. A result exactly on the bar passes.

   | pattern | `as-is` at `4affee1` | `keep5` must reach |
   |---|---|---|
   | `batt-plugin` | 98.42 % | ≥ 97.42 % |
   | `batt-turbo-off` | 99.18 % | ≥ 98.18 % |
   | `batt-turbo-on` | 99.31 % | ≥ 98.31 % |
   | `syn10` (`as-is`) vs `syn10k5` (`keep5`) | 99.21 % | ≥ 98.21 % |
3. **Unlabelled share at least 5 pp lower than `as-is`** on the three battery patterns:
   - `batt-plugin` ≤ 7.681 % (`as-is` 12.681 %);
   - `batt-turbo-off` ≤ 20.831 % (`as-is` 25.831 %);
   - `batt-turbo-on` ≤ 23.03 % (`as-is` 28.03 %).
4. **0 wrong names, 0 strangers named, 0 guessed words** on every pattern.
5. **Hard name check.** No automatic saved name is emitted between the first skip-ahead and a clean
   recovery (or the end of the file if there is no recovery). A name event (`SpeakerNames` with
   at least one name) is placed at the audio position when it is emitted: the end of the latest
   committed word before it, in file seconds. In a max-speed replay `t_emit` is the wall clock, so
   it cannot be used. The window is [first cut start, recovery). One such name fails `keep5`. On the
   amendment-7 rows this gives 0 everywhere. As a control, opening the window to the end of the file
   on `batt-plugin` `as-is` finds the post-recovery names (788 s onward).

**Reported per pattern:**
- block accuracy;
- the global one-to-one accuracy (the gate's original metric; close to the block number for
  `keep5`, since labels stay at about 4 per block and only `batt-plugin` has a recovery block);
- unknown %;
- labels shown;
- wrong names, strangers and guessed words;
- names emitted in limited labels mode.

**After a pass:** stop and hand back for the three live battery runs (`batt-turbo-off`,
`batt-turbo-on`, `batt-plugin`), with the stop rule active. Any wrong name, stranger, lost block
or guessed word halts them.

**Known limit.** The fixed replay does not reproduce the live `batt-plugin` confusion
(MEO015/MEE014). Live scored 94.6 % with 1 wrong name; the `as-is` replay scores 98.42 % with the
same 12.681 % unlabelled. The live battery runs remain the real gate for that case.

**Replay result (`15e55f9`).** `keep5` passed every condition. Block accuracy:
- 99.17 % on `batt-plugin`;
- 99.14 % on `batt-turbo-off`;
- 99.41 % on `batt-turbo-on`;
- 99.02 % on `syn10k5`.

Unlabelled share fell to 6.65 / 16.19 / 15.30 % on the three battery patterns. There were 0 wrong
names, strangers or guessed words, and 0 names in limited labels mode. On `batt-plugin` the global
one-to-one figure is 62.01 %: the recovery restart starts a second label block for the last
~270 s.

**Live result, `batt-turbo-off-a8` (`keep5` default, battery, turbo off, start 100 %).**
- 98.50 % labelled accuracy (as-is live: 99.03 %);
- 25.64 % unlabelled (as-is live: 25.83 %);
- 52 skip-aheads, 234 s skipped (as-is live: 28 skip-aheads, 238 s);
- 0 wrong names, 0 strangers, 0 guessed words, 0 lost blocks, 0 names in limited labels mode;
- caption WER 23.82 % (the same as as-is).

The stop rule did not trigger. The unlabelled gain the replay predicted did not appear live. The
total audio skipped is set by how far the CPU falls short. Keeping 5 s only makes the cuts smaller
and more frequent. The battery-pattern replays could not show this, because they reused the as-is
cut times. The synthetic `syn10k5` pattern models the extra cuts, and it did predict this (45 cuts,
21.5 % unlabelled).

The scorer crashed after the run on the new list-shaped `cut-replay.json` (fixed in `9405b88`). The
in-memory part of the report was lost: step timings, temperatures and battery energy. The figures
above were scored from the saved event log (`reports/g2b/batt-turbo-off-a8-partial.json`).

**Close-out (2026-12-06, the user's decision).** The two remaining live runs (`batt-turbo-on`,
`batt-plugin`) were skipped, and `keep5` ships as the default as it stands. Recorded limits:
- live, `keep5` gave no unlabelled gain over as-is (amendment 8, condition 3, holds in the replay
  only);
- the live `batt-plugin` confusion (MEO015/MEE014, 94.6 % with 1 wrong name under as-is) was not
  re-tested under `keep5`;
- `batt-turbo-on` has no live run under `keep5`.

---

# Round 1 (2026-12-05, superseded for the battery and AC rules above; kept as written)

## G2b gate — definition (fixed before the option-A runs, 2026-12-05)

Option A: ship **diarizer pinned to the performance cores, ONNX Runtime spinning on** (`pin-spin`).
Pause gating and the adaptive wait / watchdog stay available, default off.
This file was written before any option-A run; verdicts are computed from it only.

## What changed in the definition (and why)

1. **Diarizer step check is relative to the step length.** Pass if
   `p95(step time) / step length < 0.833` (= 0.40 s for the default 0.48 s step).
   The old "< 0.40 s" was wrong for any other step length (the 0.96 s experiment).
2. **A configuration passes only if every run of it passes, with at least 2 runs.**
   One run is reported as "single-run result", never as pass. Run-to-run spread on this laptop
   is large (P-core clock 2.3–4.0 GHz between runs; one 90 s slowdown in `all-2`).
3. **Runs are not excluded.** A run with an outside slowdown or throttling counts. Its conditions
   (temperature, clock, throttle events, other processes' CPU, power source, battery energy) are
   recorded each second, so the cause can be shown, not to drop the run.
4. **First word after a pause** is checked over *every* pause of the pause clip, against the
   reference: for each pause, the first reference speech onset after it. Retained = a committed
   word starting within ±0.5 s of that onset, with a speaker label (not `SPEAKER_??`), not guessed.
   (Before, only pauses where the ungated run had a word in a 2 s window were checked: 12 of 18.)

Unchanged thresholds (per run): guessed words < 1.0 %, word → speaker accuracy ≥ 99.0 %,
speaker-labelled line p95 ≤ 2.5 s, engine lag p95 < 300 ms, 0 lost blocks, 0 words on noise and
music, 0 words overlapping skipped pauses. Pause clip: post-pause accuracy ≥ ungated − 1.0 pt;
speaker changes after pauses not in the reference ≤ ungated. AMI subset "clean": word-weighted ≥
baseline − 0.3 pt, every meeting ≥ its baseline − 1.0 pt, guessed ≤ 0.1 %. Gate 4a: 0 wrong names,
0 strangers named.

## Heat test (AC)

`pin-spin-2` (after the usual 2 min cooldown), then `pin-spin-hot-1`, `-hot-2`, `-hot-3` back to
back with **no cooldown**: 4 full ES2004a runs, about 72 min of continuous load, heat-soaked.
Pass: every one of the 4 runs passes the per-run gate. Recorded: per-second temperature, P-core
clock, package throttle events.

## Battery test (unplugged, started at ≥ 90 % charge)

`pin-spin-batt` then `pin-nospin-batt`, full ES2004a each, cooldown 2 min. Battery energy used per
run is read from `/sys/class/power_supply/BAT0/energy_now`. A run aborts below 20 % charge.

* Pass: `pin-spin-batt` passes the per-run gate.
* Decision rule, fixed now: if spinning uses **more than 10 %** more battery energy per run than
  no spinning, spinning is turned on **only on AC power** (`allow_spinning = "auto"` = on when
  plugged in, off on battery) — and then `pin-nospin-batt` must pass the gate too; if it does
  not, I stop and report the trade-off instead of shipping.

## Ship only if all of these pass

1. `pin-spin` passes in every run: the existing `pin-spin` run, `pin-spin-2`, the 3 hot runs.
2. Battery test as above.
3. Pause clip under `pin-spin` (no gating): post-pause accuracy ≥ `pauses-ungated` − 1.0 pt,
   speaker changes not in the reference ≤ `pauses-ungated`, first word after every pause retained.
4. AMI subset (IS1009a, IS1009c, ES2004b, TS3003a): `pin-spin` clean against `baseline`.
5. Gate 4a under `pin-spin`: 0 wrong names, 0 strangers named.

Then the full 16 AMI meetings under `pin-spin` (reported against 93.7 %), and the
diarizer-only / OpenVINO experiments (reported, no defaults).

## Amendment 1 (2026-12-05, before any option-A run)

Item 4's ±0.5 s window was wrong. Checked on the two existing pause-clip runs (both ungated and
gated miss the *same* 6 of 18 pauses): the speech model's word start times trail the reference
onsets by 0.6–0.85 s, and 2 reference onsets (66.6 s, 651.1 s) contain no transcribable word.
New rule: window = [reference onset − 0.5 s, onset + 2.0 s]. A pause counts if the ungated
baseline run (`pauses-ungated`) has a committed word in its window; it is retained if the tested run
has a committed word in that window, with a speaker label, not guessed. Pauses where even the
baseline has no word are listed, not counted.
