# Media measurements

Some RFC rules hold of a duration on the real clock, or of a signal's
quality, which no conformance scenario can read: a scenario on the virtual
clock shows what a timed path does once a duration passed, never how long the
work really took. These measurements give those numbers. Each drives mocks
that do no work, or the core's generic stages, never a provider: a vendor's
latency, queue or resampler is its provider's to measure, in its own
repository.

| Kind | RFC unit | What it times | The RFC's figure |
|---|---|---|---|
| `close` | RK-12.10.4-056 | `kit.close()` of a kit holding one piece of work it has to cut: a synchronous `BEFORE_BROADCAST` hook, or a model turn's tool call, that honours its cancellation or ignores it | the grace, plus the turn backend's budget, plus the channels' closes, each on its own budget, plus at most two unwinds of 1 s, which only work that ignores its cut spends |
| `turn` | RK-12.3.12-022 | from a transcript's `ON_TRANSCRIPTION` hook to its message's `BEFORE_BROADCAST` hook, with a turn detector that answers at once (`MockTurnDetector`) and without one | 200 ms at most added on the fast path |
| `taps` | RK-12.3.15-020 | `AudioPipeline.process_inbound` per 20 ms frame, with `PipelineDebugTaps` writing every stage and without | none |
| `resample` | RK-12.3.3-007 | the default resampler (`SincResamplerProvider`, and `LinearResamplerProvider` without NumPy), with the sinc's pure-Python path and `NumpyResamplerProvider`, the default before, frame by frame: THD+N of a 1 kHz tone, the alias a downsampling leaves, the image an upsampling leaves, µs per frame | none; the default's thresholds, decided 2026-11-27: THD+N at most -50 dB, alias at most -40 dB, 50 µs per frame at the median |

roomkit-rs runs the same `close` cases (its `benchmarks/`).

```bash
# Three passes, pinned to one performance core.
taskset -c 2 uv run python -m benchmarks.media close
taskset -c 2 uv run python -m benchmarks.media turn
taskset -c 2 uv run python -m benchmarks.media taps
taskset -c 2 uv run python -m benchmarks.media resample
```

Each run writes `results.json` (the environment, every pass and every sample)
and `summary.md` into a fresh `--output` directory, by default
`benchmark-results/media-<kind>-<time>/`, which git ignores, and exits
non-zero when a figure the RFC gives, or a threshold decided for it, fails. A
pass records the CPU time other processes spent on the measured cores
meanwhile (`/proc/stat`, as `benchmarks/rtp` does), and runs again, twice at
most, when it is above 10 % of a core. Quantiles are nearest rank over the passes' samples.

- `close` gives the kit a 50 ms `close_grace`; the unwinds are the RFC's 1 s.
  The bound adds Python's budgets: the turn backend in the owner's process is
  given one unwind, an agent's close waits for its turns 5 s at most, the
  transport's close waits for nothing. The sum bounds the close's waits: its
  own work between them (releasing the store, closing a channel that waits for
  nothing) is allowed 50 ms on top (decided 2026-11-27). A case passes when its
  slowest close is within the bound so read and, for work that honours its cut,
  spends no unwind.
- `turn`: the detector path's slowest turn bounds what the detector adds,
  which is what passes or fails the 200 ms.
- `taps` writes the taps into a directory under the output, on the disk the
  results go to.
- `resample` measures each signal's output after its first frame: a resampler
  with a kernel delays its output by half the kernel's length (the sinc's,
  1 to 2 ms), over which the tone's onset ramps in, and THD+N and alias are
  figures of the steady state. A pair of the default passes with its THD+N, its
  alias and its median cost per frame within the thresholds; the other
  resamplers are reported, not judged. `tests/test_pipeline_resampler.py`
  holds the default to the same THD+N and alias, through a pipeline's
  contract, on every pair.

## Results

Compare runs from one machine only.

### 2026-11-30, i7-13700KF, Python 3.13.3: `resample`, the rates of the bridge, the mix and a realtime session

Commit afa9e018d with the seven pairs added (RMK-2283), one performance core
(`taskset -c 2`), Linux 7.0, three passes; other load on the core under 2 % of
it in every pass, a load average of 5 on the host. A first run, at a load
average of 23, measured the sinc 1.3 to 1.5 times slower; within the thresholds
too. The bridge, a conference's mix for its speech-to-speech provider and a
realtime session's own conversions build the same default as the pipeline
since RMK-2283; the seven pairs below the first six are the rates they meet.

**`resample`**: pass, every pair of the default within the three thresholds.

| Pair (Hz) | THD+N (dB) | Alias (dB) | Image (dB) | sinc p50 (µs/frame) | sinc p99 | sinc, pure Python, p50 | numpy p50 | linear p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8000 → 16000 | -97.6 | | -97.9 | 14.1 | 83.0 | 285.9 | 10.8 | 67.0 |
| 16000 → 8000 | -99.8 | -77.0 | | 12.7 | 54.7 | 236.5 | 10.6 | 42.5 |
| 24000 → 16000 | -97.6 | -69.1 | | 14.9 | 28.9 | 389.5 | 11.2 | 86.1 |
| 48000 → 16000 | -97.6 | -83.0 | | 15.6 | 47.3 | 652.9 | 12.2 | 105.5 |
| 16000 → 48000 | -93.5 | | -99.9 | 17.2 | 32.4 | 861.6 | 13.3 | 208.1 |
| 44100 → 16000 | -95.8 | -78.2 | | 30.8 | 87.7 | 615.1 | 12.6 | 100.4 |
| 48000 → 8000 | -99.8 | below -300 | | 14.7 | 34.2 | 595.4 | 11.0 | 71.0 |
| 8000 → 48000 | -89.9 | | -90.5 | 14.9 | 29.3 | 843.7 | 13.2 | 196.0 |
| 16000 → 24000 | -93.4 | | -108.2 | 14.9 | 43.5 | 438.6 | 11.4 | 108.0 |
| 8000 → 24000 | -88.9 | | -89.6 | 14.1 | 35.8 | 429.7 | 11.2 | 101.4 |
| 48000 → 24000 | -92.2 | -77.0 | | 16.6 | 44.3 | 711.7 | 13.7 | 142.5 |
| 24000 → 8000 | -99.8 | -83.0 | | 13.4 | 28.6 | 326.3 | 10.6 | 50.7 |
| 24000 → 48000 | -82.4 | | -82.9 | 18.8 | 35.3 | 875.7 | 13.4 | 219.4 |

- 48000 → 8000's alias tone, at 10667 Hz, comes out as exact zeros: the
  kernel is -96.5 dB there, a quarter of a step of a -6 dBFS tone, which
  rounds away.
- `numpy` and `linear` leave THD+N at -14.3 to -28.4 dB, alias at -1.4 to
  -3.8 dB and image at -29.7 to -49.2 dB on these pairs.

### 2026-11-29, i7-13700KF, Python 3.13.3: `resample`, the sinc default

Commit 823b066b5 (RMK-2029), one performance core (`taskset -c 2`), Linux 7.0,
three passes; other load on the core under 2 % of it in every pass, none run
again. The figures are of the settled output (the 2026-11-27 ones were of the
whole output; the linear resamplers' differ by less than 0.1 dB).

**`resample`**: pass, every pair of the default within the three thresholds.

| Pair (Hz) | THD+N (dB) | Alias (dB) | Image (dB) | sinc p50 (µs/frame) | sinc p99 | sinc, pure Python, p50 | numpy p50 | linear p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8000 → 16000 | -97.6 | | -97.9 | 13.8 | 74.8 | 273.3 | 10.4 | 64.8 |
| 16000 → 8000 | -99.8 | -77.0 | | 12.7 | 66.2 | 224.0 | 10.4 | 40.3 |
| 24000 → 16000 | -97.6 | -69.1 | | 14.8 | 32.6 | 366.5 | 11.0 | 79.2 |
| 48000 → 16000 | -97.6 | -83.0 | | 15.5 | 43.4 | 613.2 | 11.8 | 99.8 |
| 16000 → 48000 | -93.5 | | -99.9 | 17.0 | 37.2 | 818.4 | 13.0 | 193.2 |
| 44100 → 16000 | -95.8 | -78.2 | | 30.9 | 79.7 | 582.2 | 12.1 | 97.9 |

- The quality figures are the sinc's, the same on both of its paths (one
  kernel) and in every pass; `numpy` and `linear` measure as on 2026-11-27
  (THD+N -18.6 to -28.4 dB, alias -2.1 to -3.8 dB, image -31.2 and -41.4 dB).
- Without NumPy the default stays `LinearResamplerProvider`: the sinc's
  pure-Python path costs 224 to 818 µs per frame, 4 to 16 times the threshold
  and 3 to 6 times linear interpolation's.
- The cost is a performance core's. On this host's efficiency cores (CPUs 16
  to 23) the review of RMK-2029 measured 42 to 93 µs per mono frame: 16000 →
  48000, 44100 → 16000 and 16000 → 44100 past 50 µs there.

### 2026-11-27, i7-13700KF, Python 3.13.3

Commit b70b004a3, one performance core (`taskset -c 2`), Linux 7.0, three
passes each; other load on the core under 10 % of it in every pass, none run
again. A first run of `taps` and `resample` took twice the time per frame
with no other load counted on the core: its hyperthread sibling (CPU 3), which
the record does not read, was busy. Both were run again; their second run is
the one given.

**`close`**: pass.

| Case | n | p50 (s) | p99 (s) | max (s) | Bound (s) |
|---|---:|---:|---:|---:|---:|
| hook-honours | 60 | 0.050 | 0.053 | 0.053 | 3.05 |
| hook-ignores | 12 | 2.052 | 2.054 | 2.054 | 3.05 |
| tool-honours | 60 | 0.001 | 0.001 | 0.001 | 8.05 |
| tool-ignores | 6 | 7.057 | 7.060 | 7.060 | 8.05 |

Work that honours its cut ends with the grace (a model turn is cut at once),
spending no unwind; a hook that ignores it holds the close for the grace and
the two unwinds; a tool that ignores it, for the grace, two unwinds and the
agent's 5 s close. roomkit-rs, on the same cases (its `benchmarks/`), takes as
long where the work honours its cut, but does not wait for a hook that blocks
its thread (0.052 s), and waits one unwind more for a tool that does
(8.056 s, 6 ms of it the close's own work): each within the bound and the
50 ms of the close's own work. Aligning the two is carded (RMK-2162).

**`turn`**: pass, 2.471 ms at most against 200 ms.

| Case | n | p50 (ms) | p99 (ms) | max (ms) |
|---|---:|---:|---:|---:|
| with the detector | 600 | 0.293 | 1.130 | 2.471 |
| without | 600 | 0.187 | 0.609 | 24.144 |

The detector adds 0.106 ms at the median.

**`taps`**: no figure. Per frame, written on the disk.

| Rate (Hz) | Taps | n | p50 (µs) | p99 (µs) | max (µs) |
|---|---|---:|---:|---:|---:|
| 8000 | every stage | 45000 | 12.0 | 17.6 | 264.6 |
| 8000 | none | 45000 | 1.2 | 1.5 | 22.9 |
| 16000 | every stage | 45000 | 12.1 | 18.4 | 185.5 |
| 16000 | none | 45000 | 1.2 | 1.5 | 38.2 |

The taps add about 11 µs per frame at the median, four stage writes on the
pipeline's path.

**`resample`**: no figure, no threshold. The quality figures are the same for
both resamplers (one algorithm) and in every pass.

| Pair (Hz) | THD+N (dB) | Alias (dB) | Image (dB) | NumPy p50 (µs/frame) | Pure Python p50 (µs/frame) |
|---|---:|---:|---:|---:|---:|
| 8000 → 16000 | -18.6 | | -31.2 | 10.4 | 65.2 |
| 16000 → 8000 | -18.7 | -3.0 | | 10.4 | 40.2 |
| 24000 → 16000 | -28.4 | -3.8 | | 10.9 | 79.4 |
| 48000 → 16000 | -22.4 | -2.1 | | 11.9 | 100.1 |
| 16000 → 48000 | -22.4 | | -41.4 | 12.8 | 197.1 |
| 44100 → 16000 | -22.8 | -2.3 | | 12.1 | 96.5 |

Each 20 ms frame is converted on its own, and nothing is filtered before a
downsampling: a tone above the target's Nyquist frequency comes out 2 to 4 dB
below its input level, as an alias inside the band.
