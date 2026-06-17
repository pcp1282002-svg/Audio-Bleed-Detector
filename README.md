# Audio Bleed Detection with BPR

This detector finds audio bleed between separate speaker WAV tracks using the approach we tested:

1. Compute short-window RMS level for every isolated speaker track.
2. Learn each track's own primary speaker level from dominant frames.
3. Detect possible bleed when a target track is much weaker than its own primary level.
4. Confirm the likely leaked speaker by checking that another track is louder at the same timestamp and waveform-correlated.

It does not use a fixed absolute volume threshold. The main metric is relative level.

## Files

- `bpr_bleed_detector.py` - detector CLI and importable Python code.
- `requirements.txt` - Python dependencies.

Generated reports are JSON files such as `arabic13_bpr_report.json`, `italian10_bpr_report.json`, and `japanese13_bpr_report.json`.

## Setup

```bash
pip install -r requirements.txt
```

## Run

Use 2 to 8 isolated speaker tracks. Do not include the mixed conversation track in the command.

```bash
python3 bpr_bleed_detector.py \
  --track speaker1=/path/to/speaker1.wav \
  --track speaker2=/path/to/speaker2.wav \
  --track speaker3=/path/to/speaker3.wav \
  --output report.json \
  --summary
```

For a 4-speaker recording:

```bash
python3 bpr_bleed_detector.py \
  --track fayez="/Users/prajwalpatil/Documents/Arabic 13/fayez.m@turing.com.wav" \
  --track mohamed="/Users/prajwalpatil/Documents/Arabic 13/mohamed.o@turing.com.wav" \
  --track nervana="/Users/prajwalpatil/Documents/Arabic 13/nervana.n@turing.com.wav" \
  --track shrouk="/Users/prajwalpatil/Documents/Arabic 13/shrouk.e@turing.com.wav" \
  --output arabic13_bpr_report.json \
  --summary
```

## Detection Mode

Use strict mode as the default and final decision mode. The web app always uses strict mode.

```bash
python3 bpr_bleed_detector.py --preset strict --track a=a.wav --track b=b.wav --summary
```

## Output Meaning

The most important summary section is `By contaminated track`.
In the latest version, the final decision section is `Likely contaminated tracks`.
`All suspicious tracks` may still contain small scattered fragments; those are not a final bleed call unless they pass the sustained-evidence thresholds.

Fields:

- `total_duration_sec`: total detected bleed time on that track.
- `events`: number of detected bleed events.
- `max_confidence`: strongest event confidence.
- `median_bpr_db`: how far below the track's own primary speaker the bleed is.
- `median_source_gap_db`: how much louder the source speaker track was at the same timestamp.
- `median_correlation`: waveform similarity between the leaked signal and source track.

Final-call thresholds:

- at least 5 seconds total detected duration
- at least 10 events
- at least 0.5% of the recording

These thresholds were added after testing a no-bleed sample that produced a few scattered suspicious fragments. The raw events are still useful for debugging, but the final call should come from `Likely contaminated tracks`.

## BPR Interpretation

BPR is reported as a positive dB value in the JSON summary:

`BPR = primary speaker level - bleed level`

Examples:

- `BPR 25 dB`: bleed is 25 dB below the primary speaker.
- `BPR 8 dB`: strong/ambiguous bleed, close to primary level.
- `BPR 35 dB`: very faint but likely bleed if source correlation is present.

Severity bands:

| Bleed Relative To Primary | BPR | Severity |
|---|---:|---|
| -30 dB to -20 dB | 20-30 dB | very faint |
| -20 dB to -10 dB | 10-20 dB | moderate |
| -10 dB to -3 dB | 3-10 dB | strong |
| above -3 dB | below 3 dB | ambiguous |

## Practical Decision Rule

For blind testing, use this ranking:

1. Tracks with sustained duration are the likely contaminated tracks.
2. Tiny isolated detections under ~1-2 seconds are usually low-priority unless you hear obvious bleed.
3. Trust repeated source pairs more than single events.

## Current Known Behavior

The detector worked well on the samples tested so far:

- Original 3-speaker sample: `nahda` detected as contaminated.
- Arabic 13: `shrouk` and `nervana` detected as main contaminated tracks.
- Italian 10: `martina` detected as the main contaminated track.
- Japanese 13: `prosper` detected strongly; `takahiro` appeared only in sensitive mode, meaning faint bleed.

## Notes

This is not a speech-recognition or diarization system. It is a signal-strength detector with source confirmation. It should be reliable for your current assumption: bleed is a weaker copy of another speaker compared with the primary speaker on the contaminated track.
