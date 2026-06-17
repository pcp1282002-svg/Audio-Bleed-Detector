#!/usr/bin/env python3
"""Audio bleed detector based on Bleed-to-Primary Ratio (BPR).

The detector intentionally follows one rule family:

1. Split every isolated speaker track into short RMS windows.
2. Learn each track's primary-speaker RMS level from its own strongest speech.
3. A possible bleed frame is a frame where the target track is weaker than its
   own primary level by the BPR ranges.
4. Attribute that weak signal to another track only when that source track is
   active, louder at the same timestamp, and waveform-correlated with it.

No silence floor is used to classify bleed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


EPS = 1e-12


@dataclass(frozen=True)
class BprConfig:
    sample_rate: int = 16_000
    frame_sec: float = 0.50
    hop_sec: float = 0.10
    primary_percentile: float = 90.0
    primary_dominance_margin_db: float = 3.0
    min_bleed_relative_db: float = -45.0
    max_bleed_relative_db: float = -3.0
    min_source_gap_db: float = 16.0
    source_primary_slack_db: float = 12.0
    min_correlation: float = 0.20
    min_confidence: float = 0.50
    max_lag_ms: float = 80.0
    min_event_sec: float = 0.30
    merge_gap_sec: float = 0.30
    call_min_total_duration_sec: float = 5.0
    call_min_events: int = 10
    call_min_percent_of_recording: float = 0.50


PRESET_CONFIGS = {
    "strict": BprConfig(),
    "sensitive": BprConfig(min_confidence=0.38, min_correlation=0.16, min_source_gap_db=12.0),
    "very-sensitive": BprConfig(min_confidence=0.32, min_correlation=0.14, min_source_gap_db=10.0),
}


@dataclass
class Track:
    name: str
    path: str
    samples: np.ndarray


@dataclass
class FrameHit:
    start: float
    end: float
    contaminated_track: str
    leaked_speaker: str
    confidence: float
    target_dbfs: float
    source_dbfs: float
    target_primary_dbfs: float
    bleed_relative_to_primary_db: float
    bpr_db: float
    source_gap_db: float
    correlation: float
    lag_ms: float


@dataclass
class BleedEvent:
    start: float
    end: float
    contaminated_track: str
    leaked_speaker: str
    severity: str
    confidence: float
    max_confidence: float
    median_bleed_relative_to_primary_db: float
    median_bpr_db: float
    median_source_gap_db: float
    median_correlation: float
    median_lag_ms: float
    median_bleed_dbfs: float
    median_source_dbfs: float
    supporting_windows: int


def dbfs_from_power(power: float | np.ndarray) -> float | np.ndarray:
    return 10.0 * np.log10(np.maximum(power, EPS))


def clamp01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def score_between(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return clamp01((value - low) / (high - low))


def read_track(spec: str, sample_rate: int) -> Track:
    if "=" not in spec:
        raise ValueError(f"Track must be NAME=PATH, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError("Speaker name cannot be empty.")

    path = Path(raw_path).expanduser()
    samples, sr = sf.read(path, always_2d=True, dtype="float32")
    mono = samples.mean(axis=1)
    if sr != sample_rate:
        gcd = math.gcd(sr, sample_rate)
        mono = signal.resample_poly(mono, sample_rate // gcd, sr // gcd).astype(np.float32)
    return Track(name=name, path=str(path), samples=mono.astype(np.float32))


def load_tracks(track_specs: list[str], sample_rate: int) -> list[Track]:
    tracks = [read_track(spec, sample_rate) for spec in track_specs]
    if not 2 <= len(tracks) <= 8:
        raise ValueError("Provide 2 to 8 speaker tracks.")
    if len({track.name for track in tracks}) != len(tracks):
        raise ValueError("Speaker names must be unique.")

    min_len = min(track.samples.size for track in tracks)
    return [
        Track(name=track.name, path=track.path, samples=track.samples[:min_len])
        for track in tracks
    ]


def frame_starts(n_samples: int, win: int, hop: int) -> np.ndarray:
    if n_samples <= win:
        return np.array([0], dtype=np.int64)
    return np.arange(0, n_samples - win + 1, hop, dtype=np.int64)


def frame_rms_dbfs(samples: np.ndarray, starts: np.ndarray, win: int) -> np.ndarray:
    rms_db = np.empty(starts.size, dtype=np.float64)
    for idx, start in enumerate(starts):
        frame = samples[start : start + win].astype(np.float64)
        rms_db[idx] = float(dbfs_from_power(np.mean(frame * frame)))
    if rms_db.size >= 5:
        return signal.medfilt(rms_db, kernel_size=5)
    return rms_db


def learn_primary_levels(
    rms_db: dict[str, np.ndarray],
    config: BprConfig,
) -> dict[str, float]:
    names = list(rms_db)
    matrix = np.vstack([rms_db[name] for name in names])
    top_indices = np.argmax(matrix, axis=0)
    sorted_matrix = np.sort(matrix, axis=0)
    second_best = sorted_matrix[-2]

    primary: dict[str, float] = {}
    for track_index, name in enumerate(names):
        dominant = (
            (top_indices == track_index)
            & ((rms_db[name] - second_best) >= config.primary_dominance_margin_db)
        )
        values = rms_db[name][dominant]
        if values.size < 20:
            values = rms_db[name]
        primary[name] = float(np.percentile(values, config.primary_percentile))
    return primary


def max_normalized_correlation(
    target: np.ndarray,
    source: np.ndarray,
    sample_rate: int,
    max_lag_ms: float,
) -> tuple[float, float]:
    target = target.astype(np.float64) - float(np.mean(target))
    source = source.astype(np.float64) - float(np.mean(source))
    target_energy = float(np.sqrt(np.sum(target * target)))
    source_energy = float(np.sqrt(np.sum(source * source)))
    if target_energy < 1e-8 or source_energy < 1e-8:
        return 0.0, 0.0

    target /= target_energy
    source /= source_energy
    corr = signal.correlate(target, source, mode="full", method="fft")
    lags = signal.correlation_lags(target.size, source.size, mode="full")
    max_lag = int(round(sample_rate * max_lag_ms / 1000.0))
    keep = np.abs(lags) <= max_lag
    corr = corr[keep]
    lags = lags[keep]
    if corr.size == 0:
        return 0.0, 0.0

    best_idx = int(np.argmax(np.abs(corr)))
    return float(abs(corr[best_idx])), float(lags[best_idx] * 1000.0 / sample_rate)


def severity_from_relative_db(relative_db: float) -> str:
    if relative_db < -20.0:
        return "very_faint"
    if relative_db < -10.0:
        return "moderate"
    if relative_db < -3.0:
        return "strong"
    return "ambiguous"


def confidence_score(relative_db: float, source_gap_db: float, corr: float, config: BprConfig) -> float:
    bpr_strength = score_between(-relative_db, 10.0, 30.0)
    gap_strength = score_between(source_gap_db, config.min_source_gap_db, config.min_source_gap_db + 20.0)
    corr_strength = score_between(corr, config.min_correlation, min(0.80, config.min_correlation + 0.35))
    return clamp01(0.40 * corr_strength + 0.35 * gap_strength + 0.25 * bpr_strength)


def merge_hits(hits: list[FrameHit], config: BprConfig) -> list[BleedEvent]:
    if not hits:
        return []
    hits = sorted(hits, key=lambda hit: (hit.contaminated_track, hit.leaked_speaker, hit.start))
    groups: list[list[FrameHit]] = [[hits[0]]]
    for hit in hits[1:]:
        previous = groups[-1][-1]
        same_pair = (
            hit.contaminated_track == previous.contaminated_track
            and hit.leaked_speaker == previous.leaked_speaker
        )
        if same_pair and hit.start - previous.end <= config.merge_gap_sec:
            groups[-1].append(hit)
        else:
            groups.append([hit])

    events = []
    for group in groups:
        duration = group[-1].end - group[0].start
        if duration < config.min_event_sec:
            continue
        events.append(summarize_group(group))
    return sorted(events, key=lambda event: event.start)


def summarize_group(group: list[FrameHit]) -> BleedEvent:
    rel = float(np.median([hit.bleed_relative_to_primary_db for hit in group]))
    return BleedEvent(
        start=float(group[0].start),
        end=float(group[-1].end),
        contaminated_track=group[0].contaminated_track,
        leaked_speaker=group[0].leaked_speaker,
        severity=severity_from_relative_db(rel),
        confidence=float(np.mean([hit.confidence for hit in group])),
        max_confidence=float(max(hit.confidence for hit in group)),
        median_bleed_relative_to_primary_db=rel,
        median_bpr_db=float(np.median([hit.bpr_db for hit in group])),
        median_source_gap_db=float(np.median([hit.source_gap_db for hit in group])),
        median_correlation=float(np.median([hit.correlation for hit in group])),
        median_lag_ms=float(np.median([hit.lag_ms for hit in group])),
        median_bleed_dbfs=float(np.median([hit.target_dbfs for hit in group])),
        median_source_dbfs=float(np.median([hit.source_dbfs for hit in group])),
        supporting_windows=len(group),
    )


def analyze_bleed_bpr(track_specs: list[str], config: BprConfig | None = None) -> dict:
    config = config or BprConfig()
    tracks = load_tracks(track_specs, config.sample_rate)
    duration_sec = tracks[0].samples.size / config.sample_rate
    win = max(16, int(round(config.frame_sec * config.sample_rate)))
    hop = max(1, int(round(config.hop_sec * config.sample_rate)))
    starts = frame_starts(tracks[0].samples.size, win, hop)

    rms_db = {
        track.name: frame_rms_dbfs(track.samples, starts, win)
        for track in tracks
    }
    primary_db = learn_primary_levels(rms_db, config)

    hits: list[FrameHit] = []
    for frame_index, start_sample in enumerate(starts):
        frame_start = start_sample / config.sample_rate
        frame_end = (start_sample + win) / config.sample_rate
        for target in tracks:
            target_db = float(rms_db[target.name][frame_index])
            relative_db = target_db - primary_db[target.name]
            if relative_db < config.min_bleed_relative_db:
                continue
            if relative_db > config.max_bleed_relative_db:
                continue

            best_hit: FrameHit | None = None
            for source in tracks:
                if source.name == target.name:
                    continue
                source_db = float(rms_db[source.name][frame_index])
                if source_db < primary_db[source.name] - config.source_primary_slack_db:
                    continue
                source_gap_db = source_db - target_db
                if source_gap_db < config.min_source_gap_db:
                    continue

                target_frame = target.samples[start_sample : start_sample + win]
                source_frame = source.samples[start_sample : start_sample + win]
                corr, lag_ms = max_normalized_correlation(
                    target_frame,
                    source_frame,
                    config.sample_rate,
                    config.max_lag_ms,
                )
                if corr < config.min_correlation:
                    continue

                confidence = confidence_score(relative_db, source_gap_db, corr, config)
                if confidence < config.min_confidence:
                    continue
                hit = FrameHit(
                    start=frame_start,
                    end=frame_end,
                    contaminated_track=target.name,
                    leaked_speaker=source.name,
                    confidence=confidence,
                    target_dbfs=target_db,
                    source_dbfs=source_db,
                    target_primary_dbfs=primary_db[target.name],
                    bleed_relative_to_primary_db=relative_db,
                    bpr_db=-relative_db,
                    source_gap_db=source_gap_db,
                    correlation=corr,
                    lag_ms=lag_ms,
                )
                if best_hit is None or hit.confidence > best_hit.confidence:
                    best_hit = hit
            if best_hit is not None:
                hits.append(best_hit)

    events = merge_hits(hits, config)
    by_target: dict[str, dict] = {}
    by_pair: dict[str, dict] = {}
    for event in events:
        duration = event.end - event.start
        pair_key = f"{event.leaked_speaker}->{event.contaminated_track}"
        for bucket, key in ((by_target, event.contaminated_track), (by_pair, pair_key)):
            item = bucket.setdefault(
                key,
                {
                    "events": 0,
                    "total_duration_sec": 0.0,
                    "max_confidence": 0.0,
                    "median_bleed_relative_to_primary_db": [],
                    "median_bpr_db": [],
                    "median_source_gap_db": [],
                    "median_correlation": [],
                },
            )
            item["events"] += 1
            item["total_duration_sec"] += duration
            item["max_confidence"] = max(item["max_confidence"], event.max_confidence)
            item["median_bleed_relative_to_primary_db"].append(event.median_bleed_relative_to_primary_db)
            item["median_bpr_db"].append(event.median_bpr_db)
            item["median_source_gap_db"].append(event.median_source_gap_db)
            item["median_correlation"].append(event.median_correlation)

    for bucket in (by_target, by_pair):
        for item in bucket.values():
            item["percent_of_recording"] = 100.0 * item["total_duration_sec"] / max(duration_sec, EPS)
            for key in (
                "median_bleed_relative_to_primary_db",
                "median_bpr_db",
                "median_source_gap_db",
                "median_correlation",
            ):
                item[key] = float(np.median(item[key]))

    likely_contaminated_tracks = {
        name: item
        for name, item in by_target.items()
        if item["total_duration_sec"] >= config.call_min_total_duration_sec
        and item["events"] >= config.call_min_events
        and item["percent_of_recording"] >= config.call_min_percent_of_recording
    }

    return {
        "method": "bpr_relative_level_with_source_correlation",
        "config": asdict(config),
        "tracks": [
            {
                "name": track.name,
                "path": track.path,
                "duration_sec": duration_sec,
                "sample_rate": config.sample_rate,
                "primary_reference_dbfs": primary_db[track.name],
            }
            for track in tracks
        ],
        "events": [asdict(event) for event in events],
        "overall": {
            "recording_duration_sec": duration_sec,
            "event_count": len(events),
            "total_bleed_duration_sec": float(sum(event.end - event.start for event in events)),
            "bleed_percent_of_recording": 100.0
            * float(sum(event.end - event.start for event in events))
            / max(duration_sec, EPS),
            "decision_thresholds": {
                "call_min_total_duration_sec": config.call_min_total_duration_sec,
                "call_min_events": config.call_min_events,
                "call_min_percent_of_recording": config.call_min_percent_of_recording,
            },
            "likely_contaminated_tracks": likely_contaminated_tracks,
            "by_contaminated_track": by_target,
            "by_pair": by_pair,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect audio bleed using BPR relative-level analysis.")
    parser.add_argument(
        "--track",
        action="append",
        required=True,
        help="Speaker track in NAME=/path/to/file.wav format. Provide 2 to 8 tracks.",
    )
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_CONFIGS),
        default="strict",
        help="Detection preset. strict is best for main calls; sensitive modes catch faint review cases.",
    )
    parser.add_argument("--summary", action="store_true", help="Print a compact summary instead of full JSON.")
    parser.add_argument("--frame-sec", type=float, default=None)
    parser.add_argument("--hop-sec", type=float, default=None)
    parser.add_argument("--primary-percentile", type=float, default=None)
    parser.add_argument("--min-source-gap-db", type=float, default=None)
    parser.add_argument("--min-correlation", type=float, default=None)
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--max-lag-ms", type=float, default=None)
    parser.add_argument("--min-event-sec", type=float, default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> BprConfig:
    config = PRESET_CONFIGS[args.preset]
    overrides = {
        "frame_sec": args.frame_sec,
        "hop_sec": args.hop_sec,
        "primary_percentile": args.primary_percentile,
        "min_source_gap_db": args.min_source_gap_db,
        "min_correlation": args.min_correlation,
        "min_confidence": args.min_confidence,
        "max_lag_ms": args.max_lag_ms,
        "min_event_sec": args.min_event_sec,
    }
    return replace(config, **{key: value for key, value in overrides.items() if value is not None})


def format_summary(report: dict) -> str:
    lines = [
        f"Method: {report['method']}",
        f"Duration: {report['overall']['recording_duration_sec']:.1f}s",
        f"Events: {report['overall']['event_count']}",
        f"Total bleed: {report['overall']['total_bleed_duration_sec']:.1f}s "
        f"({report['overall']['bleed_percent_of_recording']:.2f}%)",
        "",
        "Likely contaminated tracks:",
    ]

    likely = sorted(
        report["overall"].get("likely_contaminated_tracks", {}).items(),
        key=lambda item: item[1]["total_duration_sec"],
        reverse=True,
    )
    if not likely:
        lines.append("  none")
    for name, item in likely:
        lines.append(
            "  "
            f"{name}: {item['total_duration_sec']:.1f}s, "
            f"events={item['events']}, "
            f"max_conf={item['max_confidence']:.3f}, "
            f"median_bpr={item['median_bpr_db']:.1f}dB, "
            f"source_gap={item['median_source_gap_db']:.1f}dB, "
            f"corr={item['median_correlation']:.3f}"
        )

    lines.extend(["", "All suspicious tracks:"])

    targets = sorted(
        report["overall"]["by_contaminated_track"].items(),
        key=lambda item: item[1]["total_duration_sec"],
        reverse=True,
    )
    if not targets:
        lines.append("  none")
    for name, item in targets:
        lines.append(
            "  "
            f"{name}: {item['total_duration_sec']:.1f}s, "
            f"events={item['events']}, "
            f"max_conf={item['max_confidence']:.3f}, "
            f"median_bpr={item['median_bpr_db']:.1f}dB, "
            f"source_gap={item['median_source_gap_db']:.1f}dB, "
            f"corr={item['median_correlation']:.3f}"
        )

    lines.extend(["", "By source pair:"])
    pairs = sorted(
        report["overall"]["by_pair"].items(),
        key=lambda item: item[1]["total_duration_sec"],
        reverse=True,
    )
    if not pairs:
        lines.append("  none")
    for pair, item in pairs:
        lines.append(
            "  "
            f"{pair}: {item['total_duration_sec']:.1f}s, "
            f"events={item['events']}, "
            f"max_conf={item['max_confidence']:.3f}, "
            f"median_bpr={item['median_bpr_db']:.1f}dB"
        )
    return "\n".join(lines)


def main() -> None:
    args = build_arg_parser().parse_args()
    config = config_from_args(args)
    report = analyze_bleed_bpr(args.track, config)
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(format_summary(report) if args.summary else text)


if __name__ == "__main__":
    main()
