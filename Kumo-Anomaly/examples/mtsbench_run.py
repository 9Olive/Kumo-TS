# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks and row selection for the mTSBench anomaly notebook.

The notebook ``mtsbench_anomaly_detection.ipynb`` reads a saved Kumo-Anomaly run on a CPU.
This module holds the checks that decide whether the saved files agree with the SDK, and the
rules that pick the rows the notebook explains. Each decision is made once here and reused by
every table, caption and figure, so the views cannot disagree.

Positions are 0-based row positions in the test split. Timestamps are only for display.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# The SDK rounds each share to 6 decimals (sdk/explainability.py). A saved share may therefore
# differ from a fresh one by one stored increment plus floating-point representation error.
SHARE_ATOL = 1.000001e-6
EXPLANATION_METHOD = "reconstruction_error"


REQUIRED_FILES = (
    "results/kumo_sdk_test.csv",
    "results/test_model_input_scaled.csv",
    "results/test_reconstruction.csv",
)
REQUIRED_COLUMNS = ("Anomaly", "MAE", "TopContributors", "ContributionShares", "is_anomaly")
# Runs saved before the SDK returned these two columns stay readable; the notebook then shows
# the fresh offline SDK values for them.
OPTIONAL_COLUMNS = ("ExplanationCoverage", "ExplanationMethod")
EXPLANATION_COLUMNS = ("TopContributors", "ContributionShares", *OPTIONAL_COLUMNS)


class MTSBenchRunError(ValueError):
    """A saved run disagrees with the SDK, or has no row the notebook can explain."""


@dataclass(frozen=True)
class SavedRun:
    """One saved run, loaded and aligned: every array has one entry per test row, in time order."""

    run_dir: Path
    manifest: dict
    file_check: pd.DataFrame
    sdk_output: pd.DataFrame
    model_input: pd.DataFrame
    reconstruction: pd.DataFrame
    channels: list
    timestamps: np.ndarray
    flags: np.ndarray
    event_labels: np.ndarray
    scores: np.ndarray
    saved_explanation_columns: tuple
    metadata_top_k: int | None


def find_run_dir(artifact_root, run_id=None):
    """Return ``artifact_root/runs/<run_id>``, or the only run there when ``run_id`` is not given.

    ``run_id`` must be the name of a folder directly under ``runs/``; paths are rejected.
    """
    runs_dir = Path(artifact_root) / "runs"
    runs = sorted(folder.name for folder in runs_dir.glob("*") if folder.is_dir())
    if run_id is None:
        if not runs:
            raise MTSBenchRunError(
                "No saved run in runs/. Save one there as 'Before you run it' describes, "
                "or set KUMO_MTSBENCH_ROOT to the folder that holds runs/."
            )
        if len(runs) > 1:
            raise MTSBenchRunError(f"runs/ holds {len(runs)} runs: set KUMO_MTSBENCH_RUN to one of {runs}.")
        run_id = runs[0]
    # Accept only a folder name listed under runs/, so a value like "../x" or "/etc" cannot leave it.
    run_dir = runs_dir / str(run_id)
    if str(run_id) not in runs:
        raise MTSBenchRunError(
            f"There is no run folder runs/{run_id}. The runs found are: {', '.join(runs) or 'none'}."
        )
    return run_dir


def sha256(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_top_k(manifest):
    """Return the explanation_top_k recorded in manifest.json, or None when the run records none."""
    config = manifest.get("kumo_anomaly", {}).get("sdk_config", {})
    if not isinstance(config, dict):
        raise MTSBenchRunError("manifest.json: kumo_anomaly.sdk_config must be a mapping.")
    if "explain" in config and config["explain"] is not True:
        raise MTSBenchRunError(f"manifest.json records explain={config['explain']!r}; the run must use explain=True.")
    top_k = config.get("explanation_top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise MTSBenchRunError(f"manifest.json records explanation_top_k={top_k!r}; it must be an integer >= 1.")
    return top_k


def load_run(run_dir):
    """Load a saved run's three CSV files, check them against manifest.json and align them.

    Checks, each stopping with a message that names the file, column or row:

    * the three files exist, and each matches the SHA-256 that manifest.json records for it, if any;
    * the SDK frame has the timestamp, every signal channel and the SDK's result columns;
    * the two channel files list the same channels in the same order, and the SDK frame lists
      them in that order too;
    * all three files list the same timestamps, unique and increasing;
    * channel values and scores are finite, and the flags and labels are bool or 0/1.
    """
    run_dir = Path(run_dir)
    missing = [name for name in REQUIRED_FILES if not (run_dir / name).is_file()]
    if missing:
        raise MTSBenchRunError(f"The run folder {run_dir.name} lacks {', '.join(missing)}: see 'Before you run it'.")
    manifest_path = run_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    except json.JSONDecodeError as error:
        raise MTSBenchRunError(f"manifest.json is not valid JSON ({error}).") from error
    recorded = manifest.get("artifacts_sha256", {})
    file_check = pd.DataFrame(
        [
            {
                "file": name,
                "SHA-256 in manifest.json": "yes" if name in recorded else "no",
                "matches it": ("yes" if sha256(run_dir / name) == recorded[name] else "NO")
                if name in recorded
                else "-",
            }
            for name in REQUIRED_FILES
        ]
    )
    if (file_check["matches it"] == "NO").any():
        raise MTSBenchRunError(
            "Some files differ from the SHA-256 that manifest.json records:\n" + file_check.to_string(index=False)
        )

    sdk_output, model_input, reconstruction = (
        pd.read_csv(run_dir / name, float_precision="round_trip") for name in REQUIRED_FILES
    )
    for name, frame in zip(REQUIRED_FILES[1:], (model_input, reconstruction), strict=True):
        if list(frame.columns[:1]) != ["timestamp"]:
            raise MTSBenchRunError(f"{name} must start with a timestamp column.")
    channels = list(model_input.columns[1:])
    if list(reconstruction.columns) != list(model_input.columns):
        raise MTSBenchRunError(
            f"{REQUIRED_FILES[2]} lists the channels {list(reconstruction.columns[1:])}, "
            f"but {REQUIRED_FILES[1]} lists {channels}."
        )
    absent = [column for column in ("timestamp", *channels, *REQUIRED_COLUMNS) if column not in sdk_output.columns]
    if absent:
        raise MTSBenchRunError(f"{REQUIRED_FILES[0]} lacks the columns {absent}: see 'Before you run it'.")
    sdk_order = [column for column in sdk_output.columns if column in channels]
    if sdk_order != channels:
        raise MTSBenchRunError(f"{REQUIRED_FILES[0]} lists the channels in another order: {sdk_order}.")

    timestamps = sdk_output["timestamp"].to_numpy()
    for name, frame in zip(REQUIRED_FILES[1:], (model_input, reconstruction), strict=True):
        if len(frame) != len(sdk_output) or not np.array_equal(frame["timestamp"].to_numpy(), timestamps):
            raise MTSBenchRunError(f"{name} and {REQUIRED_FILES[0]} must list the same timestamps in the same order.")
    if len(timestamps) < 2 or not (np.diff(timestamps) > 0).all():
        raise MTSBenchRunError("The timestamps must be unique and increasing, one row per test row.")
    for name, frame in zip(REQUIRED_FILES[1:], (model_input, reconstruction), strict=True):
        values = frame[channels].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            row, column = np.argwhere(~np.isfinite(values))[0]
            raise MTSBenchRunError(f"{name}: {channels[column]} is not finite at row {timestamps[row]}.")
    scores = sdk_output["MAE"].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise MTSBenchRunError(f"MAE is not finite at row {timestamps[np.flatnonzero(~np.isfinite(scores))[0]]}.")

    return SavedRun(
        run_dir=run_dir,
        manifest=manifest,
        file_check=file_check,
        sdk_output=sdk_output,
        model_input=model_input,
        reconstruction=reconstruction,
        channels=channels,
        timestamps=timestamps,
        flags=read_flags(sdk_output["Anomaly"], "Anomaly"),
        event_labels=read_flags(sdk_output["is_anomaly"], "is_anomaly"),
        scores=scores,
        saved_explanation_columns=tuple(column for column in EXPLANATION_COLUMNS if column in sdk_output.columns),
        metadata_top_k=_metadata_top_k(manifest),
    )


def read_flags(values, name="Anomaly"):
    """Read a saved 0/1 column as booleans, accepting bool, 0/1 numbers or True/False text.

    The SDK on ``dev`` writes ``Anomaly`` as bool and on ``main`` as int64 0/1; both are valid.
    Anything else (2, 0.5, missing values, other text) is an error naming the first bad row.
    """
    series = pd.Series(values).reset_index(drop=True)
    if series.dtype == bool:
        return series.to_numpy()
    text = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}
    known = text.isin(mapping) & series.notna()
    if not known.all():
        position = int(np.flatnonzero(~known.to_numpy())[0])
        raise MTSBenchRunError(
            f"{name} must hold only 0/1 or True/False; row position {position} holds {series.iloc[position]!r}."
        )
    return text.map(mapping).to_numpy(dtype=bool)


def event_span(is_event):
    """Return the first and last position of the one labeled anomaly, which must be contiguous."""
    rows = np.flatnonzero(np.asarray(is_event, dtype=bool))
    if len(rows) == 0:
        raise MTSBenchRunError("The test split has no labeled anomaly (is_anomaly is 0 everywhere).")
    if not (np.diff(rows) == 1).all():
        raise MTSBenchRunError("This notebook needs exactly one labeled anomaly: is_anomaly has several runs of 1.")
    return int(rows[0]), int(rows[-1])


def scs_decision(scores, scaled_input, saved_flags, scs):
    """Rerun SCS and return one row per position with its bounds, floor, flag and margins.

    ``scs`` is the SDK thresholder (``SCSThresholdStrategy().scs_thresholder``). The flag mirrors
    ``utils/adaptive_threshold.py`` exactly::

        flagged = ((score > upper) | (score < lower)) & (score > floor)

    where ``floor`` is the batch's ``scs.percentile_filter`` percentile score. The mirrored flags
    must equal both the SDK's flags and the saved flags at every row. ``direction`` and
    ``crossing margin`` are filled only on flagged rows: score minus upper for an upper
    crossing, lower minus score for a lower crossing. ``score minus floor`` is filled on every row.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    saved_flags = np.asarray(saved_flags, dtype=bool).reshape(-1)
    if len(saved_flags) != len(scores):
        raise MTSBenchRunError(f"{len(saved_flags)} saved flags for {len(scores)} scores.")
    if not np.isfinite(scores).all():
        raise MTSBenchRunError(
            f"The score is not finite at row position {int(np.flatnonzero(~np.isfinite(scores))[0])}."
        )
    sdk_flags = np.asarray(scs.detect_anomalies(scores, scaled_input)).astype(bool)

    lower = np.full(len(scores), np.nan)
    upper = np.full(len(scores), np.nan)
    segment = np.full(len(scores), -1)
    for index, (first, last) in enumerate(scs.segments):
        lower[first : last + 1], upper[first : last + 1] = scs.segment_bounds[index]
        segment[first : last + 1] = index
    if (segment < 0).any():
        raise MTSBenchRunError(f"SCS left row position {int(np.flatnonzero(segment < 0)[0])} outside every segment.")
    floor = float(np.percentile(scores, scs.percentile_filter))

    above, below = scores > upper, scores < lower
    flagged = (above | below) & (scores > floor)
    for label, flags in (("the SDK's SCS", sdk_flags), ("the saved Anomaly column", saved_flags)):
        if not np.array_equal(flagged, flags):
            position = int(np.flatnonzero(flagged != flags)[0])
            raise MTSBenchRunError(
                f"The SCS rule disagrees with {label} at row position {position}: "
                f"score {scores[position]:.6g}, lower {lower[position]:.6g}, upper {upper[position]:.6g}, "
                f"floor {floor:.6g}, rule {bool(flagged[position])}, {label} {bool(flags[position])}."
            )

    crossed = np.where(above, "upper", np.where(below, "lower", "none"))
    direction = np.where(flagged, crossed, "")
    margin = np.where(flagged & above, scores - upper, np.where(flagged & below, lower - scores, np.nan))
    decision = pd.DataFrame(
        {
            "segment": segment,
            "score": scores,
            "lower bound": lower,
            "upper bound": upper,
            "floor": floor,
            "bound crossed": crossed,
            "flagged": flagged,
            "direction": direction,
            "crossing margin": margin,
            "score minus floor": scores - floor,
        }
    )
    decision.attrs.update(floor=floor, percentile=float(scs.percentile_filter), segments=list(scs.segments))
    return decision


def alert_intervals(flags, scores, is_event):
    """Return each run of consecutive flagged rows, with its peak and its place relative to the event.

    ``part`` is "before" when the alert ends before the event starts, "after" when it starts after
    the event ends, and "overlaps" otherwise. ``flagged rows in event`` counts only the alert's rows
    that are inside the labeled event, so an overlapping alert is never mistaken for a detection.
    """
    flags = np.asarray(flags, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    event_first, event_last = event_span(is_event)
    edges = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    records = []
    for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1, strict=True):
        peak = int(first + np.argmax(scores[first : last + 1]))
        part = "before" if last < event_first else "after" if first > event_last else "overlaps"
        inside = max(0, min(last, event_last) - max(first, event_first) + 1)
        records.append(
            {
                "first position": int(first),
                "last position": int(last),
                "rows": int(last - first + 1),
                "peak position": peak,
                "peak score": float(scores[peak]),
                "part": part,
                "flagged rows in event": int(inside),
            }
        )
    columns = [
        "first position",
        "last position",
        "rows",
        "peak position",
        "peak score",
        "part",
        "flagged rows in event",
    ]
    return pd.DataFrame(records, columns=columns)


def select_examples(flags, scores, is_event):
    """Pick the detected and the false example row, as positions.

    * Detected: the first flagged position inside the labeled event, the first row an operator saw.
    * False: the peak of the last alert that ends before the event; if there is none, the peak of
      the first alert that starts after it.

    Raises MTSBenchRunError when the event has no flagged row or there is no false alert.
    """
    flags = np.asarray(flags, dtype=bool)
    event_first, event_last = event_span(is_event)
    inside = np.flatnonzero(flags[event_first : event_last + 1]) + event_first
    if len(inside) == 0:
        raise MTSBenchRunError("SCS flagged no row inside the labeled anomaly, so there is no detected example.")
    alerts = alert_intervals(flags, scores, is_event)
    before = alerts[alerts["part"] == "before"]
    after = alerts[alerts["part"] == "after"]
    if not before.empty:
        false_position, rule = int(before["peak position"].iloc[-1]), "peak of the last alert before the event"
    elif not after.empty:
        false_position, rule = int(after["peak position"].iloc[0]), "peak of the first alert after the event"
    else:
        raise MTSBenchRunError("SCS raised no alert wholly outside the labeled anomaly, so there is no false example.")
    return {
        "detected alert": {"position": int(inside[0]), "rule": "first flagged row inside the event"},
        "false alert": {"position": false_position, "rule": rule},
    }


def _json_list(text, column, timestamp):
    """Parse one saved JSON list, naming the row when it is not a list."""
    if isinstance(text, float) and math.isnan(text):
        raise MTSBenchRunError(f"Row {timestamp}: {column} is empty; the SDK writes [] for an unexplained row.")
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError) as error:
        raise MTSBenchRunError(f"Row {timestamp}: {column} is not valid JSON ({error}).") from error
    if not isinstance(value, list):
        raise MTSBenchRunError(f"Row {timestamp}: {column} must be a JSON list, got {type(value).__name__}.")
    return value


def saved_top_k(saved, flags, timestamps, metadata_top_k=None, feature_count=None):
    """Return the number of contributors the saved run lists on every flagged row.

    When manifest.json records ``explanation_top_k``, the saved lists must have
    ``min(explanation_top_k, feature_count)`` names, as the SDK writes them.
    """
    flags = np.asarray(flags, dtype=bool)
    lengths = {
        len(_json_list(saved.at[position, "TopContributors"], "TopContributors", timestamps[position]))
        for position in np.flatnonzero(flags)
    }
    if not lengths or lengths == {0}:
        raise MTSBenchRunError("The saved run explains no flagged row: score it with ADDiffusionConfig(explain=True).")
    if len(lengths) != 1:
        raise MTSBenchRunError(f"Flagged rows list different numbers of contributors: {sorted(lengths)}.")
    top_k = lengths.pop()
    if metadata_top_k is not None:
        expected = min(metadata_top_k, feature_count) if feature_count is not None else metadata_top_k
        if top_k != expected:
            raise MTSBenchRunError(
                f"manifest.json records explanation_top_k={metadata_top_k}, so flagged rows should list "
                f"{expected} contributors, but they list {top_k}."
            )
    return top_k


def _share_value(value, name, timestamp):
    """Return one saved share as a float, rejecting booleans, text and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise MTSBenchRunError(f"Row {timestamp}, {name}: the saved share {value!r} is not a finite number.")
    return float(value)


def check_saved_explanations(saved, fresh, flags, timestamps, *, channel_shares, atol=SHARE_ATOL):
    """Compare the saved explanation columns with a fresh offline SDK call on the same rows.

    ``fresh`` is the result of ``explain_reconstruction_anomalies`` with the saved flags as its mask.
    The saved ``TopContributors`` and ``ContributionShares`` are required; ``ExplanationCoverage``
    and ``ExplanationMethod`` are checked when the run saved them (older runs did not).

    Each saved named share is compared with the full unrounded channel_shares frame.
    Ordering and boundary membership can differ only within absolute share tolerance.
    Unflagged explanations remain empty. Returns largest_share_gap and equivalent_tied_rows.
    """
    flags = np.asarray(flags, dtype=bool)
    if len(saved) != len(fresh) or len(saved) != len(flags):
        raise MTSBenchRunError(f"{len(saved)} saved rows, {len(fresh)} recomputed rows and {len(flags)} flags.")
    has_coverage = "ExplanationCoverage" in saved.columns
    has_method = "ExplanationMethod" in saved.columns
    largest = 0.0
    tied_rows = []
    if len(channel_shares) != len(saved) or not np.isfinite(channel_shares.to_numpy()).all():
        raise MTSBenchRunError("channel_shares must contain every row and finite channel shares.")
    for position, flagged in enumerate(flags):
        timestamp = timestamps[position]
        names = _json_list(saved.at[position, "TopContributors"], "TopContributors", timestamp)
        shares = _json_list(saved.at[position, "ContributionShares"], "ContributionShares", timestamp)
        if any(not isinstance(name, str) for name in names):
            raise MTSBenchRunError(f"Row {timestamp}: TopContributors must hold channel names, got {names}.")
        method = saved.at[position, "ExplanationMethod"] if has_method else None
        method = "" if method is None or (isinstance(method, float) and math.isnan(method)) else str(method)
        coverage = None
        if has_coverage:
            raw = saved.at[position, "ExplanationCoverage"]
            if isinstance(raw, bool | np.bool_):
                raise MTSBenchRunError(f"Row {timestamp}: ExplanationCoverage {raw!r} is not a number.")
            try:
                coverage = float(raw)
            except (TypeError, ValueError) as error:
                raise MTSBenchRunError(f"Row {timestamp}: ExplanationCoverage {raw!r} is not a number.") from error
            if not math.isfinite(coverage):
                raise MTSBenchRunError(f"Row {timestamp}: ExplanationCoverage {raw!r} is not finite.")
        fresh_names = json.loads(fresh.at[position, "TopContributors"])
        fresh_shares = json.loads(fresh.at[position, "ContributionShares"])
        fresh_coverage = float(fresh.at[position, "ExplanationCoverage"])
        fresh_method = fresh.at[position, "ExplanationMethod"]

        if not flagged:
            if fresh_names or fresh_shares or fresh_method or fresh_coverage != 0.0:
                raise MTSBenchRunError(f"Row {timestamp} is not flagged, but the SDK explained it.")
            if names or shares or method or (coverage is not None and coverage != 0.0):
                raise MTSBenchRunError(
                    f"Row {timestamp} is not flagged, but its saved explanation is not empty: "
                    f"{names}, {shares}, method {method!r}, coverage {coverage}."
                )
            continue
        full = channel_shares.iloc[position]
        if (
            len(names) != len(fresh_names)
            or len(set(names)) != len(names)
            or any(name not in full.index for name in names)
        ):
            raise MTSBenchRunError(f"Row {timestamp}: duplicate, unknown or wrong number of contributors.")
        boundary = full.nlargest(len(names)).iloc[-1] if names else 0.0
        for i, name in enumerate(names):
            if full[name] < boundary - atol or any(full[later] > full[name] + atol for later in names[i + 1 :]):
                raise MTSBenchRunError(
                    f"Row {timestamp}, {name}: material ranking disagreement; use precision-preserving re-export."
                )
        if names != fresh_names:
            tied_rows.append(timestamp)
        if len(shares) != len(names):
            raise MTSBenchRunError(f"Row {timestamp}: {len(names)} contributors but {len(shares)} shares.")
        shares = [_share_value(value, name, timestamp) for name, value in zip(names, shares, strict=True)]
        if has_method and method != EXPLANATION_METHOD:
            raise MTSBenchRunError(
                f"Row {timestamp}: ExplanationMethod is {method!r}, expected {EXPLANATION_METHOD!r}."
            )
        for name, value, expected in zip(names, shares, [full[name] for name in names], strict=True):
            difference = abs(value - expected)
            if difference > atol:
                raise MTSBenchRunError(
                    f"Row {timestamp}, {name}: saved share {value} differs from the SDK's {expected} by "
                    f"{difference:.2e}, more than {atol:.6g}; use precision-preserving re-export."
                )
            largest = max(largest, difference)
        if coverage is not None:
            if abs(coverage - full[names].sum()) > len(names) * atol:
                raise MTSBenchRunError(
                    f"Row {timestamp}: saved coverage {coverage} differs from the SDK's {fresh_coverage} by "
                    f"{abs(coverage - fresh_coverage):.2e}."
                )
            if abs(coverage - min(1.0, sum(shares))) > len(shares) * atol:
                raise MTSBenchRunError(
                    f"Row {timestamp}: coverage {coverage} is not the sum of its {len(shares)} listed shares "
                    f"({sum(shares)})."
                )
    return {"largest_share_gap": largest, "equivalent_tied_rows": tied_rows}


def check_mae(scaled_input, reconstruction, scores, rtol=1e-5, atol=1e-9):
    """Check that each saved score is the row's mean absolute error over the valid channels."""
    row_mae = np.abs(np.asarray(scaled_input, dtype=np.float64) - np.asarray(reconstruction, dtype=np.float64)).mean(
        axis=1
    )
    scores = np.asarray(scores, dtype=np.float64)
    gap = np.abs(row_mae - scores)
    if not np.allclose(row_mae, scores, rtol=rtol, atol=atol):
        position = int(np.argmax(gap))
        raise MTSBenchRunError(
            f"The saved input and reconstruction do not give the saved MAE at row position {position} "
            f"(mean error {row_mae[position]:.6g}, saved {scores[position]:.6g})."
        )
    return float(gap.max())
