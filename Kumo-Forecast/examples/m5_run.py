# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate an M5 run folder for the two M5 example notebooks.

``m5_forecasting.ipynb`` and ``m5_feature_attribution.ipynb`` read one run folder (see "Input files: the run folder"
in ``m5_forecasting.ipynb``).
This module holds the checks both notebooks share, so that every number they display comes from files that agree
with each other: the manifest, the daily forecasts, the method choice, and the SDK's explanation bundles.
It needs only numpy, pandas and the standard library, and never loads model weights.

Every check raises :class:`M5RunError` with a message that names the file, and the method, split, date or key
at fault.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CONTRACT = "See 'Input files: the run folder' in m5_forecasting.ipynb for the files a run needs and how to make one."

METHODS = ("seasonal_naive", "kumo_direct", "kumo_darr", "kumo_direct_sales_only")
"""Every method a run must forecast with, on every split."""

OUTPUT_AWARE_METHOD = "target_input_jacobian"
"""feature_axis.method of a bundle made with channel_output_aware=True; the latent view reports another method."""

UNIT_TOLERANCE = 1e-3
"""Largest gap, in sales units, allowed between two copies of the same forecast."""

ARRAY_RTOL, ARRAY_ATOL = 1e-6, 1e-9
"""Tolerance between an SDK CSV table (float32 text) and the same array in explanation.json."""


class M5RunError(ValueError):
    """A run folder breaks the contract the M5 notebooks rely on."""


# ---------------------------------------------------------------------------
# Finding the run and checking its files
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_run_dir(artifacts: Path, env_var: str = "M5_RUN_DIR") -> Path:
    """Return the folder in ``env_var`` if it is set, else the run folder in ``artifacts`` with the latest start."""
    if os.environ.get(env_var):
        run_dir = Path(os.environ[env_var]).expanduser()
        if not run_dir.is_dir():
            msg = f"{env_var} is set to {run_dir}, which is not a folder. Point it at a run folder. {CONTRACT}"
            raise FileNotFoundError(msg)
        return run_dir
    manifests = sorted(Path(artifacts).glob("*/manifest.json"))
    if not manifests:
        msg = (
            f"No run folder found: {artifacts}/ next to this notebook holds no folder with a manifest.json. "
            f"Put your run folder there, or set the environment variable {env_var} to its path. {CONTRACT}"
        )
        raise FileNotFoundError(msg)
    newest = max(
        manifests,
        key=lambda path: parse_utc_times(
            [json.loads(path.read_text(encoding="utf-8"))["started_utc"]], "manifest.started_utc"
        )[0],
    ).parent
    if len(manifests) > 1:
        print(
            f"{len(manifests)} run folders found in {artifacts}/; reading the newest, {newest.name}. "
            f"Set {env_var} to pick another."
        )
    return newest


def require_files(run_dir: Path, names: list[str]) -> None:
    """Stop with a clear message if the run folder lacks any of these files."""
    missing = [name for name in names if not (Path(run_dir) / name).is_file()]
    if missing:
        files = "a file" if len(missing) == 1 else f"{len(missing)} files"
        msg = f"The run folder {run_dir} lacks {files} this notebook reads: {', '.join(missing)}. {CONTRACT}"
        raise FileNotFoundError(msg)


def read_json(run_dir: Path, name: str) -> Any:
    """Parse a JSON file of the run folder, naming the file if it is not valid JSON."""
    return _load_json(Path(run_dir) / name, name)


def _load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        msg = f"{label} is not valid JSON: {error}"
        raise M5RunError(msg) from error


def verify_manifest(run_dir: Path, consumed: list[str]) -> dict:
    """Return manifest.json after checking every file it lists, and that it lists every file the notebook reads.

    A hash proves a file is unchanged since the run, not that the files agree with each other; the other checks
    in this module do that.
    """
    run_dir = Path(run_dir)
    manifest = read_json(run_dir, "manifest.json")
    for key in ("run_id", "started_utc", "files"):
        if key not in manifest:
            msg = f"manifest.json lacks '{key}'. {CONTRACT}"
            raise M5RunError(msg)
    files = manifest["files"]
    if not isinstance(files, dict):
        msg = "manifest.json: 'files' must map each path in the run folder to {'sha256': ...}."
        raise M5RunError(msg)
    root = run_dir.resolve()
    for name in files:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not (root / path).resolve().is_relative_to(root):
            msg = (
                f"manifest.json lists {name!r}, which is not a path inside the run folder; "
                "every entry must be a relative path to a file in the run folder."
            )
            raise M5RunError(msg)
    uncovered = sorted(set(consumed) - set(files) - {"manifest.json"})
    if uncovered:
        msg = (
            f"manifest.json does not list {len(uncovered)} file(s) this notebook reads, so they cannot be checked: "
            f"{', '.join(uncovered[:5])}. Write manifest.json last, with the SHA-256 of every other file."
        )
        raise M5RunError(msg)
    changed = [
        name
        for name, record in files.items()
        if not isinstance(record, dict)
        or not (run_dir / name).is_file()
        or sha256_file(run_dir / name) != record.get("sha256")
    ]
    if changed:
        many = len(changed) > 1
        msg = (
            f"{len(changed)} {'files are' if many else 'file is'} missing from {run_dir} or "
            f"{'differ from their' if many else 'differs from its'} SHA-256 in manifest.json, for example: "
            f"{', '.join(changed[:3])}. Remake the run, or rewrite manifest.json if you changed a file on purpose."
        )
        raise RuntimeError(msg)
    return manifest


def recorded(mapping: dict, *keys: str) -> str:
    """Return a nested entry of a run record as text, or 'not recorded'."""
    for key in keys:
        if not isinstance(mapping, dict) or key not in mapping:
            return "not recorded"
        mapping = mapping[key]
    return str(mapping)


# ---------------------------------------------------------------------------
# Daily forecasts: one row per method, split and forecast day
# ---------------------------------------------------------------------------

SPLIT_COLUMNS = ("split", "cutoff", "forecast_start", "forecast_end")
PREDICTION_COLUMNS = ("split", "method", "h", "timestamp", "actual", "forecast")


def validate_splits(
    splits: pd.DataFrame,
    horizon: int,
    final_cutoff: str | pd.Timestamp,
    *,
    n_dev_cutoffs: int | None = None,
    seq_len: int | None = None,
) -> pd.DataFrame:
    """Check inputs/splits.csv against the experiment and return it with parsed dates.

    The expected splits are derived from the configuration, not from the file: ``dev1`` to ``devN`` then
    ``holdout``, with the holdout cutoff at ``final_cutoff`` and each earlier cutoff ``horizon`` days before the
    next, so the forecast windows tile the calendar without overlap or gaps.
    ``n_dev_cutoffs`` (``experiment.n_dev_cutoffs``) fixes N when the run records it, so a split dropped together
    with its predictions is still caught.
    Each split forecasts the ``horizon`` days after its cutoff, and with ``seq_len`` its input window starts
    ``seq_len - 1`` days before the cutoff.
    """
    missing = [column for column in SPLIT_COLUMNS if column not in splits.columns]
    if missing:
        msg = f"inputs/splits.csv lacks the column(s) {', '.join(missing)}."
        raise M5RunError(msg)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        msg = f"inputs/configs.json: experiment.horizon must be a positive whole number of days, not {horizon!r}."
        raise M5RunError(msg)
    frame = splits.copy()
    for column in SPLIT_COLUMNS[1:]:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
        if frame[column].isna().any():
            split = frame.loc[frame[column].isna(), "split"].iloc[0]
            msg = f"inputs/splits.csv: split {split} has no valid {column} date."
            raise M5RunError(msg)
    names = frame["split"].astype(str)
    duplicated = names[names.duplicated()]
    if len(duplicated):
        msg = f"inputs/splits.csv lists split {duplicated.iloc[0]} more than once."
        raise M5RunError(msg)
    if len(frame) < 2 or names.iloc[-1] != "holdout" or (names.iloc[:-1] == "holdout").any():
        msg = "inputs/splits.csv must list at least one development split and end with exactly one 'holdout' split."
        raise M5RunError(msg)
    if not frame["cutoff"].is_monotonic_increasing or frame["cutoff"].duplicated().any():
        msg = "inputs/splits.csv: cutoffs must be distinct and in date order, with the holdout last."
        raise M5RunError(msg)
    n_dev = len(frame) - 1
    if n_dev_cutoffs is not None and n_dev != n_dev_cutoffs:
        msg = (
            f"inputs/splits.csv lists {n_dev} development split(s), but experiment.n_dev_cutoffs in "
            f"inputs/configs.json is {n_dev_cutoffs}."
        )
        raise M5RunError(msg)
    expected_names = [f"dev{i}" for i in range(1, n_dev + 1)] + ["holdout"]
    if list(names) != expected_names:
        msg = f"inputs/splits.csv lists the splits {list(names)}; expected {expected_names} in that order."
        raise M5RunError(msg)
    final = pd.Timestamp(final_cutoff)
    for position, row in enumerate(frame.itertuples(index=False)):
        expected = final - pd.Timedelta(days=horizon * (n_dev - position))
        if row.cutoff != expected:
            msg = (
                f"inputs/splits.csv: split {row.split} has cutoff {row.cutoff:%Y-%m-%d}, but with the final cutoff "
                f"{final:%Y-%m-%d} and cutoffs {horizon} days apart it should be {expected:%Y-%m-%d}."
            )
            raise M5RunError(msg)
    if seq_len is not None:
        if "input_window_start" not in frame.columns:
            msg = "inputs/splits.csv lacks the column input_window_start."
            raise M5RunError(msg)
        starts = pd.to_datetime(frame["input_window_start"], errors="coerce")
        expected_starts = frame["cutoff"] - pd.Timedelta(days=seq_len - 1)
        off = frame[starts != expected_starts]
        if len(off):
            row = off.iloc[0]
            msg = (
                f"inputs/splits.csv: split {row.split} has input_window_start {row.input_window_start}, but a "
                f"{seq_len}-day input window up to {row.cutoff:%Y-%m-%d} starts {expected_starts[off.index[0]]:%Y-%m-%d}."
            )
            raise M5RunError(msg)
    for row in frame.itertuples(index=False):
        first, last = row.cutoff + pd.Timedelta(days=1), row.cutoff + pd.Timedelta(days=horizon)
        if row.forecast_start != first or row.forecast_end != last:
            msg = (
                f"inputs/splits.csv: split {row.split} forecasts {row.forecast_start:%Y-%m-%d} to "
                f"{row.forecast_end:%Y-%m-%d}, but {horizon} days after its cutoff {row.cutoff:%Y-%m-%d} run from "
                f"{first:%Y-%m-%d} to {last:%Y-%m-%d}."
            )
            raise M5RunError(msg)
    return frame


def validate_predictions(
    predictions: pd.DataFrame,
    splits: pd.DataFrame,
    sales: pd.Series,
    horizon: int,
    methods: tuple[str, ...] = METHODS,
) -> pd.DataFrame:
    """Check predictions/predictions.csv against the expected grid and return it sorted.

    ``splits`` comes from :func:`validate_splits`; ``sales`` is the daily series indexed by date.
    Every method in ``methods`` needs exactly one row per split and forecast day ``h`` (1 to ``horizon``), dated
    ``cutoff + h`` days, with a finite forecast and the actual equal to that day's sales.
    The result is sorted by split (in splits.csv order), method (in ``methods`` order) and ``h``, so every method
    is compared on the same days in the same order.
    """
    name = "predictions/predictions.csv"
    missing = [column for column in PREDICTION_COLUMNS if column not in predictions.columns]
    if missing:
        msg = f"{name} lacks the column(s) {', '.join(missing)}."
        raise M5RunError(msg)
    frame = predictions[list(PREDICTION_COLUMNS)].copy()
    frame["split"] = frame["split"].astype(str)
    frame["method"] = frame["method"].astype(str)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    for column in ("h", "actual", "forecast"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    def where(row) -> str:
        day = f"{row.timestamp:%Y-%m-%d}" if pd.notna(row.timestamp) else "an undated row"
        return f"{row.method} on {row.split}, {day} (h={row.h})"

    unknown_split = frame[~frame["split"].isin(splits["split"])]
    if len(unknown_split):
        msg = f"{name}: {where(unknown_split.iloc[0])} belongs to no split in inputs/splits.csv."
        raise M5RunError(msg)
    unknown_method = frame[~frame["method"].isin(methods)]
    if len(unknown_method):
        msg = f"{name}: {where(unknown_method.iloc[0])} uses a method outside {', '.join(methods)}."
        raise M5RunError(msg)
    bad_date = frame[frame["timestamp"].isna()]
    if len(bad_date):
        msg = f"{name}: {where(bad_date.iloc[0])} has no valid timestamp."
        raise M5RunError(msg)
    bad_h = frame[~frame["h"].between(1, horizon) | (frame["h"] % 1 != 0)]
    if len(bad_h):
        msg = f"{name}: {where(bad_h.iloc[0])} has a forecast day h outside the whole numbers 1 to {horizon}."
        raise M5RunError(msg)
    frame["h"] = frame["h"].astype(int)
    for keys in (["split", "method", "h"], ["split", "method", "timestamp"]):
        duplicated = frame[frame.duplicated(keys, keep=False)]
        if len(duplicated):
            msg = f"{name}: {where(duplicated.iloc[0])} appears more than once (key {', '.join(keys)})."
            raise M5RunError(msg)
    cutoffs = splits.set_index("split")["cutoff"]
    expected_day = frame["split"].map(cutoffs) + pd.to_timedelta(frame["h"], unit="D")
    off = frame[frame["timestamp"] != expected_day]
    if len(off):
        row = off.iloc[0]
        msg = (
            f"{name}: {where(row)} should be dated {expected_day.loc[off.index[0]]:%Y-%m-%d}, "
            f"{row.h} days after the {row.split} cutoff {cutoffs[row.split]:%Y-%m-%d}."
        )
        raise M5RunError(msg)
    grid = pd.MultiIndex.from_product(
        [list(splits["split"]), list(methods), range(1, horizon + 1)], names=["split", "method", "h"]
    )
    absent = grid.difference(pd.MultiIndex.from_frame(frame[["split", "method", "h"]]))
    if len(absent):
        split, method, h = absent[0]
        day = cutoffs[split] + pd.Timedelta(days=h)
        msg = (
            f"{name} lacks {len(absent)} forecast(s), for example {method} on {split}, {day:%Y-%m-%d} (h={h}). "
            f"Every method needs all {horizon} days of every split."
        )
        raise M5RunError(msg)
    for column in ("forecast", "actual"):
        bad = frame[~np.isfinite(frame[column].to_numpy(dtype=float))]
        if len(bad):
            msg = f"{name}: {where(bad.iloc[0])} has a {column} that is not a finite number."
            raise M5RunError(msg)
    daily = sales.reindex(frame["timestamp"]).to_numpy(dtype=float)
    unseen = frame[np.isnan(daily)]
    if len(unseen):
        msg = f"{name}: {where(unseen.iloc[0])} falls on a day the daily series has no sales for."
        raise M5RunError(msg)
    wrong = frame[~np.isclose(frame["actual"].to_numpy(dtype=float), daily, rtol=0, atol=1e-9)]
    if len(wrong):
        row = wrong.iloc[0]
        msg = (
            f"{name}: {where(row)} has actual {row.actual:g}, but the daily series sold "
            f"{sales.loc[row.timestamp]:g} units that day."
        )
        raise M5RunError(msg)
    order = {"split": list(splits["split"]), "method": list(methods)}
    for column, values in order.items():
        frame[column] = pd.Categorical(frame[column], categories=values, ordered=True)
    frame = frame.sort_values(["split", "method", "h"]).reset_index(drop=True)
    for column in order:
        frame[column] = frame[column].astype(str)
    return frame


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Total absolute error over total units sold, as a fraction."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if not actual.sum() > 0:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / actual.sum())


def check_selection(
    selection: dict,
    experiment: dict,
    dev_predictions: pd.DataFrame,
    first_holdout_call: str | pd.Timestamp,
) -> str:
    """Recompute the recorded method choice from the validated development forecasts and return it.

    The candidates and their tie-break order must equal ``experiment.selection_candidates``; the chosen method has
    the lowest pooled development WAPE, ties going to the earlier candidate; any recorded pooled WAPE must equal
    the recomputed one; and the choice must be written before the first holdout forecast started.
    """
    name = "metrics/selection.json"
    candidates = selection.get("candidates")
    configured = experiment.get("selection_candidates")
    if not candidates or candidates != configured:
        msg = (
            f"{name}: candidates {candidates} differ from experiment.selection_candidates {configured} in "
            "inputs/configs.json; both give the tie-break order."
        )
        raise M5RunError(msg)
    if len(set(candidates)) != len(candidates):
        msg = f"{name}: candidates {candidates} lists a method twice."
        raise M5RunError(msg)
    pooled = {}
    for method in candidates:
        rows = dev_predictions[dev_predictions["method"] == method]
        if rows.empty:
            msg = f"{name}: candidate {method} has no development forecasts in predictions/predictions.csv."
            raise M5RunError(msg)
        pooled[method] = wape(rows["actual"], rows["forecast"])
        if not np.isfinite(pooled[method]):
            raise M5RunError("Pooled development WAPE selection is undefined: total development sales are zero.")
    for method, value in (selection.get("pooled_dev_wape") or {}).items():
        if method not in pooled or not math.isclose(value, pooled[method], rel_tol=1e-9, abs_tol=1e-12):
            msg = (
                f"{name}: recorded pooled development WAPE {value!r} for {method} differs from "
                f"{pooled.get(method)!r} recomputed from predictions/predictions.csv."
            )
            raise M5RunError(msg)
    chosen = min(candidates, key=lambda method: (pooled[method], candidates.index(method)))
    if selection.get("selected") != chosen:
        msg = (
            f"{name}: selected {selection.get('selected')!r}, but {chosen} has the lowest pooled development "
            f"WAPE ({100 * pooled[chosen]:.2f}%) under the recorded tie-break order."
        )
        raise M5RunError(msg)
    decided, started = parse_utc_times(
        [selection.get("decided_utc"), first_holdout_call], "selection/holdout timestamps"
    )
    if pd.isna(decided) or pd.isna(started) or not decided < started:
        msg = (
            f"{name}: the choice was recorded at {selection.get('decided_utc')}, not before the first holdout "
            f"forecast started ({first_holdout_call})."
        )
        raise M5RunError(msg)
    return chosen


# ---------------------------------------------------------------------------
# Explanation bundles: is this the explanation of the forecast shown?
# ---------------------------------------------------------------------------


BUNDLE_FILES = ("explanation.json",)


def bundle_reads(run_dir: Path, bundle: str) -> list[str]:
    folder = Path(run_dir) / "interpretability" / bundle
    name = "explanation.json" if (folder / "explanation.json").is_file() else "forecast.csv"
    return [f"interpretability/{bundle}/{name}"]


@dataclass(frozen=True)
class Explanation:
    """A validated SDK explanation bundle.

    ``forecast`` is the bundle's sales forecast by date; ``arrays`` holds the ``explanation`` block of
    explanation.json, or None for a bundle that has no explanation.json.
    """

    name: str
    forecast: pd.Series
    arrays: dict | None


def _forecast_series(records: Any, target: str, source: str, horizon: int) -> pd.Series:
    column = f"{target}_forecast"
    frame = pd.DataFrame(records) if isinstance(records, list) else pd.DataFrame()
    if frame.empty or "timestamp" not in frame.columns or column not in frame.columns:
        msg = f"{source}: the forecast must list 'timestamp' and '{column}' for each forecast day."
        raise M5RunError(msg)
    days = pd.to_datetime(frame["timestamp"], errors="coerce")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if len(frame) != horizon:
        msg = f"{source}: the forecast has {len(frame)} days, not the configured horizon of {horizon}."
        raise M5RunError(msg)
    if days.isna().any() or not days.is_monotonic_increasing or days.duplicated().any():
        msg = f"{source}: the forecast dates must be {horizon} valid, distinct days in date order."
        raise M5RunError(msg)
    if not np.isfinite(values).all():
        day = days[~np.isfinite(values)].iloc[0]
        msg = f"{source}: the forecast for {day:%Y-%m-%d} is not a finite number."
        raise M5RunError(msg)
    return pd.Series(values, index=pd.DatetimeIndex(days, name="timestamp"), name=column)


def check_same_forecast(forecast: pd.Series, reference: pd.Series, source: str, reference_name: str) -> float:
    """Require the same date sequence and gaps below :data:`UNIT_TOLERANCE`; return the largest gap."""
    if not forecast.index.equals(reference.index):
        diff = forecast.index.symmetric_difference(reference.index)
        first = f", for example {diff[0]:%Y-%m-%d}" if len(diff) else " (same days in another order)"
        msg = f"{source}: the forecast dates differ from {reference_name}{first}."
        raise M5RunError(msg)
    gaps = np.abs(forecast.to_numpy(dtype=float) - reference.to_numpy(dtype=float))
    if not (gaps < UNIT_TOLERANCE).all():
        worst = int(np.argmax(gaps))
        msg = (
            f"{source}: the forecast for {forecast.index[worst]:%Y-%m-%d} is {forecast.iloc[worst]:.4f}, "
            f"{gaps[worst]:.4f} units from {reference_name} ({reference.iloc[worst]:.4f}); the limit is "
            f"{UNIT_TOLERANCE} units."
        )
        raise M5RunError(msg)
    return float(gaps.max())


def _matrix(block: dict, key: str, shape: tuple[int, int], source: str) -> np.ndarray:
    if key not in block or block[key] is None:
        msg = f"{source}: explanation.{key} is missing."
        raise M5RunError(msg)
    try:
        array = np.asarray(block[key], dtype=float)
    except (TypeError, ValueError) as error:
        raise M5RunError(f"{source}: explanation.{key} must contain numeric arrays.") from error
    if array.shape != shape:
        msg = f"{source}: explanation.{key} has shape {array.shape}, expected {shape}."
        raise M5RunError(msg)
    return array


def _check_table(path: Path, array: np.ndarray, label: str, rows: list[str], source: str) -> None:
    """Check an SDK CSV table (one labelled row per entry, columns horizon_0, ...) against its JSON array."""
    table = pd.read_csv(path)
    columns = [f"horizon_{h}" for h in range(array.shape[1])]
    if label not in table.columns or list(table.columns[1:]) != columns:
        msg = f"{source}: {path.name} must have a '{label}' column then {columns[0]} to {columns[-1]}."
        raise M5RunError(msg)
    if [str(value) for value in table[label]] != rows:
        msg = f"{source}: {path.name} lists {list(table[label])}, expected {rows} in that order."
        raise M5RunError(msg)
    values = table[columns].to_numpy(dtype=float)
    close = np.isclose(values, array, rtol=ARRAY_RTOL, atol=ARRAY_ATOL)
    if not close.all():
        row, column = np.argwhere(~close)[0]
        msg = (
            f"{source}: {path.name} {rows[row]}, {columns[column]} is {values[row, column]!r} but explanation.json "
            f"holds {array[row, column]!r}."
        )
        raise M5RunError(msg)


def load_explanation(
    bundle_dir: Path,
    *,
    target: str,
    channels: list[str],
    horizon: int,
    reference: pd.Series,
    reference_name: str = "the Kumo direct holdout forecast in predictions/predictions.csv",
    require_json: bool = True,
    output_aware: bool | None = None,
) -> Explanation:
    """Validate one explanation bundle against the forecast it should explain and return it.

    JSON owns the forecast and explanation arrays. The legacy with_darr_context
    bundle may use forecast.csv only when its JSON is absent. Redundant CSVs are unused.
    ``output_aware`` (True or False) also requires the channel view the bundle was made with, from its
    ``feature_axis.method``, so two bundles swapped on disk are caught even when their forecasts are identical.
    """
    bundle_dir = Path(bundle_dir)
    source = f"interpretability/{bundle_dir.name}"
    json_path = bundle_dir / "explanation.json"
    if not json_path.is_file():
        if require_json or bundle_dir.name != "with_darr_context":
            raise M5RunError(f"{source} lacks explanation.json.")
        csv = pd.read_csv(bundle_dir / "forecast.csv", float_precision="round_trip")
        forecast = _forecast_series(csv.to_dict(orient="records"), target, source, horizon)
        check_same_forecast(forecast, reference, f"{source}/forecast.csv", reference_name)
        return Explanation(bundle_dir.name, forecast, None)

    source_json = f"{source}/explanation.json"
    payload = _load_json(json_path, source_json)
    saved_target = (payload.get("metadata") or {}).get("target_column")
    if saved_target != target:
        msg = f"{source_json}: explains target {saved_target!r}, not {target!r}."
        raise M5RunError(msg)
    json_forecast = _forecast_series(payload.get("forecast"), target, source_json, horizon)
    check_same_forecast(json_forecast, reference, source_json, reference_name)

    block = payload.get("explanation")
    if not isinstance(block, dict):
        msg = f"{source_json} has no 'explanation' block."
        raise M5RunError(msg)
    n_channels = len(channels)
    baseline = _matrix(block, "baseline_forecast", (n_channels, horizon), source_json)
    scores = np.asarray(block.get("lag_horizon_scores"), dtype=float)
    if scores.ndim != 2 or scores.shape[1] != horizon or scores.shape[0] < 1:
        msg = f"{source_json}: explanation.lag_horizon_scores has shape {scores.shape}, expected (K, {horizon})."
        raise M5RunError(msg)
    n_lags = scores.shape[0]
    attributions = _matrix(block, "lag_horizon_attributions", (n_lags, horizon), source_json)
    for key, array in (("lag_horizon_scores", scores), ("lag_horizon_attributions", attributions)):
        if not np.isfinite(array).all():
            lag, h = np.argwhere(~np.isfinite(array))[0]
            msg = f"{source_json}: explanation.{key} is not finite for lag {lag}, horizon {h}."
            raise M5RunError(msg)
    shapes = block.get("shapes") or {}
    declared = (shapes.get("C_channels"), shapes.get("H_horizon"), shapes.get("K_lags"))
    if declared != (n_channels, horizon, n_lags):
        msg = f"{source_json}: explanation.shapes {declared} differ from (channels, horizon, lags) {(n_channels, horizon, n_lags)}."
        raise M5RunError(msg)
    if not np.isfinite(baseline).all():
        msg = f"{source_json}: explanation.baseline_forecast holds values that are not finite."
        raise M5RunError(msg)

    feature_axis = block.get("feature_axis") or {}
    label_lists = {
        "feature_axis.embedding_stability.channel_labels": (feature_axis.get("embedding_stability") or {}).get(
            "channel_labels"
        ),
        "integrated_gradients.channel_labels": (block.get("integrated_gradients") or {}).get("channel_labels"),
    }
    for key, labels in label_lists.items():
        if labels is not None and list(labels) != list(channels):
            msg = f"{source_json}: {key} is {labels}, expected the run's inputs {channels} in that order."
            raise M5RunError(msg)
    if output_aware is not None:
        method = feature_axis.get("method")
        if (method == OUTPUT_AWARE_METHOD) != output_aware:
            wanted = "the output-aware" if output_aware else "the latent"
            msg = (
                f"{source_json}: feature_axis.method is {method!r}, so this is not {wanted} view this bundle's "
                f"name promises (output-aware bundles report {OUTPUT_AWARE_METHOD!r}); were two bundles swapped?"
            )
            raise M5RunError(msg)
    if n_channels > 1:
        channel_matrix = _matrix(feature_axis, "channel_horizon_attributions", (n_channels, horizon), source_json)
        if not np.isfinite(channel_matrix).all():
            msg = f"{source_json}: feature_axis.channel_horizon_attributions holds values that are not finite."
            raise M5RunError(msg)
    if block.get("flow_magnitudes") is not None:
        flow = np.asarray(block["flow_magnitudes"], dtype=float)
        if flow.ndim != 1 or not np.isfinite(flow).all():
            raise M5RunError(f"{source_json}: flow_magnitudes must be finite and one dimensional.")
    for key, value in (
        ("latent_trajectory", block.get("latent_trajectory")),
        ("feature_axis.per_channel_flow", feature_axis.get("per_channel_flow")),
    ):
        if value is not None:
            array = np.asarray(value, dtype=float)
            if key.endswith("per_channel_flow") and array.ndim == 2:
                array = array[~np.isnan(array).all(axis=1)]
            if array.ndim != 2 or not np.isfinite(array).all():
                raise M5RunError(f"{source_json}: {key} must be a finite matrix.")
            if key.endswith("per_channel_flow") and array.shape[1] != n_channels:
                raise M5RunError(f"{source_json}: {key} has the wrong channel dimension.")
    ig = block.get("integrated_gradients")
    if ig is not None:
        labels = ig.get("channel_labels")
        if labels != channels:
            raise M5RunError(f"{source_json}: integrated_gradients.channel_labels differ from inputs.")
        try:
            attribution = np.asarray(ig.get("attribution"), dtype=float)
            shares = np.asarray(ig.get("channel_abs_share"), dtype=float)
        except (TypeError, ValueError) as error:
            raise M5RunError(
                f"{source_json}: integrated_gradients.attribution/channel_abs_share must be numeric."
            ) from error
        if (
            attribution.ndim != 2
            or attribution.shape[0] != n_channels
            or attribution.shape[1] < n_lags
            or not np.isfinite(attribution).all()
        ):
            raise M5RunError(f"{source_json}: integrated_gradients.attribution must be finite [channels, input days].")
        effects = np.abs(attribution).sum(axis=1)
        expected = effects / effects.sum() if effects.sum() > 1e-12 else np.zeros(n_channels)
        if (
            shares.shape != (n_channels,)
            or not np.isfinite(shares).all()
            or not np.allclose(shares, expected, rtol=1e-6, atol=1e-9)
        ):
            raise M5RunError(f"{source_json}: integrated_gradients.channel_abs_share disagrees with attribution.")
    return Explanation(bundle_dir.name, json_forecast, block)


def check_lag_scores(long: pd.DataFrame, block: dict, source: str) -> None:
    """Check lag_horizon_long.csv: one row per (lag, horizon), with the JSON's scores and attributions."""
    scores = np.asarray(block["lag_horizon_scores"], dtype=float)
    attributions = np.asarray(block["lag_horizon_attributions"], dtype=float)
    n_lags, horizon = scores.shape
    needed = {"lag", "horizon", "score", "attribution"}
    if not needed <= set(long.columns):
        msg = f"{source}: lag_horizon_long.csv needs the columns {', '.join(sorted(needed))}."
        raise M5RunError(msg)
    keys = pd.MultiIndex.from_frame(long[["lag", "horizon"]])
    expected = pd.MultiIndex.from_product([range(n_lags), range(horizon)], names=["lag", "horizon"])
    if keys.has_duplicates or not keys.sort_values().equals(expected):
        msg = (
            f"{source}: lag_horizon_long.csv must hold each lag 0 to {n_lags - 1} with each horizon 0 to "
            f"{horizon - 1} exactly once."
        )
        raise M5RunError(msg)
    for column, array in (("score", scores), ("attribution", attributions)):
        table = long.pivot(index="lag", columns="horizon", values=column).to_numpy(dtype=float)
        close = np.isclose(table, array, rtol=ARRAY_RTOL, atol=ARRAY_ATOL)
        if not close.all():
            lag, h = np.argwhere(~close)[0]
            msg = (
                f"{source}: lag_horizon_long.csv {column} for lag {lag}, horizon {h} is {table[lag, h]!r} but "
                f"explanation.json holds {array[lag, h]!r}."
            )
            raise M5RunError(msg)


# ---------------------------------------------------------------------------
# Units: model units or sales units
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetTransform:
    """How the SDK turns the target's scaled model output into sales units: ``sales = scaled * scale + mean``."""

    target: str
    mean: float
    scale: float


def target_transform_from_standardizer(standardizer: Any, target: str, n_channels: int) -> dict:
    """Return the ``target_transform`` record for inputs/configs.json, for a run generator to save.

    ``standardizer`` is the SDK ``Standardizer`` that ``perform_forecasting`` uses, as returned by
    ``sdk.forecasting._load_standardizer_artifact(standardizer_pkl)``: float32 ``mean`` and ``std`` (with stds
    below 1e-8 already set to 1) and ``eps``.
    The SDK applies ``inverse(x) = x * (std + eps) + mean`` to an ``[L, n_channels]`` array whose channel 0 is
    the target, so ``mean`` and ``std`` broadcast against ``(1, n_channels)`` exactly as they do here.
    The values are checked against the standardizer's own ``inverse`` before they are returned.

    Loading a standardizer runs ``joblib.load``, which can execute code from the file it opens, so:

    - call this only in the environment that generates the run, on the standardizer file that came with the
      checkpoint recorded under ``models`` in inputs/configs.json (repo, revision and SHA-256 verified), that is,
      the file ``perform_forecasting`` itself loads;
    - never load a ``.pkl`` or joblib file from a shared run folder or any other source;
    - the CPU notebooks never load model artifacts: they read only the JSON numbers this function returns.

    ``_load_standardizer_artifact`` is a private SDK helper and may change between SDK versions.
    """
    mean = np.broadcast_to(np.asarray(standardizer.mean), (1, n_channels))
    scale = np.broadcast_to(np.asarray(standardizer.std) + standardizer.eps, (1, n_channels))
    record = {"target": target, "mean": float(mean[0, 0]), "scale": float(scale[0, 0])}
    probe = np.array([[0.0] * n_channels, [1.0] * n_channels], dtype=np.float32)
    inverse = np.asarray(standardizer.inverse(probe), dtype=float)[:, 0]
    expected = np.array([record["mean"], record["mean"] + record["scale"]])
    if not np.allclose(inverse, expected, rtol=1e-6, atol=1e-6):
        msg = f"target_transform {record} does not match the standardizer's inverse {inverse.tolist()}."
        raise M5RunError(msg)
    return record


def read_target_transform(configs: dict, target: str) -> TargetTransform | None:
    """Return the optional ``target_transform`` of inputs/configs.json, or None for a run that lacks it."""
    if "target_transform" not in configs:
        return None
    record = configs["target_transform"]
    name = "inputs/configs.json: target_transform"
    if not isinstance(record, dict) or set(record) != {"target", "mean", "scale"}:
        msg = f"{name} must be an object with exactly 'target', 'mean' and 'scale'."
        raise M5RunError(msg)
    if record["target"] != target:
        msg = f"{name} describes {record['target']!r}, not the forecast target {target!r}."
        raise M5RunError(msg)
    values = {}
    for key in ("mean", "scale"):
        value = record[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            msg = f"{name}.{key} must be a finite number, not {value!r}."
            raise M5RunError(msg)
        values[key] = float(value)
    if values["scale"] <= 0:
        msg = f"{name}.scale must be positive, not {values['scale']!r}."
        raise M5RunError(msg)
    return TargetTransform(target, values["mean"], values["scale"])


def check_target_transform(transform: TargetTransform, scaled: np.ndarray, forecast: pd.Series) -> float:
    """Rebuild the sales forecast from the scaled baseline; return the largest gap, below :data:`UNIT_TOLERANCE`."""
    rebuilt = np.asarray(scaled, dtype=float) * transform.scale + transform.mean
    if rebuilt.shape != (len(forecast),):
        msg = f"target_transform check: {rebuilt.shape} scaled values for {len(forecast)} forecast days."
        raise M5RunError(msg)
    gaps = np.abs(rebuilt - forecast.to_numpy(dtype=float))
    if not (gaps < UNIT_TOLERANCE).all():
        worst = int(np.argmax(gaps))
        msg = (
            f"inputs/configs.json: target_transform (mean {transform.mean}, scale {transform.scale}) does not "
            f"reproduce the explained forecast: on {forecast.index[worst]:%Y-%m-%d} it gives {rebuilt[worst]:.4f} "
            f"against {forecast.iloc[worst]:.4f}, {gaps[worst]:.4f} units apart (limit {UNIT_TOLERANCE})."
        )
        raise M5RunError(msg)
    return float(gaps.max())


def parse_utc_times(values, source="timestamps"):
    """Parse individually so mixed ISO precision and legacy UTC dates agree."""
    try:
        result = pd.DatetimeIndex([pd.to_datetime(value, utc=True, errors="raise") for value in values])
        if result.isna().any():
            raise ValueError("missing timestamp")
        return result
    except (ValueError, TypeError) as error:
        raise M5RunError(f"{source}: invalid or missing UTC timestamp.") from error


def first_holdout_start(calls):
    required = {"holdout:kumo_direct", "holdout:kumo_darr", "holdout:kumo_direct_sales_only"}
    if not required.issubset(set(calls["call"])):
        raise M5RunError("logs/sdk_calls.csv: missing required holdout calls.")
    return parse_utc_times(calls.loc[calls["call"].isin(required), "started_utc"], "holdout started_utc").min()


def validate_daily_history(frame, channels):
    """Validate a continuous daily series and finite model channels."""
    frame = frame.copy()
    try:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
        dates = pd.DatetimeIndex(frame["timestamp"])
        values = frame[channels].to_numpy(dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise M5RunError("daily history: invalid timestamp or expected channel.") from error
    if len(dates) == 0 or dates.isna().any() or dates.has_duplicates or not dates.equals(dates.normalize()):
        raise M5RunError("daily history: dates must be unique valid daily dates.")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    dates = pd.DatetimeIndex(frame["timestamp"])
    if not dates.equals(pd.date_range(dates[0], dates[-1], freq="D")) or not np.isfinite(values).all():
        raise M5RunError("daily history: missing date or nonfinite channel value.")
    return frame


def _validate_history_slice(frame, history, channels, cutoff):
    checked = validate_daily_history(frame, channels)
    dates = pd.DatetimeIndex(checked["timestamp"])
    if (dates > pd.Timestamp(cutoff)).any():
        raise M5RunError("model input/context: future date after cutoff.")
    expected = history.set_index("timestamp").reindex(dates)[channels].to_numpy(dtype=float)
    if not np.allclose(checked[channels].to_numpy(dtype=float), expected, rtol=0, atol=1e-9):
        raise M5RunError("model input/context: channel values differ from daily history.")
    return checked


def validate_model_input(frame, history, channels, cutoff, seq_len):
    checked = _validate_history_slice(frame, history, channels, cutoff)
    if not pd.DatetimeIndex(pd.to_datetime(frame["timestamp"])).is_monotonic_increasing:
        raise M5RunError("model_input: dates must be in supplied chronological order.")
    if len(checked) < seq_len or checked["timestamp"].iloc[-1] != pd.Timestamp(cutoff):
        raise M5RunError("model_input: expected seq_len days ending at cutoff.")
    return checked.tail(seq_len).reset_index(drop=True)


def validate_darr_context(frame, history, channels, cutoff):
    return _validate_history_slice(frame, history, channels, cutoff)


def darr_memory_windows(context, seq_len, horizon, model_horizon=None, stride=None):
    """Slice the sorted, validated context with the SDK's positional window contract."""
    continuation = max(model_horizon or horizon, horizon)
    stride = stride or continuation
    if stride < 1 or seq_len < 1 or horizon < 1:
        raise M5RunError("DARR window lengths and stride must be positive.")
    windows = [
        context.iloc[start + seq_len : start + seq_len + horizon].copy()
        for start in range(0, len(context) - seq_len - continuation + 1, stride)
    ]
    if not windows:
        raise M5RunError("DARR context has no complete memory windows.")
    return windows
