# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic regression tests for the checks the M5 example notebooks share (examples/m5_run.py)."""

import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from examples import m5_run
from examples.m5_run import M5RunError

H = 4  # forecast days
L = 10  # input days
N_DEV = 2
TARGET = "sales"
CHANNELS = [TARGET, "sell_price", "is_event"]
K = 3  # explained days
FINAL_CUTOFF = pd.Timestamp("2024-03-20")
MEAN, SCALE = 5.0, 3.0


# ---------------------------------------------------------------------------
# A small synthetic run folder that satisfies the contract
# ---------------------------------------------------------------------------


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _splits() -> pd.DataFrame:
    cutoffs = [FINAL_CUTOFF - pd.Timedelta(days=H * (N_DEV - i)) for i in range(N_DEV + 1)]
    return pd.DataFrame(
        {
            "split": [f"dev{i}" for i in range(1, N_DEV + 1)] + ["holdout"],
            "cutoff": [f"{c:%Y-%m-%d}" for c in cutoffs],
            "input_window_start": [f"{c - pd.Timedelta(days=L - 1):%Y-%m-%d}" for c in cutoffs],
            "forecast_start": [f"{c + pd.Timedelta(days=1):%Y-%m-%d}" for c in cutoffs],
            "forecast_end": [f"{c + pd.Timedelta(days=H):%Y-%m-%d}" for c in cutoffs],
        }
    )


def _sales() -> pd.Series:
    days = pd.date_range("2024-01-01", FINAL_CUTOFF + pd.Timedelta(days=H), freq="D")
    values = 20 + 5 * np.sin(np.arange(len(days)) * 2 * np.pi / 7)
    return pd.Series(np.round(values), index=pd.DatetimeIndex(days, name="timestamp"), name="sales")


def _predictions(sales: pd.Series) -> pd.DataFrame:
    rows = []
    offsets = {"seasonal_naive": 3.0, "kumo_direct": 2.0, "kumo_darr": 1.0, "kumo_direct_sales_only": 2.5}
    for split in _splits().itertuples(index=False):
        cutoff = pd.Timestamp(split.cutoff)
        for method, offset in offsets.items():
            for h in range(1, H + 1):
                day = cutoff + pd.Timedelta(days=h)
                actual = float(sales[day])
                forecast = actual + offset * (1 if h % 2 else -1) + 0.1 * h
                rows.append([split.split, method, h, f"{day:%Y-%m-%d}", actual, forecast])
    return pd.DataFrame(rows, columns=["split", "method", "h", "timestamp", "actual", "forecast"])


def _bundle(folder, forecast: pd.Series, *, output_aware: bool, rng: np.random.Generator) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    scaled = (forecast.to_numpy() - MEAN) / SCALE
    baseline = np.vstack([scaled] + [rng.normal(size=H) for _ in CHANNELS[1:]])
    scores = np.cumsum(rng.uniform(0.1, 1.0, size=(K, H)), axis=0)
    attributions = np.exp(scores) / np.exp(scores).sum(axis=0)
    channel = rng.uniform(0.0, 1.0, size=(len(CHANNELS), H))
    if output_aware:
        channel[0] = 0.0
    flow = rng.uniform(0.0, 1.0, size=L + H - 1)
    records = [{"timestamp": f"{day:%Y-%m-%dT%H:%M:%S}", f"{TARGET}_forecast": float(v)} for day, v in forecast.items()]
    payload = {
        "metadata": {"target_column": TARGET, "timestamp_column": "timestamp"},
        "forecast": records,
        "explanation": {
            "shapes": {"C_channels": len(CHANNELS), "H_horizon": H, "K_lags": K},
            "baseline_forecast": baseline.tolist(),
            "lag_horizon_scores": scores.tolist(),
            "lag_horizon_attributions": attributions.tolist(),
            "feature_axis": {
                "method": "target_input_jacobian" if output_aware else "jacobian",
                "channel_horizon_attributions": channel.tolist(),
                "embedding_stability": {"channel_labels": list(CHANNELS)},
            },
            "flow_magnitudes": flow.tolist(),
        },
    }
    _write_json(folder / "explanation.json", payload)
    pd.DataFrame({"timestamp": forecast.index.strftime("%Y-%m-%d"), f"{TARGET}_forecast": forecast.to_numpy()}).to_csv(
        folder / "forecast.csv", index=False
    )
    table = pd.DataFrame(channel.astype(np.float32), columns=[f"horizon_{h}" for h in range(H)])
    table.insert(0, "channel", CHANNELS)
    table.to_csv(folder / "channel_horizon_attributions.csv", index=False)
    long = [
        {"lag": j, "horizon": h, "attribution": float(attributions[j, h]), "score": float(scores[j, h])}
        for j in range(K)
        for h in range(H)
    ]
    pd.DataFrame(long).to_csv(folder / "lag_horizon_long.csv", index=False)
    pd.DataFrame({"transition_index": range(len(flow)), "flow_magnitude": flow.astype(np.float32)}).to_csv(
        folder / "semantic_flow.csv", index=False
    )


def _write_manifest(run_dir) -> None:
    files = {
        path.relative_to(run_dir).as_posix(): {"sha256": m5_run.sha256_file(path)}
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    _write_json(
        run_dir / "manifest.json", {"run_id": "synthetic", "started_utc": "2024-03-25T00:00:00Z", "files": files}
    )


@pytest.fixture
def run(tmp_path):
    """Write a valid synthetic run folder and return its path."""
    run_dir = tmp_path / "run"
    rng = np.random.default_rng(7)
    sales = _sales()
    predictions = _predictions(sales)
    splits = _splits()
    configs = {
        "experiment": {
            "series_id": "ITEM",
            "target": TARGET,
            "features": CHANNELS[1:],
            "horizon": H,
            "final_cutoff": f"{FINAL_CUTOFF:%Y-%m-%d}",
            "n_dev_cutoffs": N_DEV,
            "selection_candidates": ["seasonal_naive", "kumo_direct", "kumo_darr"],
        },
        "kumo_direct": {"seq_len": L},
        "target_transform": {"target": TARGET, "mean": MEAN, "scale": SCALE},
    }
    _write_json(run_dir / "inputs" / "configs.json", configs)
    (run_dir / "data").mkdir(parents=True)
    splits.to_csv(run_dir / "inputs" / "splits.csv", index=False)
    sales.reset_index().to_csv(run_dir / "data" / "ITEM_with_calendar.csv", index=False)
    (run_dir / "predictions").mkdir()
    predictions.to_csv(run_dir / "predictions" / "predictions.csv", index=False)
    dev = predictions[predictions["split"] != "holdout"]
    pooled = {
        m: m5_run.wape(dev.loc[dev.method == m, "actual"], dev.loc[dev.method == m, "forecast"])
        for m in configs["experiment"]["selection_candidates"]
    }
    _write_json(
        run_dir / "metrics" / "selection.json",
        {
            "candidates": configs["experiment"]["selection_candidates"],
            "selected": "kumo_darr",
            "pooled_dev_wape": pooled,
            "decided_utc": "2024-03-25T00:00:01Z",
        },
    )
    direct = predictions[(predictions.split == "holdout") & (predictions.method == "kumo_direct")]
    reference = pd.Series(direct["forecast"].to_numpy(), index=pd.to_datetime(direct["timestamp"]))
    interp = run_dir / "interpretability"
    _bundle(interp / "final_direct_latent", reference, output_aware=False, rng=rng)
    _bundle(interp / "final_direct_output_aware", reference, output_aware=True, rng=rng)
    _bundle(interp / "with_darr_context", reference, output_aware=False, rng=rng)
    _write_manifest(run_dir)
    return run_dir


def _configs(run_dir):
    return json.loads((run_dir / "inputs" / "configs.json").read_text(encoding="utf-8"))


def _load_grid(run_dir, predictions=None, splits=None, n_dev_cutoffs: int | None = N_DEV):
    splits = pd.read_csv(run_dir / "inputs" / "splits.csv") if splits is None else splits
    checked = m5_run.validate_splits(splits, H, FINAL_CUTOFF, n_dev_cutoffs=n_dev_cutoffs, seq_len=L)
    predictions = pd.read_csv(run_dir / "predictions" / "predictions.csv") if predictions is None else predictions
    return m5_run.validate_predictions(predictions, checked, _sales(), H)


def _reference(run_dir) -> pd.Series:
    grid = _load_grid(run_dir)
    direct = grid[(grid.split == "holdout") & (grid.method == "kumo_direct")]
    return direct.set_index("timestamp")["forecast"]


def _load(run_dir, bundle="final_direct_output_aware", **kwargs):
    options = {"output_aware": bundle == "final_direct_output_aware"} | kwargs
    return m5_run.load_explanation(
        run_dir / "interpretability" / bundle,
        target=TARGET,
        channels=CHANNELS,
        horizon=H,
        reference=_reference(run_dir),
        **options,
    )


def _edit_json(path, change):
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_accepts_a_complete_run(run):
    reads = ["predictions/predictions.csv", *m5_run.bundle_reads(run, "with_darr_context")]
    assert len(reads) == 2
    assert m5_run.verify_manifest(run, reads)["run_id"] == "synthetic"


def test_manifest_must_list_every_file_read(run):
    extra = run / "interpretability" / "extra.csv"
    extra.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(M5RunError, match=r"does not list 1 file.*interpretability/extra.csv"):
        m5_run.verify_manifest(run, ["interpretability/extra.csv"])


@pytest.mark.parametrize("name", ["../outside.csv", "inputs/../../outside.csv", "/etc/hostname", "escape/outside.csv"])
def test_manifest_rejects_paths_outside_the_run(run, name):
    outside = run.parent / "outside.csv"
    outside.write_text("a\n1\n", encoding="utf-8")
    if name.startswith("escape/"):
        (run / "escape").symlink_to(run.parent, target_is_directory=True)
    manifest_path = run / "manifest.json"
    _edit_json(manifest_path, lambda m: m["files"].update({name: {"sha256": m5_run.sha256_file(outside)}}))
    with pytest.raises(M5RunError, match="not a path inside the run folder"):
        m5_run.verify_manifest(run, [])


def test_manifest_rejects_a_changed_file(run):
    (run / "predictions" / "predictions.csv").write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="predictions/predictions.csv"):
        m5_run.verify_manifest(run, [])


# ---------------------------------------------------------------------------
# Forecast grid
# ---------------------------------------------------------------------------


def test_valid_grid_is_sorted_and_complete(run):
    grid = _load_grid(run)
    assert len(grid) == (N_DEV + 1) * len(m5_run.METHODS) * H
    assert list(grid["split"].unique()) == ["dev1", "dev2", "holdout"]
    assert list(grid["method"].unique()) == list(m5_run.METHODS)


def test_reordered_valid_predictions_give_the_same_grid(run):
    predictions = pd.read_csv(run / "predictions" / "predictions.csv")
    shuffled = predictions.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(_load_grid(run, shuffled), _load_grid(run, predictions))


def test_missing_day_is_named(run):
    predictions = pd.read_csv(run / "predictions" / "predictions.csv")
    dropped = predictions[~((predictions.split == "dev2") & (predictions.method == "kumo_darr") & (predictions.h == H))]
    with pytest.raises(M5RunError, match=r"lacks 1 forecast\(s\), for example kumo_darr on dev2, 2024-03-20 \(h=4\)"):
        _load_grid(run, dropped)


def test_missing_sales_only_split_is_caught(run):
    predictions = pd.read_csv(run / "predictions" / "predictions.csv")
    dropped = predictions[~((predictions.split == "dev1") & (predictions.method == "kumo_direct_sales_only"))]
    with pytest.raises(M5RunError, match="kumo_direct_sales_only on dev1"):
        _load_grid(run, dropped)


def test_split_removed_from_splits_and_predictions_is_caught(run):
    splits = pd.read_csv(run / "inputs" / "splits.csv")
    predictions = pd.read_csv(run / "predictions" / "predictions.csv")
    for dropped in ("dev1", "dev2"):
        fewer_splits = splits[splits.split != dropped]
        fewer_predictions = predictions[predictions.split != dropped]
        with pytest.raises(M5RunError, match="n_dev_cutoffs"):
            _load_grid(run, fewer_predictions, fewer_splits)
        # Without n_dev_cutoffs the names and the calendar still give it away.
        with pytest.raises(M5RunError, match=r"expected \['dev1', 'holdout'\]|should be"):
            _load_grid(run, fewer_predictions, fewer_splits, n_dev_cutoffs=None)


def test_overlapping_or_misdated_splits_are_caught(run):
    splits = pd.read_csv(run / "inputs" / "splits.csv")
    moved = splits.copy()
    moved.loc[0, ["cutoff", "forecast_start", "forecast_end"]] = ["2024-03-10", "2024-03-11", "2024-03-14"]
    with pytest.raises(M5RunError, match="split dev1 has cutoff 2024-03-10.*should be 2024-03-12"):
        _load_grid(run, splits=moved)
    window = splits.copy()
    window.loc[1, "input_window_start"] = "2024-01-01"
    with pytest.raises(M5RunError, match="split dev2 has input_window_start"):
        _load_grid(run, splits=window)
    renamed = splits.copy()
    renamed.loc[0, "split"] = "early"
    with pytest.raises(M5RunError, match=r"expected \['dev1', 'dev2', 'holdout'\]"):
        _load_grid(run, splits=renamed)


@pytest.mark.parametrize(
    ("change", "pattern"),
    [
        (lambda p: pd.concat([p, p.iloc[[5]]]), "appears more than once"),
        (lambda p: p.assign(h=p.h.where(p.index != 5, H + 1)), "outside the whole numbers 1 to 4"),
        (lambda p: p.assign(timestamp=p.timestamp.where(p.index != 5, "2024-01-01")), "should be dated"),
        (lambda p: p.assign(actual=p.actual.where(p.index != 5, -1.0)), "but the daily series sold"),
        (lambda p: p.assign(forecast=p.forecast.where(p.index != 5, np.nan)), "forecast that is not a finite number"),
        (lambda p: p.assign(forecast=p.forecast.where(p.index != 5, np.inf)), "forecast that is not a finite number"),
        (lambda p: p.assign(method=p.method.where(p.index != 5, "kumo_other")), "uses a method outside"),
        (lambda p: p.assign(split=p.split.where(p.index != 5, "dev9")), "belongs to no split"),
    ],
)
def test_grid_rejects_bad_rows(run, change, pattern):
    predictions = pd.read_csv(run / "predictions" / "predictions.csv")
    with pytest.raises(M5RunError, match=pattern):
        _load_grid(run, change(predictions))


# ---------------------------------------------------------------------------
# Method choice
# ---------------------------------------------------------------------------


def _selection_inputs(run):
    grid = _load_grid(run)
    selection = json.loads((run / "metrics" / "selection.json").read_text(encoding="utf-8"))
    return selection, _configs(run)["experiment"], grid[grid.split != "holdout"]


def test_selection_is_recomputed(run):
    selection, experiment, dev = _selection_inputs(run)
    assert m5_run.check_selection(selection, experiment, dev, "2024-03-25T00:00:02Z") == "kumo_darr"


@pytest.mark.parametrize(
    ("change", "pattern"),
    [
        (lambda s: s | {"selected": "kumo_direct"}, "but kumo_darr has the lowest pooled"),
        (lambda s: s | {"candidates": ["kumo_darr", "kumo_direct", "seasonal_naive"]}, "tie-break order"),
        (lambda s: s | {"pooled_dev_wape": s["pooled_dev_wape"] | {"kumo_darr": 0.5}}, "recorded pooled"),
        (lambda s: s | {"decided_utc": "2024-03-25T00:00:03Z"}, "not before the first holdout"),
    ],
)
def test_selection_rejects_inconsistent_records(run, change, pattern):
    selection, experiment, dev = _selection_inputs(run)
    with pytest.raises(M5RunError, match=pattern):
        m5_run.check_selection(change(selection), experiment, dev, "2024-03-25T00:00:02Z")


def test_selection_ties_go_to_the_earlier_candidate(run):
    _, experiment, dev = _selection_inputs(run)
    tied = dev.copy()
    tied.loc[tied.method == "kumo_direct", "forecast"] = tied.loc[tied.method == "kumo_darr", "forecast"].to_numpy()
    selection = {
        "candidates": experiment["selection_candidates"],
        "selected": "kumo_direct",
        "decided_utc": "2024-03-25",
    }
    assert m5_run.check_selection(selection, experiment, tied, "2024-03-26") == "kumo_direct"


# ---------------------------------------------------------------------------
# Explanation identity
# ---------------------------------------------------------------------------


def test_all_bundles_validate(run):
    for bundle in ("final_direct_latent", "final_direct_output_aware", "with_darr_context"):
        explanation = _load(run, bundle)
        assert explanation.arrays is not None
        assert len(explanation.forecast) == H


def test_bundle_without_json_is_accepted_only_when_optional(run):
    (run / "interpretability" / "with_darr_context" / "explanation.json").unlink()
    assert _load(run, "with_darr_context", require_json=False).arrays is None
    with pytest.raises(M5RunError, match="lacks explanation.json"):
        _load(run, "with_darr_context")


def test_altered_json_prediction_is_caught(run):
    path = run / "interpretability" / "final_direct_output_aware" / "explanation.json"
    _edit_json(path, lambda p: p["forecast"][0].update({"sales_forecast": p["forecast"][0]["sales_forecast"] + 100}))
    with pytest.raises(M5RunError, match=r"explanation.json: the forecast for 2024-03-21 is .* 100.0000 units from"):
        _load(run)


def test_altered_forecast_csv_is_compared_with_the_reference(run):
    (run / "interpretability" / "with_darr_context" / "explanation.json").unlink()
    path = run / "interpretability" / "with_darr_context" / "forecast.csv"
    frame = pd.read_csv(path)
    frame.loc[2, "sales_forecast"] += 0.01
    frame.to_csv(path, index=False)
    with pytest.raises(M5RunError, match="with_darr_context/forecast.csv: the forecast for 2024-03-23"):
        _load(run, "with_darr_context", require_json=False)


def test_shifted_date_is_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "explanation.json"
    _edit_json(
        path,
        lambda p: [
            r.update({"timestamp": f"{pd.Timestamp(r['timestamp']) + pd.Timedelta(days=1)}"}) for r in p["forecast"]
        ],
    )
    with pytest.raises(M5RunError, match="forecast dates differ"):
        _load(run, "final_direct_latent")


def test_missing_horizon_is_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "explanation.json"
    _edit_json(path, lambda p: p["forecast"].pop())
    with pytest.raises(M5RunError, match="the forecast has 3 days, not the configured horizon of 4"):
        _load(run, "final_direct_latent")


def test_swapped_bundles_with_identical_forecasts_are_caught(run):
    interp = run / "interpretability"
    (interp / "final_direct_latent").rename(interp / "tmp")
    (interp / "final_direct_output_aware").rename(interp / "final_direct_latent")
    (interp / "tmp").rename(interp / "final_direct_output_aware")
    with pytest.raises(M5RunError, match="were two bundles swapped"):
        _load(run, "final_direct_output_aware")
    with pytest.raises(M5RunError, match="were two bundles swapped"):
        _load(run, "final_direct_latent")


def test_reordered_channels_are_caught(run):
    folder = run / "interpretability" / "final_direct_output_aware"
    _edit_json(
        folder / "explanation.json",
        lambda p: p["explanation"]["feature_axis"]["embedding_stability"].update(
            {"channel_labels": [CHANNELS[0], CHANNELS[2], CHANNELS[1]]}
        ),
    )
    with pytest.raises(M5RunError, match="channel_labels"):
        _load(run)


def test_reordered_channel_table_is_caught(run):
    path = run / "interpretability" / "final_direct_output_aware" / "channel_horizon_attributions.csv"
    table = pd.read_csv(path)
    table.iloc[[1, 2]] = table.iloc[[2, 1]].to_numpy()
    table.to_csv(path, index=False)
    _load(run)


def test_changed_channel_value_is_caught(run):
    path = run / "interpretability" / "final_direct_output_aware" / "channel_horizon_attributions.csv"
    table = pd.read_csv(path)
    table.loc[1, "horizon_2"] += 0.01
    table.to_csv(path, index=False)
    _load(run)


def test_incorrect_lag_scores_are_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "lag_horizon_long.csv"
    long = pd.read_csv(path)
    long.loc[(long.lag == 2) & (long.horizon == 1), "score"] += 0.01
    long.to_csv(path, index=False)
    _load(run, "final_direct_latent")


def test_missing_lag_row_is_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "lag_horizon_long.csv"
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    _load(run, "final_direct_latent")


def test_nonfinite_scores_are_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "explanation.json"
    _edit_json(path, lambda p: p["explanation"]["lag_horizon_scores"][1].__setitem__(0, math.nan))
    with pytest.raises(M5RunError, match="lag_horizon_scores is not finite for lag 1, horizon 0"):
        _load(run, "final_direct_latent")


def test_changed_step_sizes_are_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "semantic_flow.csv"
    flow = pd.read_csv(path)
    flow.loc[3, "flow_magnitude"] += 0.01
    flow.to_csv(path, index=False)
    _load(run, "final_direct_latent")


def test_wrong_target_is_caught(run):
    path = run / "interpretability" / "final_direct_latent" / "explanation.json"
    _edit_json(path, lambda p: p["metadata"].update({"target_column": "sell_price"}))
    with pytest.raises(M5RunError, match="explains target 'sell_price'"):
        _load(run, "final_direct_latent")


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def test_valid_transform_rebuilds_a_varying_forecast(run):
    explanation = _load(run)
    transform = m5_run.read_target_transform(_configs(run), TARGET)
    assert transform == m5_run.TargetTransform(TARGET, MEAN, SCALE)
    scaled = np.asarray(explanation.arrays["baseline_forecast"][0])
    assert m5_run.check_target_transform(transform, scaled, explanation.forecast) < 1e-9


def test_constant_forecast_uses_the_recorded_scale():
    # A constant forecast gives no slope to fit; the recorded scale still converts effects (3, not 2.75).
    forecast = pd.Series([11.0] * H, index=pd.date_range("2024-03-21", periods=H))
    transform = m5_run.read_target_transform({"target_transform": {"target": TARGET, "mean": 5, "scale": 3}}, TARGET)
    assert m5_run.check_target_transform(transform, np.full(H, 2.0), forecast) == 0.0
    assert transform.scale == 3.0
    wrong = m5_run.TargetTransform(TARGET, 5.5, 2.75)
    with pytest.raises(M5RunError, match="does not reproduce the explained forecast"):
        m5_run.check_target_transform(wrong, np.full(H, 2.0), forecast + np.arange(H))


def test_absent_transform_means_legacy_model_units():
    assert m5_run.read_target_transform({"experiment": {}}, TARGET) is None


@pytest.mark.parametrize(
    ("record", "pattern"),
    [
        ({"target": "sell_price", "mean": 5, "scale": 3}, "describes 'sell_price'"),
        ({"target": TARGET, "mean": 5, "scale": 0}, "scale must be positive"),
        ({"target": TARGET, "mean": 5, "scale": -3}, "scale must be positive"),
        ({"target": TARGET, "mean": 5, "scale": math.inf}, "scale must be a finite number"),
        ({"target": TARGET, "mean": math.nan, "scale": 3}, "mean must be a finite number"),
        ({"target": TARGET, "mean": "5", "scale": 3}, "mean must be a finite number"),
        ({"target": TARGET, "mean": 5, "scale": True}, "scale must be a finite number"),
        ({"target": TARGET, "mean": 5}, "exactly 'target', 'mean' and 'scale'"),
        ({"target": TARGET, "mean": 5, "scale": 3, "slope": 2.75}, "exactly 'target', 'mean' and 'scale'"),
        ([5, 3], "exactly 'target', 'mean' and 'scale'"),
    ],
)
def test_invalid_transform_is_rejected(record, pattern):
    with pytest.raises(M5RunError, match=pattern):
        m5_run.read_target_transform({"target_transform": record}, TARGET)


@pytest.mark.parametrize(
    ("mean", "std"),
    [
        (np.float32(5.0), np.float32(3.0)),
        (np.array([5.0], dtype=np.float32), np.array([3.0], dtype=np.float32)),
        (np.array([5.0, 1.0, 0.0], dtype=np.float32), np.array([3.0, 2.0, 1.0], dtype=np.float32)),
    ],
)
def test_transform_export_follows_the_sdk_standardizer(mean, std):
    from dataset_longhorizon import Standardizer

    standardizer = Standardizer(mean=mean, std=std)
    record = m5_run.target_transform_from_standardizer(standardizer, TARGET, n_channels=len(CHANNELS))
    transform = m5_run.read_target_transform({"target_transform": record}, TARGET)
    scaled = np.array([[0.5, 0.1, 0.0], [-1.25, 0.2, 1.0]], dtype=np.float32)
    sales = standardizer.inverse(scaled)[:, 0]
    rebuilt = scaled[:, 0].astype(float) * transform.scale + transform.mean
    np.testing.assert_allclose(rebuilt, sales, rtol=0, atol=1e-5)
    assert transform.scale == pytest.approx(3.0 + 1e-8)


def test_transform_export_from_a_saved_standardizer_artifact(tmp_path):
    from sdk.forecasting import _load_standardizer_artifact

    path = tmp_path / "standardizer.pkl"
    joblib.dump({"mean": [5.0, 1.0], "std": [3.0, 0.0]}, path)  # the format the SDK loader reads
    standardizer = _load_standardizer_artifact(str(path))
    record = m5_run.target_transform_from_standardizer(standardizer, TARGET, n_channels=2)
    assert record == {"target": TARGET, "mean": 5.0, "scale": pytest.approx(3.0 + 1e-8)}


def test_transform_export_rejects_a_standardizer_of_another_width():
    from dataset_longhorizon import Standardizer

    standardizer = Standardizer(mean=np.zeros(2, np.float32), std=np.ones(2, np.float32))
    with pytest.raises(ValueError, match="broadcast"):
        m5_run.target_transform_from_standardizer(standardizer, TARGET, n_channels=3)


def test_zero_sales_reporting_and_undefined_selection(run):
    assert math.isnan(m5_run.wape([0, 0], [1, 2]))
    assert m5_run.wape([0, 2], [1, 2]) == 0.5
    selection, experiment, predictions = _selection_inputs(run)
    predictions = predictions.assign(actual=0)
    with pytest.raises(M5RunError, match="undefined"):
        m5_run.check_selection(selection, experiment, predictions, "2026-01-01Z")


def test_utc_minimum_parses_before_ordering():
    calls = pd.DataFrame(
        {
            "call": ["holdout:kumo_direct", "holdout:kumo_darr", "holdout:kumo_direct_sales_only"],
            "started_utc": ["2026-12-17T12:00:00Z", "2026-12-17T12:00:00.500Z", "2026-12-17T13:00:01+01:00"],
        }
    )
    assert m5_run.first_holdout_start(calls) == pd.Timestamp("2026-12-17T12:00:00Z")
    with pytest.raises(M5RunError, match="missing"):
        m5_run.first_holdout_start(calls.iloc[:2])


def test_history_slices_and_context_order():
    history = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=10), "sales": np.arange(10.0)})
    context = history.iloc[:8]
    sorted_context = m5_run.validate_darr_context(context.sample(frac=1), history, ["sales"], "2024-01-08")
    pd.testing.assert_frame_equal(sorted_context, context)
    windows = m5_run.darr_memory_windows(sorted_context, 2, 2, stride=2)
    assert windows[-1]["sales"].tolist() == [6.0, 7.0]
    with pytest.raises(M5RunError, match="future"):
        m5_run.validate_darr_context(history, history, ["sales"], "2024-01-08")
    with pytest.raises(M5RunError, match="order"):
        m5_run.validate_model_input(context.iloc[::-1], history, ["sales"], "2024-01-08", 8)


def test_sdk_json_export_is_authority_with_complete_arrays(tmp_path):
    from interpretability import ForecastExplanation
    from sdk.forecasting import _save_explanation_json, _save_integrated_gradients_artifacts

    folder = tmp_path / "final_direct_latent"
    folder.mkdir()
    dates = pd.date_range("2024-01-11", periods=H)
    reference = pd.Series(np.ones(H), index=dates)
    attribution = np.arange(1, len(CHANNELS) * L + 1, dtype=np.float32).reshape(len(CHANNELS), L)
    effects = np.abs(attribution).sum(axis=1)
    ig = dict(
        attribution=attribution,
        channel_labels=CHANNELS,
        channel_abs_effect=effects,
        channel_signed_effect=attribution.sum(axis=1),
        channel_abs_share=effects / effects.sum(),
        time_abs_effect=np.abs(attribution).sum(axis=0),
        baseline="noise",
        reduce="l2",
        convergence_delta=0.1,
        top_channels=[],
    )
    explanation = ForecastExplanation(
        baseline_forecast=np.ones((len(CHANNELS), H)),
        lag_horizon_scores=np.ones((K, H)),
        lag_horizon_attributions=np.ones((K, H)) / K,
        flow_magnitudes=np.ones(L + H - 1),
        latent_trajectory=np.ones((L + H, 2)),
        per_channel_flow=np.ones((L + H - 1, len(CHANNELS))),
        channel_horizon_attributions=np.ones((len(CHANNELS), H)) / len(CHANNELS),
        channel_flow_method="latent",
    )
    _save_explanation_json(
        forecast_df=pd.DataFrame({"timestamp": dates, "sales_forecast": reference.values}),
        explanation=explanation,
        path=folder / "explanation.json",
        target_column=TARGET,
        channel_labels=CHANNELS,
        integrated_gradients_report=ig,
    )
    _save_integrated_gradients_artifacts(folder, ig)
    kwargs = dict(target=TARGET, channels=CHANNELS, horizon=H, reference=reference, output_aware=False)
    result = m5_run.load_explanation(folder, **kwargs)
    assert np.array_equal(result.arrays["integrated_gradients"]["attribution"], attribution)
    for csv in folder.glob("*.csv"):
        csv.write_text("stale export\n")
    assert m5_run.load_explanation(folder, **kwargs).arrays == result.arrays
    path = folder / "explanation.json"
    payload = json.loads(path.read_text())
    payload["explanation"]["integrated_gradients"]["attribution"] = attribution.T.tolist()
    path.write_text(json.dumps(payload))
    with pytest.raises(M5RunError, match="integrated_gradients.attribution"):
        m5_run.load_explanation(folder, **kwargs)
