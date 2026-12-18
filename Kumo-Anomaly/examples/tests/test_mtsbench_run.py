# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic regression tests for the mTSBench notebook's checks and row selection."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples import mtsbench_run
from examples.mtsbench_run import MTSBenchRunError
from sdk.explainability import explain_reconstruction_anomalies
from sdk.thresholds import SCSThresholdStrategy


class FixedSCS:
    """A stand-in thresholder with hand-set segments and bounds, for exact boundary cases."""

    def __init__(self, lower, upper, percentile_filter=50.0):
        self.segments = [(0, len(lower) - 1)]
        self.segment_bounds = {0: (np.asarray(lower, float), np.asarray(upper, float))}
        self.percentile_filter = percentile_filter

    def detect_anomalies(self, scores, data):
        lower, upper = self.segment_bounds[0]
        floor = np.percentile(scores, self.percentile_filter)
        return (((scores < lower) | (scores > upper)) & (scores > floor)).astype(int)


def plan_lower_fixture():
    """The plan's lower-crossing case: 1,000 flat rows, 0.05 except 0.5 at 200-229 and 0.25 at 230."""
    scores = np.full(1000, 0.05)
    scores[200:230] = 0.5
    scores[230] = 0.25
    return scores, np.zeros((1000, 3))


# --- flags --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [[True, False, True], [1, 0, 1], np.array([1, 0, 1], dtype=np.int64), ["True", "False", "True"], [1.0, 0.0, 1.0]],
)
def test_read_flags_accepts_bool_and_zero_one(values):
    assert mtsbench_run.read_flags(values).tolist() == [True, False, True]


def test_read_flags_reads_both_csv_spellings():
    for column in (pd.Series([True, False]), pd.Series([1, 0])):
        frame = pd.read_csv(io.StringIO(pd.DataFrame({"Anomaly": column}).to_csv(index=False)))
        assert mtsbench_run.read_flags(frame["Anomaly"]).tolist() == [True, False]


@pytest.mark.parametrize("values", [[0, 2, 1], [0.5, 0, 1], [0, None, 1], ["yes", "no", "no"]])
def test_read_flags_rejects_other_values(values):
    with pytest.raises(MTSBenchRunError, match="row position"):
        mtsbench_run.read_flags(values)


# --- SCS decision -------------------------------------------------------------------------------


def test_plan_fixture_flags_only_row_230_as_a_lower_crossing():
    scores, data = plan_lower_fixture()
    scs = SCSThresholdStrategy().scs_thresholder
    flags = scs.detect_anomalies(scores, data).astype(bool)
    decision = mtsbench_run.scs_decision(scores, data, flags, scs)
    assert np.flatnonzero(decision["flagged"]).tolist() == [230]
    row = decision.loc[230]
    assert row["direction"] == "lower"
    assert row["lower bound"] == pytest.approx(0.41242737, abs=1e-8)
    assert row["upper bound"] == pytest.approx(0.57144360, abs=1e-8)
    assert decision.attrs["floor"] == pytest.approx(0.05)
    assert row["crossing margin"] == pytest.approx(0.16242737, abs=1e-8)
    assert row["score minus floor"] == pytest.approx(0.20)


def test_scs_decision_rejects_flags_that_disagree_with_the_rule():
    scores, data = plan_lower_fixture()
    scs = SCSThresholdStrategy().scs_thresholder
    flags = scs.detect_anomalies(scores, data).astype(bool)
    flags[231] = True
    with pytest.raises(MTSBenchRunError, match="saved Anomaly column at row position 231"):
        mtsbench_run.scs_decision(scores, data, flags, scs)


def test_scs_decision_reports_both_crossings_and_floor_rejection():
    scores = np.array([0.1, 0.9, 0.05, 0.3, 0.6, 0.02, 0.5, 0.5])
    lower = np.array([0.2, 0.2, 0.1, 0.2, 0.2, 0.2, 0.2, 0.2])
    upper = np.full(8, 0.55)
    scs = FixedSCS(lower, upper, percentile_filter=25.0)
    floor = np.percentile(scores, 25.0)
    flags = (((scores < lower) | (scores > upper)) & (scores > floor)).astype(bool)
    decision = mtsbench_run.scs_decision(scores, None, flags, scs)
    assert decision["flagged"].tolist() == [True, True, False, False, True, False, False, False]
    assert decision["direction"].tolist() == ["lower", "upper", "", "", "upper", "", "", ""]
    assert decision.at[0, "crossing margin"] == pytest.approx(0.1)
    assert decision.at[1, "crossing margin"] == pytest.approx(0.35)
    # Rows 2 and 5 cross the lower bound but are not above the floor: no direction, no margin.
    assert decision.loc[[2, 5], "bound crossed"].tolist() == ["lower", "lower"]
    assert decision.loc[[2, 5], "crossing margin"].isna().all()
    assert decision["score minus floor"].notna().all()


def test_scs_decision_equality_at_each_boundary_is_not_a_flag():
    scores = np.array([0.2, 0.55, 0.3, 0.3, 0.1])
    lower = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    upper = np.array([0.55, 0.55, 0.55, 0.55, 0.55])
    scs = FixedSCS(lower, upper, percentile_filter=0.0)
    floor = np.percentile(scores, 0.0)
    assert floor == pytest.approx(0.1)
    decision = mtsbench_run.scs_decision(scores, None, np.zeros(5, bool), scs)
    # Equal to the lower bound, equal to the upper bound, and equal to the floor: none is flagged.
    assert not decision["flagged"].any()
    assert (decision["direction"] == "").all()
    assert decision["crossing margin"].isna().all()


# --- alerts and selection -----------------------------------------------------------------------


def make_rows(length, event, flagged, peaks=()):
    is_event = np.zeros(length, bool)
    is_event[event[0] : event[1] + 1] = True
    flags = np.zeros(length, bool)
    flags[list(flagged)] = True
    scores = np.where(flags, 0.5, 0.01)
    for position, value in peaks:
        scores[position] = value
    return flags, scores, is_event


def test_alert_peaking_before_the_event_is_not_the_detection():
    # An alert spans rows 18-22 and peaks at row 19; the event starts at row 20.
    flags, scores, is_event = make_rows(60, (20, 40), [5, 6, 18, 19, 20, 21, 22, 30], peaks=[(19, 0.9), (6, 0.7)])
    chosen = mtsbench_run.select_examples(flags, scores, is_event)
    assert chosen["detected alert"]["position"] == 20
    assert chosen["false alert"]["position"] == 6
    alerts = mtsbench_run.alert_intervals(flags, scores, is_event)
    overlapping = alerts[alerts["part"] == "overlaps"]
    assert overlapping["peak position"].tolist() == [19, 30]
    assert overlapping["flagged rows in event"].tolist() == [3, 1]


def test_multiple_detections_use_the_first_flagged_row_in_the_event():
    flags, scores, is_event = make_rows(80, (20, 60), [3, 25, 26, 40, 41, 42], peaks=[(41, 0.9)])
    assert mtsbench_run.select_examples(flags, scores, is_event)["detected alert"]["position"] == 25


def test_false_example_is_the_peak_of_the_last_alert_before_the_event():
    flags, scores, is_event = make_rows(80, (40, 50), [2, 3, 10, 11, 12, 45], peaks=[(3, 0.9), (11, 0.6)])
    chosen = mtsbench_run.select_examples(flags, scores, is_event)
    assert chosen["false alert"] == {"position": 11, "rule": "peak of the last alert before the event"}


def test_false_example_falls_back_to_the_first_alert_after_the_event():
    flags, scores, is_event = make_rows(80, (10, 20), [12, 30, 31, 60], peaks=[(31, 0.8)])
    chosen = mtsbench_run.select_examples(flags, scores, is_event)
    assert chosen["false alert"] == {"position": 31, "rule": "peak of the first alert after the event"}


def test_missing_detection_and_missing_false_alert_are_explicit_errors():
    only_outside, scores, is_event = make_rows(40, (10, 20), [5, 30])
    with pytest.raises(MTSBenchRunError, match="no detected example"):
        mtsbench_run.select_examples(only_outside, scores, is_event)
    only_inside, scores, is_event = make_rows(40, (10, 20), [12, 13])
    with pytest.raises(MTSBenchRunError, match="no false example"):
        mtsbench_run.select_examples(only_inside, scores, is_event)


def test_event_span_needs_one_contiguous_event():
    with pytest.raises(MTSBenchRunError, match="no labeled anomaly"):
        mtsbench_run.event_span(np.zeros(5, bool))
    with pytest.raises(MTSBenchRunError, match="several runs"):
        mtsbench_run.event_span(np.array([1, 0, 1], bool))


# --- saved explanations -------------------------------------------------------------------------

NAMES = ["c0", "c1", "c2"]


def csv_float32(values):
    """Write values as float32 to CSV and read them back, as a saved run does."""
    buffer = io.StringIO()
    pd.DataFrame(values.astype(np.float32), columns=NAMES).to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer).to_numpy()


def explained(target, reconstruction, flags, top_k=3):
    result = explain_reconstruction_anomalies(
        target, reconstruction, anomaly_mask=flags, feature_names=NAMES, top_k=top_k
    )

    errors = np.abs(np.asarray(target, dtype=float) - np.asarray(reconstruction, dtype=float))
    total = errors.sum(axis=1, keepdims=True)
    result.attrs["channel_shares"] = pd.DataFrame(errors / np.where(total == 0, 1, total), columns=NAMES)
    return result


def test_float32_csv_round_trip_is_accepted():
    rng = np.random.default_rng(0)
    target, reconstruction = rng.random((1000, 3)), rng.random((1000, 3))
    flags = np.ones(1000, bool)
    saved = explained(target, reconstruction, flags)
    fresh = explained(csv_float32(target), csv_float32(reconstruction), flags)
    assert (saved["TopContributors"] == fresh["TopContributors"]).all()
    assert (saved["ContributionShares"] != fresh["ContributionShares"]).any()
    largest = _check(saved, fresh, flags, np.arange(1000))
    assert 0 < largest <= mtsbench_run.SHARE_ATOL


def test_a_share_beyond_rounding_names_row_contributor_and_difference():
    rng = np.random.default_rng(1)
    target, reconstruction = rng.random((20, 3)), rng.random((20, 3))
    flags = np.ones(20, bool)
    fresh = explained(target, reconstruction, flags)
    saved = fresh.copy()
    names = json.loads(saved.at[7, "TopContributors"])
    shares = json.loads(saved.at[7, "ContributionShares"])
    shares[1] = round(shares[1] + 2e-6, 6)
    saved.at[7, "ContributionShares"] = json.dumps(shares)
    with pytest.raises(MTSBenchRunError, match=rf"Row 107, {names[1]}: saved share .* by .*e-06"):
        _check(saved, fresh, flags, np.arange(100, 120))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("TopContributors", '["c2","c0","c1"]', "contributors|ranking"),
        ("TopContributors", '["c9","c1","c2"]', "contributors|ranking"),
        ("ContributionShares", "[0.5,0.3]", "3 contributors but 2 shares"),
        ("ContributionShares", "{}", "must be a JSON list"),
        ("ExplanationMethod", "other", "ExplanationMethod"),
    ],
)
def test_changed_names_lengths_and_methods_are_rejected(column, value, message):
    target = np.array([[0.9, 0.1, 0.4], [0.2, 0.2, 0.2]])
    flags = np.array([True, False])
    fresh = explained(target, np.zeros_like(target), flags)
    saved = fresh.copy()
    saved.at[0, column] = value
    with pytest.raises(MTSBenchRunError, match=message):
        _check(saved, fresh, flags, np.array([10, 11]))


def test_unflagged_rows_must_have_an_empty_explanation():
    target = np.array([[0.9, 0.1, 0.4], [0.2, 0.3, 0.2]])
    flags = np.array([True, False])
    fresh = explained(target, np.zeros_like(target), flags)
    assert fresh.at[1, "TopContributors"] == "[]" and fresh.at[1, "ExplanationMethod"] == ""
    saved = fresh.copy()
    saved["ExplanationMethod"] = saved["ExplanationMethod"].replace("", np.nan)  # how pandas reads it back
    _check(saved, fresh, flags, np.array([10, 11]))
    saved.at[1, "TopContributors"] = '["c1"]'
    with pytest.raises(MTSBenchRunError, match="Row 11 is not flagged"):
        _check(saved, fresh, flags, np.array([10, 11]))


def test_saved_top_k_needs_one_length_on_flagged_rows():
    target = np.array([[0.9, 0.1, 0.4], [0.2, 0.3, 0.2], [0.5, 0.5, 0.1]])
    flags = np.array([True, False, True])
    frame = explained(target, np.zeros_like(target), flags, top_k=2)
    assert mtsbench_run.saved_top_k(frame, flags, np.arange(3)) == 2
    frame.at[2, "TopContributors"] = '["c0"]'
    with pytest.raises(MTSBenchRunError, match="different numbers"):
        mtsbench_run.saved_top_k(frame, flags, np.arange(3))
    with pytest.raises(MTSBenchRunError, match="explains no flagged row"):
        mtsbench_run.saved_top_k(explained(target, np.zeros_like(target), np.zeros(3, bool)), flags, np.arange(3))


def test_check_mae_names_the_first_inconsistent_row():
    target = np.array([[0.4, 0.2], [0.1, 0.3]])
    assert mtsbench_run.check_mae(target, np.zeros_like(target), [0.3, 0.2]) == pytest.approx(0.0)
    with pytest.raises(MTSBenchRunError, match="row position 1"):
        mtsbench_run.check_mae(target, np.zeros_like(target), [0.3, 0.25])


# --- loading a saved run ------------------------------------------------------------------------


def write_run(root, *, rows=12, drop=(), manifest=None, flags_as="int"):
    """Write a small synthetic run folder the way 'Before you run it' describes, and return it."""
    rng = np.random.default_rng(3)
    run_dir = root / "runs" / "synthetic"
    (run_dir / "results").mkdir(parents=True)
    timestamps = np.arange(100, 100 + rows)
    target, reconstruction = rng.random((rows, 3)), rng.random((rows, 3)) * 0.1
    flags = np.zeros(rows, bool)
    flags[[3, 7]] = True
    explanation = explained(target, reconstruction, flags, top_k=2)
    sdk = pd.DataFrame({"timestamp": timestamps, **{name: target[:, i] for i, name in enumerate(NAMES)}})
    sdk["Anomaly"] = flags if flags_as == "bool" else flags.astype(np.int64)
    sdk["MAE"] = np.abs(target - reconstruction).mean(axis=1)
    for column in explanation.columns:
        sdk[column] = explanation[column].to_numpy()
    sdk["is_anomaly"] = np.isin(np.arange(rows), [6, 7, 8]).astype(np.int64)
    sdk = sdk.drop(columns=list(drop))
    sdk.to_csv(run_dir / "results" / "kumo_sdk_test.csv", index=False)
    for name, values in (("test_model_input_scaled.csv", target), ("test_reconstruction.csv", reconstruction)):
        pd.DataFrame({"timestamp": timestamps, **{n: values[:, i] for i, n in enumerate(NAMES)}}).to_csv(
            run_dir / "results" / name, index=False
        )
    if manifest is not None:
        (run_dir / "manifest.json").write_text(json.dumps(manifest(run_dir)), encoding="utf-8")
    return run_dir


def hashes(run_dir):
    return {"artifacts_sha256": {name: mtsbench_run.sha256(run_dir / name) for name in mtsbench_run.REQUIRED_FILES}}


@pytest.mark.parametrize("flags_as", ["int", "bool"])
def test_load_run_aligns_files_and_checks_hashes(tmp_path, flags_as):
    run_dir = write_run(tmp_path, manifest=hashes, flags_as=flags_as)
    run = mtsbench_run.load_run(run_dir)
    assert run.channels == NAMES
    assert run.flags.tolist() == [p in (3, 7) for p in range(12)]
    assert (run.file_check["matches it"] == "yes").all()
    assert run.saved_explanation_columns == mtsbench_run.EXPLANATION_COLUMNS
    assert mtsbench_run.find_run_dir(tmp_path) == run_dir


def test_load_run_rejects_a_changed_file(tmp_path):
    run_dir = write_run(tmp_path, manifest=hashes)
    with (run_dir / "results" / "test_reconstruction.csv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(MTSBenchRunError, match="differ from the SHA-256"):
        mtsbench_run.load_run(run_dir)


def test_load_run_rejects_reordered_channels_and_shifted_timestamps(tmp_path):
    run_dir = write_run(tmp_path)
    path = run_dir / "results" / "test_reconstruction.csv"
    frame = pd.read_csv(path)
    frame[["timestamp", "c1", "c0", "c2"]].to_csv(path, index=False)
    with pytest.raises(MTSBenchRunError, match="lists the channels"):
        mtsbench_run.load_run(run_dir)
    frame.assign(timestamp=frame["timestamp"] + 1).to_csv(path, index=False)
    with pytest.raises(MTSBenchRunError, match="same timestamps"):
        mtsbench_run.load_run(run_dir)


def test_load_run_rejects_unordered_timestamps(tmp_path):
    run_dir = write_run(tmp_path)
    for name in mtsbench_run.REQUIRED_FILES:
        frame = pd.read_csv(run_dir / name)
        frame.loc[[0, 1], "timestamp"] = frame.loc[[1, 0], "timestamp"].to_numpy()
        frame.to_csv(run_dir / name, index=False)
    with pytest.raises(MTSBenchRunError, match="unique and increasing"):
        mtsbench_run.load_run(run_dir)


def test_legacy_run_without_coverage_and_method_is_checked_on_what_it_saved(tmp_path):
    run_dir = write_run(tmp_path, drop=mtsbench_run.OPTIONAL_COLUMNS)
    run = mtsbench_run.load_run(run_dir)
    assert run.saved_explanation_columns == ("TopContributors", "ContributionShares")
    fresh = explained(run.model_input[NAMES].to_numpy(), run.reconstruction[NAMES].to_numpy(), run.flags, top_k=2)
    assert _check(run.sdk_output, fresh, run.flags, run.timestamps) <= 1e-6
    # Fresh results supply all four fields for display; unflagged rows stay empty in every one.
    assert fresh.loc[~run.flags, "TopContributors"].eq("[]").all()
    assert fresh.loc[~run.flags, "ContributionShares"].eq("[]").all()
    assert fresh.loc[~run.flags, "ExplanationMethod"].eq("").all()
    assert fresh.loc[~run.flags, "ExplanationCoverage"].eq(0.0).all()


def test_missing_required_explanation_column_is_an_error(tmp_path):
    run_dir = write_run(tmp_path, drop=("ContributionShares",))
    with pytest.raises(MTSBenchRunError, match="lacks the columns"):
        mtsbench_run.load_run(run_dir)


def test_manifest_top_k_must_match_the_saved_lists(tmp_path):
    def config(top_k, explain=True):
        return lambda _: {"kumo_anomaly": {"sdk_config": {"explain": explain, "explanation_top_k": top_k}}}

    run = mtsbench_run.load_run(write_run(tmp_path / "a", manifest=config(2)))
    assert mtsbench_run.saved_top_k(run.sdk_output, run.flags, run.timestamps, run.metadata_top_k, 3) == 2
    # explanation_top_k above the channel count lists every channel, as the SDK does.
    run = mtsbench_run.load_run(write_run(tmp_path / "b", manifest=config(5)))
    with pytest.raises(MTSBenchRunError, match="should list 3 contributors, but they list 2"):
        mtsbench_run.saved_top_k(run.sdk_output, run.flags, run.timestamps, run.metadata_top_k, 3)
    with pytest.raises(MTSBenchRunError, match="explain=False"):
        mtsbench_run.load_run(write_run(tmp_path / "c", manifest=config(2, explain=False)))
    with pytest.raises(MTSBenchRunError, match="integer >= 1"):
        mtsbench_run.load_run(write_run(tmp_path / "d", manifest=config(True)))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("ContributionShares", "[true,0.1,0.1]", "is not a finite number"),
        ("ContributionShares", '["0.5",0.1,0.1]', "is not a finite number"),
        ("ContributionShares", "[NaN,0.1,0.1]", "is not a finite number"),
        ("ExplanationCoverage", float("nan"), "is not finite"),
        ("ExplanationCoverage", float("inf"), "is not finite"),
        ("ExplanationCoverage", 0.5, "differs from the SDK"),
    ],
)
def test_boolean_and_nonfinite_saved_values_are_rejected(column, value, message):
    target = np.array([[0.9, 0.1, 0.4], [0.2, 0.2, 0.2]])
    flags = np.array([True, False])
    fresh = explained(target, np.zeros_like(target), flags)
    saved = fresh.copy()
    saved[column] = saved[column].astype(object)
    saved.at[0, column] = value
    with pytest.raises(MTSBenchRunError, match=message):
        _check(saved, fresh, flags, np.array([10, 11]))


def test_nonfinite_coverage_on_an_unflagged_row_is_rejected():
    target = np.array([[0.9, 0.1, 0.4], [0.2, 0.2, 0.2]])
    flags = np.array([True, False])
    fresh = explained(target, np.zeros_like(target), flags)
    saved = fresh.copy()
    saved.at[1, "ExplanationCoverage"] = float("nan")
    with pytest.raises(MTSBenchRunError, match="Row 11: ExplanationCoverage nan is not finite"):
        _check(saved, fresh, flags, np.array([10, 11]))


@pytest.mark.parametrize("run_id", ["../outside", "synthetic/../../outside", "missing"])
def test_find_run_dir_accepts_only_folders_under_runs(tmp_path, run_id):
    write_run(tmp_path)
    (tmp_path / "outside").mkdir()
    with pytest.raises(MTSBenchRunError, match="There is no run folder"):
        mtsbench_run.find_run_dir(tmp_path, run_id)


def test_find_run_dir_rejects_an_absolute_path(tmp_path):
    write_run(tmp_path)
    with pytest.raises(MTSBenchRunError, match="There is no run folder"):
        mtsbench_run.find_run_dir(tmp_path, str(tmp_path / "runs" / "synthetic"))
    assert mtsbench_run.find_run_dir(tmp_path, "synthetic") == tmp_path / "runs" / "synthetic"


def test_find_run_dir_accepts_a_symlinked_run_folder(tmp_path):
    elsewhere = write_run(tmp_path / "elsewhere")
    root = tmp_path / "root"
    (root / "runs").mkdir(parents=True)
    (root / "runs" / "linked").symlink_to(elsewhere, target_is_directory=True)
    run_dir = mtsbench_run.find_run_dir(root, "linked")
    assert run_dir == root / "runs" / "linked"
    assert mtsbench_run.load_run(run_dir).channels == NAMES


def _check(saved, fresh, flags, timestamps):
    return mtsbench_run.check_saved_explanations(
        saved, fresh, flags, timestamps, channel_shares=fresh.attrs["channel_shares"]
    )["largest_share_gap"]


def test_precision_equivalent_boundary_membership():
    full = pd.DataFrame([[0.4, 0.3, 0.3000001]], columns=NAMES)
    fresh = explained(full.to_numpy(), np.zeros((1, 3)), np.array([True]), top_k=2)
    saved = fresh.copy()
    saved.at[0, "TopContributors"] = '["c0", "c1"]'
    saved.at[0, "ContributionShares"] = "[0.4, 0.3]"
    result = mtsbench_run.check_saved_explanations(saved, fresh, [True], [10], channel_shares=full)
    assert result["equivalent_tied_rows"] == [10]
    saved.at[0, "TopContributors"] = '["c1", "c0"]'
    with pytest.raises(MTSBenchRunError, match="ranking"):
        mtsbench_run.check_saved_explanations(saved, fresh, [True], [10], channel_shares=full)


def test_near_zero_export_precision_is_not_excused_by_mae():
    target = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
    reconstruction = target - np.array([[4, 3, 2]], dtype=np.float32) * np.finfo(np.float32).eps
    flags = np.array([True])
    saved = explained(target, reconstruction, flags)
    exported_target, exported_reconstruction = csv_float32(target), csv_float32(reconstruction)
    fresh = explained(exported_target, exported_reconstruction, flags)
    errors = np.abs(exported_target - exported_reconstruction)
    full = pd.DataFrame(errors / errors.sum(axis=1, keepdims=True), columns=NAMES)
    with pytest.raises(MTSBenchRunError, match="precision-preserving re-export"):
        mtsbench_run.check_saved_explanations(saved, fresh, flags, [0], channel_shares=full)
    buffer = io.StringIO()
    pd.DataFrame(reconstruction.astype(np.float64)).to_csv(buffer, index=False, float_format="%.17g")
    buffer.seek(0)
    precise = pd.read_csv(buffer, float_precision="round_trip").to_numpy()
    assert np.array_equal(precise, reconstruction)
