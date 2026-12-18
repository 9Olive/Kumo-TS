# Explaining forecasts and anomaly alerts

## Which notebook should I open?

| Notebook | Question it answers | Kernel and inputs | Start at |
| --- | --- | --- | --- |
| [`m5_forecasting.ipynb`](../Kumo-Forecast/examples/m5_forecasting.ipynb) | How accurate was a forecast of daily unit sales for one Walmart item in one store, and which earlier dates mattered for a forecast day you pick? | Kernel `kumo-forecast-cpu`. An M5 run that you save. | Section 1, "Sales history". The explanation starts in section 5, "Which earlier dates mattered for a forecast day?" |
| [`m5_feature_attribution.ipynb`](../Kumo-Forecast/examples/m5_feature_attribution.ipynb) | Which inputs (sales, price, SNAP benefit days and calendar events) influenced the same forecast, and how did that change from the first forecast day to the last? | Kernel `kumo-forecast-cpu`. The same M5 run. | Section 1, "What the model saw and what it forecast". Section 2 checks that the explanation belongs to that forecast. |
| [`mtsbench_anomaly_detection.ipynb`](../Kumo-Anomaly/examples/mtsbench_anomaly_detection.ipynb) | Why did the SDK flag a row, which channels account for its error, and how do they compare with a false alert? | Kernel `kumo-anomaly-cpu`. An mTSBench run that you save. | Section 1, "Find and check your saved run". Section 6, "The two alerts side by side", compares the two alerts, and section 11 lets you pick any row. |

**You need a saved run first.**
The repository ships no run, no notebook outputs and no script that makes a run.
Each notebook needs one saved run that you make yourself with the SDK, the pretrained checkpoint and the dataset, preferably on a CUDA GPU.
The contract for each run, meaning the files it holds, their columns and the steps that make each file, is in "Input files: the run folder" in `m5_forecasting.ipynb` for both M5 notebooks, and in "Before you run it" in the anomaly notebook.
Without a run, each notebook stops at its first check, with a message that names the missing folder or file.

Once you have a run, each notebook reads it offline on a CPU, with no GPU, model weights or network connection, and computes every result from it.
Open each notebook from the `examples/` folder of its package: `Kumo-Forecast/examples/` for the two M5 notebooks and `Kumo-Anomaly/examples/` for the anomaly notebook.
The two M5 notebooks share one kernel and one run, and neither needs the other to run first.
The anomaly notebook has its own kernel.
The "Before you run it" sections of `m5_forecasting.ipynb` and the anomaly notebook give the commands that create each kernel.

## Inputs

Each notebook reads one run folder.
Run folders hold data-derived files, so they stay out of version control: the `artifacts_*/` rule in `.gitignore` excludes the default locations below.

| Notebook | Default run location | To read a run from elsewhere | Data source | Model |
| --- | --- | --- | --- | --- |
| Both M5 notebooks | `Kumo-Forecast/examples/artifacts_m5_forecasting/<run>/` | `M5_RUN_DIR` (the run folder itself) | The M5 competition data on Kaggle | The pretrained Kumo-Forecast checkpoint (see [Model Weights](../Kumo-Forecast/README.md#model-weights)) |
| `mtsbench_anomaly_detection.ipynb` | `Kumo-Anomaly/examples/artifacts_mtsbench/runs/<run>/` | `KUMO_MTSBENCH_ROOT` (the folder that holds `runs/`) and `KUMO_MTSBENCH_RUN` (the run folder's name) | The series `MSL_T-13` of the [mTSBench dataset](https://huggingface.co/datasets/PLAN-Lab/mTSBench) on Hugging Face | [`nvidia/Kumo-Anomaly`](https://huggingface.co/nvidia/Kumo-Anomaly) (see [Pretrained Weights](../Kumo-Anomaly/README.md#pretrained-weights)) |

The two M5 notebooks read the run folder that "Input files: the run folder" in `m5_forecasting.ipynb` describes: the daily series, the model input for each forecast origin, every daily forecast, the method choice, the SDK's explanation folders, and a `manifest.json` with the SHA-256 of every other file.
Both notebooks stop if a file they read is missing from `manifest.json` or differs from its SHA-256 there.
A hash only shows that a file is unchanged, so both notebooks also check, with the shared helpers in [`Kumo-Forecast/examples/m5_run.py`](../Kumo-Forecast/examples/m5_run.py), that the files agree with each other, and they stop with an error that names the file and the method, split, date or key at fault.
If `artifacts_m5_forecasting/` holds several run folders, they read the newest, by the `started_utc` in each `manifest.json`.

The anomaly notebook reads three CSV files from `results/` in its run folder, and an optional `manifest.json`:

- `kumo_sdk_test.csv`: the frame that `perform_anomaly_analysis_with_diffusion` returns for the test split with `ADDiffusionConfig(explain=True)` and the SCS threshold, with the split's `timestamp` first and its `is_anomaly` labels last.
  `Anomaly` may be bool or 0/1, since SDK versions differ.
  Runs saved before the SDK returned `ExplanationCoverage` and `ExplanationMethod` stay readable: the notebook then shows the SDK's fresh values for those two columns.
- `test_model_input_scaled.csv` and `test_reconstruction.csv`: the `target` and `recon` arrays of `inference_ad_tesseract2_mp` on the same input, with `timestamp` first.
- `manifest.json`: the SHA-256 of each file under `artifacts_sha256`, which the notebook checks, and the `dataset` and `model` sources, which it prints.
  If it records `kumo_anomaly.sdk_config`, the notebook also checks `explain` and `explanation_top_k` against the saved lists.

The notebook's "Before you run it" section gives every column and step.
`Kumo-Anomaly/examples/mtsbench_run.py` loads the three files, checks them against the manifest and against each other (timestamps, channel order, finite values) and aligns them.
If a file or column is missing or the files disagree, the notebook's first check stops with a message that names the file, column or row.

## Four kinds of explanation

The notebooks show four kinds of explanation, and each answers its own question.

| Kind | What it explains | The question it answers | How you ask the SDK for it | Where to see it |
| --- | --- | --- | --- | --- |
| Direct attribution | A Kumo direct forecast | Which earlier days, and which inputs, moved each forecast day? | `ForecastingConfig(interpretability=True)` | `m5_forecasting.ipynb` section 5, and `m5_feature_attribution.ipynb` sections 3 to 6 |
| DARR retrieval | A Kumo DARR forecast | How far did the retrieved history pull the forecast away from Kumo direct? | Nothing: the SDK returns no explanation for DARR | `m5_forecasting.ipynb` section 4 |
| Anomaly contributions | One flagged row of a Kumo-Anomaly run | Which channels make up the score of a row that SCS flagged? | `ADDiffusionConfig(explain=True)` | `mtsbench_anomaly_detection.ipynb` sections 2, 3, 5 and 6 |
| Historical attribution (optional) | The reconstruction at one event | How does the reconstruction change when earlier observations are replaced with verified normal history? | `historical_attribution=HistoricalAttributionRequest(...)` | Not run; prerequisites in `mtsbench_anomaly_detection.ipynb` section 8 |

None of them is causal.
Each describes how one model responded to its input, not what caused the sales or the fault.

### Direct attribution

With `interpretability=True`, `perform_forecasting` runs the loaded model on the last input window and writes an explanation bundle together with the forecast it explains.
It always explains Kumo direct, the model's own forecast.
The notebooks use three parts of the bundle:

- **Lag by horizon.** A weight for each input day on each forecast day.
  `m5_forecasting.ipynb` section 5 ties each row to its calendar date, and section 8 lets you pick the forecast day.
- **Channel by horizon.** Credit for each input on each forecast day, in two views.
  The output-aware view (`channel_output_aware=True`) estimates how much each day's sales forecast would change if one feature's history were flat.
  The SDK reports it in the model's scaled units of sales; the notebook converts it to units of sales per day only when the run records the conversion the SDK used, `target_transform` in `inputs/configs.json`, and that record rebuilds the explained forecast to within 0.001 units.
  A run without `target_transform`, such as one made before that field existed, is shown in model units, which rank the features but are never compared with amounts in units of sales.
  The latent view (the default) is a share of the model's internal movement.
  `m5_feature_attribution.ipynb` sections 4 and 5 show each view, section 6 compares the first forecast day with the last, and section 10 lets you compare any two.
- **Integrated gradients** (`integrated_gradients=True`).
  `m5_feature_attribution.ipynb` section 5 shows them, but they explain the model's internal summary, not the forecast.

Read these weights as rough rankings.
The latent shares can saturate, because the SDK applies a softmax, at temperature 1 by default, to sums that grow along the input window.
Inputs that move together share credit arbitrarily.
The output-aware effects scale by `scale` alone, because the `mean` in the SDK's conversion (`sales = scaled * scale + mean`) cancels in a change; the notebook never infers the scale by fitting a line to the forecast, since a flat forecast gives no slope.

### DARR retrieval

Kumo DARR blends two forecasts: `DARR = alpha * direct + (1 - alpha) * retrieved`.
The retrieved part is a weighted average of what followed the past windows most similar to the current one, drawn from the memory you pass as `context_df`.
The SDK returns only the blended forecast, with no list of the windows it retrieved and no weights.
Its explanation does not cover DARR either: with `interpretability=True` the SDK explains Kumo direct even when it is given DARR's memory, as `m5_feature_attribution.ipynb` section 2 shows.
Both M5 notebooks check the forecast embedded in `explanation.json` against the displayed Kumo direct forecast to within 0.001 sales units.
Only a legacy `with_darr_context` bundle without JSON uses `forecast.csv`.
So `m5_forecasting.ipynb` section 4 explains DARR by arithmetic instead: it recovers the retrieved average from the two saved forecasts and compares it with the windows in the memory.
With the SDK default `alpha=0.01`, the DARR forecast is 99% retrieval.

### Anomaly contributions

With `ADDiffusionConfig(explain=True)`, Kumo-Anomaly adds `TopContributors`, `ContributionShares`, `ExplanationCoverage` and `ExplanationMethod` to its results, from the reconstruction it already made, with no extra inference.
`mtsbench_anomaly_detection.ipynb` section 2 shows an example call and what each column holds.

- **Score.** A row's score is the mean absolute error (MAE) between the scaled input and the model's reconstruction of it, over the valid channels.
- **Share.** A channel's share is its absolute error divided by the sum of the absolute errors of all valid channels in the row, not only of the listed ones. The SDK lists the `explanation_top_k` largest, rounded to 6 decimals, and `ExplanationCoverage` is their sum before rounding. Section 5 works one share out by hand and shows the gap between the last listed channel and the next.
- **Flagged rows only.** An unflagged row gets empty lists, a coverage of 0 and no method.
- **Padding.** When inference reports `valid_feature_mask`, padded model dimensions are left out of the MAE, the threshold and the shares. Passing full-width arrays with `feature_indices` instead ranks only the named channels but keeps every dimension in the row total, so the shares are smaller (section 5).
- **Threshold.** SCS flags a row when its score is above its segment's running upper bound or below its running lower bound, and also above the floor, a high percentile of the batch's scores. The saved CSV holds no bounds, so the notebook recalculates both bounds and the floor and shows them in every figure and table.

The notebook compares two rows from the same run.
The detected row is the first flagged row inside the labeled anomaly.
The false row is the highest-scoring row of the last alert that ends before the anomaly starts or, if there is none, of the first alert that starts after it ends.
For each one it shows the observed and reconstructed signals, the score, both bounds, the floor, the margin by which the row left its bound, and the top channels.
Section 7 measures three things that shape the answer on your run:

- **Reconstruction.** If the model reconstructs the channels close to zero, a channel's share mostly reflects its own scaled value (section 7.1).
- **Labeled events.** One labeled anomaly makes the notebook a case study, not a measure of detection skill (section 7.2).
- **Batch scoring.** The SDK scores the test rows as one batch, so the scaling, the padded final window, the threshold and therefore the shares all depend on the whole batch (section 7.3).

A share splits one row's reconstruction error; it does not say which earlier rows or interactions made the reconstruction what it is.
The notebook does not run `diagnose_reconstruction=True`.
It needs `explain=True` and input features that map directly to model dimensions, and it runs four more inference passes to test level-shift, trend-change, transient-spike and variance-burst repairs (section 8).

### Historical attribution (optional)

Historical attribution replaces earlier observations with verified normal history and measures how the reconstruction at a fixed event responds.
You request it with `historical_attribution=HistoricalAttributionRequest(resolver=...)`.
The resolver supplies the verified normal history: either an `AlignedNormalReference`, aligned to the input's features, rows and units, or a `NearestNormalWindowRetriever`, which retrieves donor windows from a declared normal-history bank.
It runs the model again, so it cannot run from saved files.
It returns five metrics in `results.attrs["historical_attribution"]`, and with `report_path` set it adds its own pages to the PDF report.
None of the notebooks runs it; `mtsbench_anomaly_detection.ipynb` section 8 lists its prerequisites, including that an explicit `event_position` must be flagged in the same run.
See [Part 2: Historical attribution](../Kumo-Anomaly/README.md#part-2-historical-attribution) in the Kumo-Anomaly README.

## What the notebooks demonstrate

| Capability | Demonstrated | Where |
| --- | --- | --- |
| Lag-by-horizon attribution of a Kumo direct forecast | Yes | `m5_forecasting.ipynb` section 5 |
| Channel-by-horizon attribution, output-aware view | Yes | `m5_feature_attribution.ipynb` section 4 |
| Channel-by-horizon attribution, latent view | Yes | `m5_feature_attribution.ipynb` section 5 |
| Integrated gradients | Shown, but not read as a forecast explanation | `m5_feature_attribution.ipynb` section 5 |
| An explanation of a Kumo DARR forecast | No: the SDK has none, so the notebook recovers the retrieved average by arithmetic | `m5_forecasting.ipynb` section 4 |
| Anomaly contributions (all four `explain=True` columns) | Yes, and recomputed on a CPU | `mtsbench_anomaly_detection.ipynb` sections 3, 5 and 6 |
| SCS adaptive threshold, both bounds and the floor | Yes, and recalculated on a CPU | `mtsbench_anomaly_detection.ipynb` sections 3, 4 and 6 |
| Reconstruction diagnosis (`diagnose_reconstruction=True`) | Described, not run | `mtsbench_anomaly_detection.ipynb` section 8 |
| Historical attribution | Described, not run | `mtsbench_anomaly_detection.ipynb` section 8 |
| Kumo-Anomaly PDF report (`report_path`) | No | - |

## How to check a notebook against the SDK

Every notebook first checks that its input files are present and consistent, and stops with a message if they are not.
After that, the notebooks check the explanations in two ways.

- **Anomaly contributions and threshold: recomputed.**
  `mtsbench_anomaly_detection.ipynb` section 3 runs three files of the Kumo-Anomaly SDK in this checkout, `sdk/thresholds.py`, `utils/adaptive_threshold.py` and `sdk/explainability.py`, on the saved input and reconstruction, on a CPU and without the model.
  It recalculates both SCS bounds and the floor, and the rule `((score > upper) | (score < lower)) & (score > floor)` must reproduce every saved flag.
  One call of `explain_reconstruction_anomalies`, with the saved flags as its mask, validates each named share against the full unrounded per-channel error breakdown within 1.000001e-6, with absolute tolerance only.
  Order inversions and top-k membership alternatives pass only for precision-equivalent ties at the ranking boundary.
  Coverage is checked against the saved list's channels with a budget of k times that tolerance.
  The displayed ordering remains the current SDK result; accepted ambiguity is disclosed.
  One share increment is not a general bound on CSV serialization error near zero total error.
  Saved coverage and method, when present, must match too, and unflagged rows must have empty explanations.
  It also checks that the saved input and reconstruction give the saved MAE.
  These checks and the row selection live in `Kumo-Anomaly/examples/mtsbench_run.py`, with synthetic tests in `Kumo-Anomaly/examples/tests/test_mtsbench_run.py`.
- **Forecast explanations: matched to the forecast.**
  Recomputing them needs the model, so the M5 notebooks check instead that the saved explanation describes the forecast they show.
  For both explanation bundles, `m5_feature_attribution.ipynb` section 2 checks four things: the forecast inside `explanation.json` matches the Kumo direct holdout forecast, date by date, to within 0.001 units; the target, the input order and the view each bundle was made with (`feature_axis.method`) are right; the arrays have the right shapes and are finite; and consumed JSON summaries agree with their arrays.
  Redundant CSV exports do not control any explanation plot.
  `m5_forecasting.ipynb` section 5 applies the same checks to the lag scores and ties each explanation row to a calendar date.
  Before any score, `m5_forecasting.ipynb` section 3 checks that all four saved methods, including the sales-only forecast, have exactly one finite forecast for every day of every split, and recomputes the method choice.
  These checks show that the numbers agree; they cannot prove that the same model call made them.

To read the code behind each explanation, start from these functions:

| Explanation | SDK option | Computed in |
| --- | --- | --- |
| Lag by horizon | `interpretability=True` | `lag_horizon_attribution` in [`Kumo-Forecast/interpretability.py`](../Kumo-Forecast/interpretability.py) |
| Channel by horizon, latent view | `interpretability=True` | `compute_per_channel_flow` and `lag_channel_horizon_attribution` in [`Kumo-Forecast/channel_flow.py`](../Kumo-Forecast/channel_flow.py) |
| Channel by horizon, output-aware view | `channel_output_aware=True` | `compute_target_channel_input_jacobian_importance` in [`Kumo-Forecast/interpretability.py`](../Kumo-Forecast/interpretability.py) |
| DARR blend | `context_df` and `alpha` | `knn_forecast` and the `alpha` blend in [`Kumo-Forecast/sdk/forecasting.py`](../Kumo-Forecast/sdk/forecasting.py) |
| Anomaly contributions | `ADDiffusionConfig(explain=True)` | `explain_reconstruction_anomalies` in [`Kumo-Anomaly/sdk/explainability.py`](../Kumo-Anomaly/sdk/explainability.py) |
| SCS threshold | The default threshold | `SCSThresholdStrategy` in [`Kumo-Anomaly/sdk/thresholds.py`](../Kumo-Anomaly/sdk/thresholds.py), and `SCSThreshold.detect_anomalies` in [`Kumo-Anomaly/utils/adaptive_threshold.py`](../Kumo-Anomaly/utils/adaptive_threshold.py) |
| Run checks and row selection for the anomaly notebook | - | [`Kumo-Anomaly/examples/mtsbench_run.py`](../Kumo-Anomaly/examples/mtsbench_run.py) |
| Historical attribution | `historical_attribution=...` | `HistoricalAttributionRequest`, `AlignedNormalReference` and `NearestNormalWindowRetriever` in [`Kumo-Anomaly/sdk/historical_attribution.py`](../Kumo-Anomaly/sdk/historical_attribution.py) |

The SDK READMEs describe each option.
For Kumo-Forecast, see [Interpretability](../Kumo-Forecast/README.md#interpretability) and [Context-Enhanced Forecasting (DARR Mode)](../Kumo-Forecast/README.md#context-enhanced-forecasting-darr-mode).
For Kumo-Anomaly, see [Explainability and reporting](../Kumo-Anomaly/README.md#explainability-and-reporting).

## Data terms

Each dataset has its own terms, and the runs and executed notebooks hold values derived from it.
Check the terms before you download or use the data, and share runs and executed notebooks only as the terms allow.

- **M5, in both forecast notebooks.**
  The data are the files of the M5 Forecasting - Accuracy competition on Kaggle, which you download after accepting the competition rules.
- **mTSBench `MSL_T-13`, in the anomaly notebook.**
  The mTSBench dataset card lists CC BY-NC 4.0, which allows non-commercial use only, and BSD 3-Clause for the original MSL data.

Each notebook ends with its own limitations and provenance.


## Artifact authority and export precision

M5 explanation JSON owns the forecast, channel/lag arrays, semantic flow and Integrated Gradients.
The IG heatmap uses its signed `[channels, input days]` array and the validated chronological model-input dates.
Its signs describe contributions to the saved embedding reduction (for example `l2`), not changes in sales.
The saved baseline and completeness diagnostic are shown without an invented pass threshold.
History must contain unique continuous daily dates and finite expected channels.
Direct inputs must preserve supplied order and end at the cutoff; DARR context is sorted as in the SDK, checked against history, and must contain no future rows, including unused tails.
Memory diagnostics use positional slices of that context with length `L + max(model_horizon, H)` and the resolved SDK stride.
Lag calendar labels follow input positions and `t_index=L-1`; numerical reconstruction is only a diagnostic and need not identify a unique alignment.
UTC timestamps are parsed before selecting earliest holdout calls or newest runs; naive legacy timestamps mean UTC.
The declared method choice must strictly precede direct, DARR and sales-only holdout inference.

For new anomaly exports, convert numeric arrays to float64 before writing CSV with `float_format="%.17g"`, and read numeric files with `float_precision="round_trip"`.
This preserves the original float32 values rather than their shortened display strings.
Legacy decimal exports can lose meaningful relative precision when total reconstruction error is very small.
A material named-share discrepancy remains an error with a precision-preserving re-export recommendation; it is not excused by a close MAE alone.
File hashes establish integrity, numerical checks establish agreement, and neither proves common invocation or provenance.

Zero-sales reporting windows retain MAE and show WAPE and bias as undefined (`NaN`).
Selection uses pooled development rows, never an average of window WAPEs or an epsilon denominator.
If all development sales are zero, the declared WAPE selection rule fails explicitly.
For `alpha=1`, the retrieved component is unidentifiable from the blend.
A single forecast day retains its attribution table and omits the two-day comparison.
