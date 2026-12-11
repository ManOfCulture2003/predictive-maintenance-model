# Predictive Maintenance Model — Synthetic Classification Lab

A **reproducible educational classification experiment**, not a real equipment-failure predictor. The generated data uses abstract `synthetic_feature_0` through `synthetic_feature_9`; it does **not** contain temperature, pressure, vibration, machine IDs, or actual breakdowns.

## Run locally (free)

Python 3.11 or newer:

```bash
git clone https://github.com/ManOfCulture2003/predictive-maintenance-model.git
cd predictive-maintenance-model
python -m pip install -r requirements.txt
python predictive_maintenance_model.py
python predictive_maintenance_model.py --samples 200 --seed 42 --output report.json
python -m unittest discover -s tests -v
```

The optional `report.json` is written locally; avoid committing reports from private data if you later adapt this experiment.

## What the evaluation actually tests

1. Generate imbalanced synthetic binary labels (~15% positive) with scikit-learn's `make_classification`.
2. Make a **stratified** 70/30 train/test split with a fixed seed.
3. Fit `StandardScaler` **inside the training-only pipeline** to avoid leakage from test-set statistics.
4. Compare logistic regression against a majority-class `DummyClassifier` baseline.
5. Print test-set accuracy, balanced accuracy, precision, recall, F1, ROC-AUC and confusion matrices for both.

The majority baseline can have high accuracy while missing all positive cases; recall and the confusion matrix expose that problem. Scores are reproducible for the same seed and dependency versions, but may change across library versions.

Balanced accuracy averages recall for the negative and positive classes, giving them equal weight despite their different sample counts. An all-negative classifier scores 0.5 when both classes are present, even if ordinary accuracy is 0.85. Both model and baseline JSON results include `balanced_accuracy`.

## Architecture

All three predictors now report `average_precision` as well as Brier loss. Average precision measures ranking across recall levels; Brier loss measures probability error. These answer different questions, so inspect both. Tests perturb held-out features and labels to check that the scaler and baseline class priors still depend only on training data. See the [average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). These checks do not establish real-world predictive accuracy.

The report also includes `class_prior_baseline`, a constant probability reference learned from training labels only. Unlike the majority baseline's 0/1 probabilities, it assigns the observed training positive share to every test row. `train_positive_count` and `train_rows` let you check that reference. Compare Brier loss against this baseline as well as the majority baseline; beating a hard 0/1 reference alone is a weak test of probability quality. No test labels are used to fit either baseline.

Model and baseline results include `brier_loss`: the mean squared difference between each positive-class probability and its actual 0/1 outcome. Lower is better (0 is perfect; 1 is completely wrong for this binary score). It distinguishes probability quality even when classifications are identical. The `evaluate` function therefore expects probabilities between 0 and 1, not arbitrary decision scores. A lower loss alone does not prove better calibration or real-world reliability. See the [metric definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html) and [calibration limitations](https://scikit-learn.org/stable/modules/calibration.html).

`make_demo_data → stratified split → [training-only scaler + logistic regression | majority baseline] → held-out metrics → optional JSON`

## Limitations and next steps

- Independent random rows are not chronological machine histories. A real project needs properly licensed equipment records, feature provenance, group/time-based splits, failure horizons, leakage checks, calibration, operational costs and external validation.
- **Do not interpret demo scores as real-world accuracy or use them to make maintenance decisions.**
- No real sensors, IoT access, or paid services are required.
- Next: add a documented public equipment dataset and evaluate temporal and equipment-group holdouts, only after verifying license and provenance.

## License

The previous README described this project as MIT licensed, but no LICENSE file was present. Licensing requires an explicit owner decision; this change does not assert that a license has been granted.

Saved JSON reports include the same model, majority baseline, class-prior baseline, and holdout counts as console output. The CLI test runs a real synthetic experiment, checks saved metrics against console output and independently checks the prior baseline loss. It also checks that a locked destination keeps the previous report and removes the temporary file. This tests report integrity, not performance on real equipment.

Each experiment returns its own feature-name list. Editing that list in a report no longer changes shared configuration or later experiments. The regression checks two reports and a repeated experiment with the same seed.

Each evaluation records the running Python, NumPy, SciPy, and scikit-learn versions in software_versions alongside the seed and metrics. This helps compare results produced in different environments. It records actual installed versions without hostnames or local paths; it is not a full environment lock or a guarantee of identical results across hardware.

Use `--include-predictions` to include the actual synthetic holdout label, predicted label and positive-class probability for each row under each predictor. Example: `python predictive_maintenance_model.py --samples 200 --include-predictions --output evaluation.json`. These rows allow independent checks of accuracy, confusion counts and Brier loss. Reports stay compact by default. Rows are synthetic test-set observations in evaluation order, not machine histories or production evidence.

Reports include fit_status with the observed convergence-warning flag, iteration counts and configured iteration limit. Warnings remain visible in the terminal. A test deliberately limits the real optimizer to one iteration to verify the warning is recorded; absence of a warning is not a guarantee of predictive quality.

Each predictor reports false_positive_rate: false positives divided by all actual negative holdout rows. This measures how often a negative synthetic example is incorrectly flagged, not the share of alerts that are false. Read it alongside recall; an always-negative baseline has no false positives but misses every positive. Tests reconcile saved rates against exported holdout predictions.

Use `--threshold 0.3` to change the model positive-class cutoff; the default is 0.5 and valid values are strictly between 0 and 1. A score must be greater than the cutoff to predict positive. The report records model_decision_threshold. Changing it changes model decisions, recall and false-positive rate without changing training, probabilities or baseline decisions. Tests verify those properties and reject invalid cutoffs before data generation. Choose thresholds on separate validation data before evaluating a final holdout; this synthetic demo does not tune thresholds automatically or establish real-world reliability.
