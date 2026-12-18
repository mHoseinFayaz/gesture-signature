# Project Status & Handoff
## Gesture Signature — Person Identification from Smart-Glove Data

**Last updated:** 2026-12-04  
**Purpose:** Internal working record for continuing the project consistently across sessions.

---

## 1. Project objective

Identify which participant performed a recorded hand gesture using the characteristic temporal patterns in smart-glove sensor data.

This is a **person identification** task, not semantic gesture recognition:
- Target label: `user_id`.
- Sensor time series: model inputs.
- Gesture name / semantic class: metadata only; do not feed it to the model.
- The intended question is: given a recording, which known participant performed it?

## 2. Dataset

- Dataset: ASL Sensor Dataglove Dataset / DU-ASL-DATA-GLOVE-DB.
- Source: https://figshare.com/articles/dataset/ASL-Sensor-Dataglove-Dataset_zip/20031017
- Dataset structure previously observed: 25 participant folders, CSV recordings for letters and some words.
- Expected dataset design previously noted: 25 participants × 40 gesture classes × 10 repetitions = 10,000 recordings. This is an expected count, not a substitute for checking actual files.
- A representative CSV previously inspected had 1,500 rows and 23 columns: timestamp, user_id, and 21 sensor features.
- Sampling interval in the representative file was approximately 0.01 seconds (~100 Hz).
- The representative CSV appeared to contain ten 150-row repetitions concatenated together.

### Working sensor feature set (21)

- Flex: `flex_1` ... `flex_5` (5)
- Quaternion: `Qw`, `Qx`, `Qy`, `Qz` (4)
- Gyroscope: `GYRx`, `GYRy`, `GYRz` (3)
- Acceleration: `ACCx`, `ACCy`, `ACCz` (3)
- Body acceleration: `ACCx_body`, `ACCy_body`, `ACCz_body` (3)
- World acceleration: `ACCx_world`, `ACCy_world`, `ACCz_world` (3)

`timestamp` is for ordering, sampling analysis, and segmentation; it is not a model feature. `user_id` is the target, never an input.

**Important:** Confirm the schema and feature order from the actual preprocessing outputs before model construction. Do not assume every file is identical merely because the inspected sample was.

## 3. Methodology decisions

1. **Task:** Participant identification, not gesture classification.
2. **Input:** 21 sensor channels over time, pending complete-dataset validation.
3. **Sequence length:** 150 time steps in the current preprocessing workflow.
4. **Gesture identity:** Not used as a model input.
5. **Candidate recurrent models:** Simple RNN, LSTM, GRU. Bi-LSTM is optional only if time and results justify it.
6. **Split:** Group recordings by source CSV so sequences originating from one CSV cannot appear in both train and test.
7. **Evaluation setting:** Known participants appear in both train and test, but source CSV groups are separated. This evaluates identification of known participants on separate recordings; it does not test generalization to unseen people.
8. **Metrics:** Accuracy, confusion matrix, macro precision, macro recall, macro F1.
9. **Test discipline:** Keep the held-out test set untouched during model selection and hyperparameter tuning.
10. **Reproducibility:** Fix random seeds and record model configurations, package versions, and results.

## 4. Completed work

### Notebook 1 — `01_data_exploration.ipynb`
The user reports that the EDA notebook was completed. Work covered:
- Recursive CSV loading and initial dataset inspection.
- Schema, types, missing values, duplicate checks, participant IDs.
- Timestamp interval / sampling-rate analysis.
- Sensor signal visualization.
- Descriptive statistics and exported EDA tables/figures.

The exact aggregate EDA values are not recorded in this handoff. Retrieve them from the notebook outputs or exported tables rather than inventing them.

### Notebook 2 — `02_preprocessing.ipynb`
The user reports running all cells. The workflow was designed to:
- Validate CSV schema and sensor features.
- Detect timestamp gaps.
- Segment candidate recordings.
- Validate sequence length, participant consistency, and finite sensor values.
- Construct `X`, `y`, source-file group IDs, and sequence metadata.
- Create a group-aware train/test split.
- Fit `StandardScaler` on the training split and transform the test split.
- Save processed arrays, scaler, metadata, and summary tables.

Previously reviewed checkpoints:
- Segmentation output was consistent with 1,000 CSV files × 10 candidate sequences = 10,000 sequences; each sequence had 150 rows; each source CSV had nine detected gaps; sample rate was approximately 100 Hz.
- Train/test distribution plot showed all 25 participants in both sets with broadly comparable counts.
- These are previously reported outputs. Recheck saved notebook outputs if exact values are needed for the final report.

## 5. Expected artifacts from Notebook 2

Exact filenames and directories must be confirmed in the notebook's save cells and the user's local filesystem. The notebook was designed to save:

- A compressed NumPy archive (`.npz`) containing `X_train`, `X_test`, `y_train`, `y_test`, `train_idx`, `test_idx`.
- A fitted scaler (`scaler.pkl`).
- `sequence_metadata.csv`.
- `preprocessing_file_summary.csv`.
- `train_test_participant_counts.csv`.

Interpretation:
- `X_train` / `X_test`: arrays shaped approximately `(number_of_sequences, 150, 21)`.
- `y_train` / `y_test`: participant labels corresponding to each sequence.
- `train_idx` / `test_idx`: indices for tracing split membership.
- `scaler.pkl`: training-fitted scaling parameters to apply consistently.
- Metadata and summary CSVs: traceability and audit trail for segmentation and split.

**Do not assume files exist just because the notebook was run.** Confirm the save messages and inspect the actual output directories before starting model code.

## 6. Important methodological caution: scaling and cross-validation

Notebook 2 fits a scaler on the complete training split before saving normalized arrays. This is valid for the final train/test workflow.

However, if hyperparameter tuning uses cross-validation within the training split, using the already globally scaled `X_train` means each CV validation fold has influenced the scaler's fitted statistics. To avoid this leakage:

- Preserve or regenerate the unscaled sequence data for the training split.
- Within each CV fold, fit a fresh scaler on that fold's training sequences only.
- Apply that fold scaler to that fold's validation sequences.
- After model/configuration selection, fit one scaler on the complete training split and transform the held-out test set.
- Never fit preprocessing on the held-out test set.

Implement this cleanly in the model-development pipeline. Do not discard the current work; the segmentation and split remain useful.

## 7. Current status

**Completed:** EDA and initial segmentation / preprocessing workflow.

**Next major phase:** Model development and experiments.

Before training:
- [ ] Confirm exact output paths and that all expected artifacts exist.
- [ ] Record exact final array shapes and number of sequences.
- [ ] Confirm class labels and participant counts.
- [ ] Confirm no source-file group overlap between train and test.
- [ ] Preserve access to unscaled sequences (or regenerate them) for fold-specific scaling.
- [ ] Decide baseline and training framework / environment.
- [ ] Set seeds and establish experiment logging.

## 8. Model-development plan

Recommended order:

1. Build a simple baseline (e.g., a classical model using carefully defined sequence summaries, or a small neural baseline) to establish a reference point.
2. Establish a consistent training/evaluation interface.
3. Implement a simple RNN.
4. Implement LSTM.
5. Implement GRU.
6. Tune hyperparameters using training-only group-aware cross-validation, with fold-specific scaling.
7. Select configurations based on validation results.
8. Retrain selected configurations on the full training split.
9. Evaluate each selected model on the held-out test set once.
10. Produce confusion matrices, metric tables, and comparisons.
11. Analyze participant-level performance and errors.
12. Save model checkpoints and experiment configurations where appropriate.

Potential hyperparameters to tune include hidden dimension, number of recurrent layers, dropout, learning rate, batch size, and number of epochs / early-stopping patience. Keep the search controlled and document the search space.

## 9. Reporting and interpretation reminders

- Report the exact split protocol and explain that the same participants are represented in both sets.
- Do not describe this as unseen-subject identification.
- Explain that gesture semantics are excluded from model inputs.
- State the sequence dimensions and sensor channels only after verifying the saved outputs.
- Include dataset counts, segmentation checks, split distribution, model comparison, and confusion matrix.
- Report macro metrics as well as accuracy because participant-wise performance may differ.
- Do not claim a model is successful based on training accuracy alone.

## 10. Repository conventions

- Keep raw dataset files out of Git.
- Keep large processed arrays and model checkpoints out of Git by default; use a documented external storage method if necessary.
- Commit notebooks, source code, README, status document, requirements, and reasonably sized report figures/tables.
- Keep notebook paths relative to the repository root structure.
- Update this file whenever a methodology decision changes or a major milestone is completed.

## 11. Handoff instruction for the next assistant/session

Continue from model-development planning. First ask the user to verify the actual preprocessing artifact paths / final shapes if not supplied. Do not recreate EDA or preprocessing unnecessarily. Before writing the training notebook, address fold-specific scaling leakage in cross-validation. Preserve the project definition: identify the participant from motion style, not the gesture meaning.
