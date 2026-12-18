# Gesture Signature: Person Identification Using Smart-Glove Sensor Data

> **Project status:** Data exploration and initial preprocessing completed. Model development is the next major phase.

## 1. Overview

This project investigates whether a person's characteristic hand-motion patterns can be used to identify them from time-series data recorded by a sensor-equipped smart glove.

The central idea is **Gesture Signature**: different people may perform the same gesture with individually characteristic movement patterns. The objective is to identify **who performed a recording**, rather than to recognize the semantic meaning of the gesture.

The project uses the [ASL Sensor Dataglove Dataset](https://figshare.com/articles/dataset/ASL-Sensor-Dataglove-Dataset_zip/20031017).

## 2. Current approach

- **Task:** Multi-class participant identification.
- **Target:** `user_id`.
- **Input:** Time-series sensor measurements.
- **Gesture label:** Retained as metadata; not supplied as a model input.
- **Candidate models:** RNN, LSTM, and GRU.
- **Evaluation:** Accuracy, confusion matrix, macro precision, macro recall, and macro F1.
- **Validation principle:** Keep recordings from the same source CSV together when splitting data.

The current working sequence representation is 150 time steps × 21 sensor features per recording. This should be treated as the verified working schema only after the notebook's validation outputs confirm it across the complete dataset.

## 3. Repository structure

```text
gesture_signature/
├── data/
│   ├── raw/                 # Original dataset (not committed)
│   └── processed/           # Processed arrays and metadata (not committed)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_preprocessing.ipynb
├── src/                     # Reusable project code
├── results/
│   ├── figures/             # EDA and evaluation plots
│   └── tables/              # EDA, preprocessing and evaluation tables
├── models/                  # Saved model checkpoints (not committed by default)
├── PROJECT_STATUS.md        # Internal project handoff and task tracker
├── README.md
├── requirements.txt
└── .gitignore
```

## 4. Progress

### Completed
- Inspected the dataset structure and representative CSV recordings.
- Completed initial exploratory data analysis.
- Implemented and ran the preprocessing workflow.
- Detected and segmented candidate recordings from the CSV time series.
- Constructed sequence data and participant labels.
- Created a grouped train/test split to prevent source-file overlap.
- Applied feature scaling using training data and saved preprocessing artifacts.

### In progress / next
- Verify the saved artifacts and record the exact final sample counts and array shapes.
- Establish a simple baseline.
- Implement RNN, LSTM, and GRU models.
- Perform hyperparameter selection using training-only cross-validation.
- Fit preprocessing separately inside each CV fold to avoid leakage.
- Train selected configurations and evaluate once on the held-out test set.
- Compare models and prepare report-ready figures and tables.

See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the detailed internal status, methodological decisions, and remaining checklist.

## 5. Data and reproducibility

The original dataset is not included in this repository. Download it from the dataset source above and place its extracted participant folders under `data/raw/`, preserving the original folder/file structure expected by the notebooks.

Do not commit:
- Raw or processed dataset files unless there is a specific, approved reason.
- Virtual environments, Python caches, or local secrets.
- Large model checkpoints or generated artifacts by default.

Record package versions, random seeds, experiment configurations, and evaluation results as model development begins.

## 6. Running the notebooks

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Place the dataset under `data/raw/`.
4. Open the repository in VS Code or Jupyter.
5. Run the notebooks in order:
   - `01_data_exploration.ipynb`
   - `02_preprocessing.ipynb`

The notebooks use relative paths, so run them from the repository's expected directory structure. Select the same Python environment in the notebook kernel that you used to install the dependencies.

## 7. Important methodological note

The held-out test set must not be used for hyperparameter selection. During cross-validation, any learned preprocessing operation (including `StandardScaler`) must be fitted using only the training portion of each fold. After selecting the configuration, fit the scaler on the complete training split and apply it to the held-out test set.

The current evaluation setup concerns identification of participants represented in training, using separate source recordings. It is **not** an unseen-person / unseen-subject generalization experiment.
