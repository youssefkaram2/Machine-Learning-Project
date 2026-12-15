# Machine Learning Course Project

Three machine learning tasks (numerical regression, image classification, text classification) and a Streamlit GUI that loads the saved models and predicts without retraining. Three bonus tasks are included: an Ensemble (Part B), an Arabic SMS spam notebook (Part C) and Linear Regression from scratch (Part A).

**Team:** Youssef Markos Essa (212401659), Youssef Karam Samir (212401404), Youssef Nashaat Soliman (212400882), Ahmed Mamdouh Ahmed (212300046), Mariam Saber Labib (212401091), Hend Mostafa Saad (212401363)

## Project structure

| Folder | Content |
|---|---|
| `part_a_numerical/` | Part A: used car price regression (Linear Regression, KNN Regressor) and the Bonus notebook `bonus_linear_regression_from_scratch.ipynb` |
| `part_b_images/` | Part B: flower image classification (Logistic Regression, KNN, K-Means, Ensemble bonus) |
| `part_c_text/` | Part C: SMS spam classification (Logistic Regression, Linear SVM) and the Bonus notebook `bonus_arabic_sms_classification.ipynb` |
| `gui/` | Part D: Streamlit app with three tabs |
| `models/` | Saved models used by the GUI (`.joblib`) |
| `Report/` | Project report (`Report.pdf`, `Report.docx`) |

## Datasets

| Part | Dataset | Source |
|---|---|---|
| A | Used car prices (`used_cars.csv`, 4009 raw rows) | [Kaggle: Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) |
| B | Flowers Recognition, 5 classes (daisy, dandelion, rose, sunflower, tulip) | [Kaggle: Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) |
| C | SMS Spam Collection (5,572 messages loaded) | [UCI: SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |
| Bonus (Arabic) | Arabic SMS spam data, stored in this repository as `part_c_text/data/Arabic_Spam_clean.csv` | [Arabic-SMS-Spam-Data (Arabic_Spam.csv)](https://github.com/KhalidAlsantali/Arabic-SMS-Spam-Data/blob/main/dataset/Arabic_Spam.csv) |
| Bonus (From scratch) | Same Part A data (saved splits in `part_a_numerical/data/`) | see Part A |

## Installation

Tested on Windows with Python 3.13.9. The pinned `numpy 2.3.5` needs Python 3.11 or newer. Other Python versions were not tested.

```powershell
python -m pip install -r requirements.txt
```

The package versions are pinned to the ones used to save the models in `models/`, to avoid scikit-learn version warnings when loading them.

## Launch the GUI

Run from the repository root (the folder that contains `gui/` and `models/`):

```powershell
python -m streamlit run gui/app.py
```

Then open http://localhost:8501. The GUI only loads the saved models from `models/`. It does not train anything and does not need the datasets.

| Tab | Input | Output |
|---|---|---|
| A: Car price | Car details (brand, fuel, year, mileage, horsepower, ...) | Predicted price from Linear Regression and KNN |
| B: Flower images | An uploaded image | Class from Logistic Regression, KNN, Ensemble (Bonus) and K-Means |
| C: Text | An English SMS message | Spam or ham from Logistic Regression and Linear SVM |

Tab C supports English messages only. The Arabic and the from-scratch bonuses are notebooks only and are not part of the GUI.

## Run the notebooks

Open each notebook in VS Code (or Jupyter) with the kernel that has the packages installed, then use Restart and Run All. Run the notebooks of each part in the order below, because later notebooks read files written by earlier ones.

**Part A** (`part_a_numerical/`): `01_eda.ipynb`, then `02_preprocessing.ipynb`, then `03_models_and_tuning.ipynb`. `cleaning.py` is imported by the notebooks.

**Part A Bonus** (`part_a_numerical/`): `bonus_linear_regression_from_scratch.ipynb`. Run it after the three notebooks above, because it reads the saved splits written by `02_preprocessing.ipynb` and the saved test results written by `03_models_and_tuning.ipynb`.

**Part B** (`part_b_images/`): the image folders are not included in the repository because of their size. Download the Flowers Recognition dataset from Kaggle (link in the Datasets table) and place the class folders (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`) in `part_b_images/data/flowers/`. Then run, in this order: `00_data_cleaning.ipynb` (selects and cleans 400 images per class into `flowers_cleaned/`), `01_preprocessing_features.ipynb`, and `02_models_and_tuning.ipynb` (includes the Ensemble bonus). The cleaning notebook is deterministic: re-running it from scratch gave the same 2000 file names on our machine. The GUI does not need the images, only the files in `models/`.

**Part C** (`part_c_text/`): `sms_classification.ipynb`.

**Part C Bonus** (`part_c_text/`): `bonus_arabic_sms_classification.ipynb`. It reads `data/Arabic_Spam_clean.csv` and is independent of the English notebook.

## Test results (each test set evaluated once)

| Part | Model | Result |
|---|---|---|
| A | Linear Regression | MAE 11,266 / RMSE 26,883 / R2 0.617 |
| A | KNN Regressor | MAE 9,316 / RMSE 20,452 / R2 0.778 |
| A (Bonus) | Linear Regression from scratch (gradient descent) | MAE 11,179 / RMSE 26,040 / R2 0.641 |
| B | Logistic Regression | Accuracy 0.7000 |
| B | KNN | Accuracy 0.6300 |
| B | K-Means (mapped to labels) | Accuracy 0.4167 (Silhouette 0.0839) |
| B (Bonus) | Ensemble, soft voting | Accuracy 0.6867 |
| C | Logistic Regression | Accuracy 0.9821 |
| C | Linear SVM | Accuracy 0.9809 |
| C (Bonus, Arabic) | Logistic Regression | Accuracy 0.8841 (69 test messages) |
| C (Bonus, Arabic) | Linear SVM | Accuracy 0.9130 (69 test messages) |

Details, confusion matrices and discussion are in the report.

## Bonus

| Bonus | Where | Notes |
|---|---|---|
| Ensemble | `part_b_images/02_models_and_tuning.ipynb` and GUI Tab B | Soft voting of Logistic Regression and KNN, weights chosen on the validation set. |
| Arabic text | `part_c_text/bonus_arabic_sms_classification.ipynb` | Arabic text normalization, TF-IDF, Logistic Regression and Linear SVM. The dataset is small, so the test set has only 69 messages and one message changes the accuracy by about 1.4%. Notebook only: no saved model and not in the GUI. |
| From scratch | `part_a_numerical/bonus_linear_regression_from_scratch.ipynb` | Linear Regression implemented with NumPy gradient descent. Learning rate and number of iterations are chosen on the validation set only (best: 0.05 and 5000). The result is close to the scikit-learn model but the coefficients are not identical. The Part A models and the GUI still use scikit-learn. |

## Splits and reproducibility

All parts use a 70 / 15 / 15 train / validation / test split (stratified for classification) with `random_state=42`. Hyperparameters are chosen on the validation set only. Scalers, encoders, vectorizers and PCA are fitted on the training set only.
