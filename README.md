# CSE422 Project — Resting ECG (`restecg`) Classification & Clustering

**Author:** Talha Siddiquee (ID: `24101564`)  
**Course:** CSE422 (Artificial Intelligence)  
**Task:** Multi-class classification and unsupervised clustering on clinical heart disease data to predict resting electrocardiographic results (`restecg`).

## Project Files

- `heart_disease_restecg_classification.ipynb` — Full Colab/Jupyter notebook covering EDA, preprocessing, supervised classification, unsupervised clustering, and model evaluation.
- `heart_disease_restecg_dataset.csv` — Dataset containing 920 patient records and 16 clinical features (Cleveland, Hungary, Switzerland, and VA Long Beach cohorts).

## Dataset Overview

- **Original Shape:** 920 rows × 16 features (8 numerical, 8 categorical)
- **Target Variable (`restecg`):**
  - `normal` (551)
  - `lv hypertrophy` (188)
  - `st-t abnormality` (179)

## Machine Learning Pipeline

1. **Exploratory Data Analysis (EDA):**
   - Feature type breakdown, summary statistics, and target class distribution.
   - Relationship visualizations (`age` and `thalch` vs. `restecg`) and post-preprocessing correlation heatmap.
2. **Data Preprocessing:**
   - Dropped rows with missing `restecg` target values (920 → 918).
   - Dropped `id` and high-missingness `ca` columns.
   - Imputed categorical missing values (`thal`, `slope`, `fbs`, `exang`) using mode and numerical missing values (`trestbps`, `chol`, `thalch`, `oldpeak`) using mean.
   - Removed 2 duplicate rows (918 → 916 rows × 14 columns).
   - Applied categorical encoding, stratified 80/20 train-test split (`random_state=42`), and `StandardScaler` feature scaling.
3. **Modeling:**
   - **K-Nearest Neighbors (KNN):** `n_neighbors=5`
   - **Logistic Regression:** `max_iter=1000`, `random_state=42`
   - **Neural Network (TensorFlow/Keras):** `Sequential` MLP (`Dense(16, relu)` → `Dense(8, relu)` → `Dense(3, softmax)`), trained with Adam optimizer and sparse categorical cross-entropy for 50 epochs (`batch_size=8`, `validation_split=0.2`).
   - **K-Means Clustering (Unsupervised):** `n_clusters=3` on standardized features, projected to 2D via PCA for visualization (cluster sizes: 272, 382, 262).

## Model Evaluation Summary

Evaluation metrics computed on the held-out 20% test set (weighted averages for Precision, Recall, and F1):

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| K-Nearest Neighbors (KNN) | 0.54 | 0.52 | 0.54 | 0.52 |
| Logistic Regression | 0.59 | 0.58 | 0.59 | 0.58 |
| Neural Network (MLP) | 0.59 | 0.58 | 0.59 | 0.58 |

The notebook also includes confusion matrices for each classifier, training/validation loss curves for the neural network, and a micro-average ROC-AUC curve comparison across all three supervised models.

## Running the Notebook

### Google Colab
1. Open `heart_disease_restecg_classification.ipynb` in Google Colab.
2. Upload `heart_disease_restecg_dataset.csv` to the Colab runtime working directory.
3. Run all cells.

### Locally
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
jupyter notebook heart_disease_restecg_classification.ipynb
```
