# Human Activity Recognition using Smartphone Accelerometer Data

## Overview

This project explores **six-class human activity recognition** using
processed, feature-based datasets derived from the **WISDM (Wireless
Sensor Data Mining) project**. The original WISDM study collected
smartphone accelerometer data while participants performed everyday
physical activities.

The task is to classify each activity segment into one of six categories
using extracted features from the accelerometer data.

This repository contains a feature-based machine learning workflow
developed for a Kaggle challenge based on the WISDM data.

## Activities

The classification task covers six physical activities:

-   Walking
-   Jogging
-   Upstairs
-   Downstairs
-   Standing
-   Sitting

## Dataset

The notebook uses the processed feature datasets supplied for the
challenge:

-   `train_feature.csv` --- training data, including activity labels.
-   `test_feature.csv` --- test data, without activity labels.

The notebook uses the `id` and `user` columns as identifiers and the
`activity` column as the target label in the training data. The
remaining columns are used as model features.

The original dataset is associated with the WISDM project at Fordham
University. Refer to the dataset page and original research paper below
for source information. The processed CSV files should be obtained from
the relevant Kaggle challenge or dataset provider; they are not included
in this repository unless added separately.

## Approach

The notebook follows a feature-based machine learning approach.

### 1. Data inspection and preparation

-   Load and inspect the training and test datasets.
-   Examine dataset structure and summary statistics.
-   Separate input features from activity labels.
-   Encode activity labels for model training.
-   Check for missing and infinite values and handle them through
    imputation.

### 2. Exploratory data analysis

-   Examine feature distributions, including accelerometer-derived means
    and standard deviations.
-   Use visualisations to explore the data.
-   Apply Principal Component Analysis (PCA) to investigate feature
    variance and lower-dimensional representations.
-   Explore clustering patterns using Gaussian Mixture Models.

### 3. Feature scaling

Apply `StandardScaler` to standardise the feature data before training
models. The scaler is fitted on the training features and then applied
to the test features.

### 4. Model development and evaluation

The notebook experiments with several traditional machine learning
classifiers:

-   Random Forest
-   Support Vector Machine (SVM)
-   Logistic Regression
-   Bernoulli Naive Bayes

It also explores model optimisation using:

-   `GridSearchCV` and `RandomizedSearchCV`
-   Stratified train/validation splits
-   Accuracy, balanced accuracy, weighted F1-score and multi-class
    ROC-AUC, depending on the experiment
-   Random Forest feature importance
-   Dimensionality reduction with PCA
-   Feature selection using `SelectKBest` and `SelectFromModel`

### 5. Kaggle predictions

Trained models are used to predict activity labels for the test dataset.
Predictions are converted back to their original activity names and
exported as CSV submission files.

## Result

The notebook records a **Kaggle public score of 0.80178** for the tuned
Random Forest experiment.

Other baseline scores recorded in the notebook include:

  Model / experiment              Kaggle public score
  ----------------------------- ---------------------
  Tuned Random Forest                         0.80178
  Basic Random Forest                         0.78967
  Basic SVM                                   0.75061
  Basic Logistic Regression                   0.74173
  Basic Bernoulli Naive Bayes                 0.61749

These are the public scores recorded during the challenge, not a
guarantee of performance on other datasets. Results may vary depending
on the data split, preprocessing and model settings.

## Technologies and libraries

-   Python
-   pandas
-   NumPy
-   scikit-learn
-   Matplotlib
-   Jupyter Notebook

## Running the notebook

1.  Clone or download this repository.

2.  Download the challenge datasets and place `train_feature.csv` and
    `test_feature.csv` in the data directory expected by the notebook.

3.  Install the required Python libraries:

    ``` bash
    pip install pandas numpy scikit-learn matplotlib jupyter
    ```

4.  Open `Feature_based_approach.ipynb` in Jupyter Notebook or Google
    Colab.

5.  Update the `workpath` variable near the start of the notebook so it
    points to the folder containing the CSV files.

6.  Run the notebook cells in order.

## Repository contents

-   `Feature_based_approach.ipynb` --- data exploration, preprocessing,
    feature analysis, model training, hyperparameter tuning and Kaggle
    prediction workflow.
-   `README.md` --- project documentation.
-   Dataset CSV files --- obtain separately from the Kaggle challenge or
    dataset source, subject to its terms.

## References

Kwapisz, J. R., Weiss, G. M., & Moore, S. A. (2010). **Activity
Recognition using Cell Phone Accelerometers.**

WISDM (Wireless Sensor Data Mining) project, Fordham University:\
https://www.cis.fordham.edu/wisdm/

## Notes

This notebook focuses on the **feature-based approach** using the
processed feature dataset. It does not describe a separate deep-learning
pipeline trained directly on raw accelerometer signals.

The work was completed as part of a Kaggle-style human activity
recognition challenge and is intended to demonstrate data exploration,
preprocessing, feature analysis, model comparison and hyperparameter
optimisation.
