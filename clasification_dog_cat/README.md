# Cats vs. Dogs Image Classification (`Chats vs Chiens`) (15/05/2026)

An image classification pipeline built with Python, `scikit-image` (HOG feature extraction), and `scikit-learn` (`MLPClassifier`) to distinguish between cat and dog images from the Kaggle Cats and Dogs dataset.

## Project Overview

This notebook implements an end-to-end classical machine learning workflow in Google Colab / Google Drive:

* **Kaggle & Environment Setup:** Installs the `kaggle` CLI, configures `~/.kaggle/kaggle.json` with `600` permissions, and verifies API access.
* **Data Extraction:** Unzips `kagglecatsanddogs_5340.zip` from Google Drive into a local directory (`./my_data`) for faster I/O.
* **Feature Extraction (HOG):** Loads images from the `Cat` and `Dog` directories (2,500 images per class), converts them to grayscale, resizes them to `(64, 128)`, extracts **Histogram of Oriented Gradients (HOG)** features, and skips corrupted image files.
* **Model Training & Evaluation (MLP):** Splits the dataset into 80% training and 20% testing (`stratify=y`), standardizes features using `StandardScaler`, and trains a multi-layer perceptron (`MLPClassifier`) with hidden layers `(256, 128, 64)`, `relu` activation, `adam` optimizer, and `early_stopping=True`.
* **Saving Artifacts:** Exports extracted features and labels (`X_features_25k.npy`, `y_labels_25k.npy`) and saves the trained model (`cat_dog_mlp_model_75.pkl`) using `joblib` on Google Drive.

## Workflow & Key Details

| Stage | Description / Configuration | Saved Artifacts / Outputs |
| :--- | :--- | :--- |
| **Dataset** | Kaggle Cats and Dogs (`kagglecatsanddogs_5340.zip`), 2,500 images per class (`Cat`, `Dog`) | Extracted under `./my_data` |
| **Preprocessing & Features** | Grayscale conversion, resize to `(64, 128)`, HOG feature extraction, corrupted file handling | `X_features_25k.npy`, `y_labels_25k.npy` |
| **Train / Test Split** | 80% train / 20% test with stratified sampling (`stratify=y`) | Scaled with `StandardScaler` |
| **Classifier** | `MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam', early_stopping=True)` | `cat_dog_mlp_model_75.pkl` (~0.71 test accuracy) |

## Notes & Potential Improvements

* **Save the `StandardScaler`:** `StandardScaler` is fitted on training features and applied to test features, so saving the scaler alongside the model (`joblib`) is recommended before running inference on new images.
* **Model & Feature Upgrades:** While HOG + MLP provides a fast baseline (~0.71 accuracy on the test set), using a Convolutional Neural Network (CNN) or Transfer Learning (e.g., ResNet or MobileNet) typically achieves substantially higher accuracy on natural images.
* **Repository File Naming:** Ensure the notebook file uses the `.ipynb` extension and keep this documentation in `README.md`.

## Author

* **Yassine REGUI**