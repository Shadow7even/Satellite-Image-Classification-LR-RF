# Satellite-Image-Classification-LR-RF (Summary)
A comparative analysis of Logistic Regression and Random Forest for Land Use and Land Cover (LULC) classification using the EuroSAT dataset. Features include HOG descriptors, PCA dimensionality reduction, and raw pixel flattening.

# EuroSAT Land Use Classification: Classical Machine Learning (In-Depth)
This repository contains the code for our comparative analysis of Logistic Regression and Random Forest applied to the EuroSAT benchmark dataset.

## How to Run the Code

**1. Set up your environment:**
Ensure you have the required libraries installed:
`pip install numpy pandas opencv-python scikit-learn scikit-image matplotlib requests joblib`

**2. Train the Models:**
Run the training script. This script will automatically create a `data/EuroSAT` folder (if you manually place the images there) and output the trained models into the `/models` directory.
`python train_models.py`

**3. Run the Analysis:**
Once the `.pkl` files are generated in the `/models` directory, run the analysis script. This script will download the dataset (if missing), load the saved models, and generate the accuracy charts and confusion matrices discussed in our IEEE report.
`python analysis_report.py`
