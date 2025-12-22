# License
This project is licensed under the MIT License.

# Concentric Fibonacci Square Block Feature Engineering for Osteoporosis Screening
This repository contains Jupyter Notebook (.ipynb) implementations for an interpretable machine learning pipeline that performs osteoporosis screening using knee X-ray images.
The project proposes a Fibonacci-based concentric square region partitioning strategy combined with handcrafted feature extraction and classical machine learning models.

# Project Overview
Osteoporosis and osteopenia reduce bone strength and increase fracture risk. Although DXA scans are the gold standard, they are expensive and not always available, especially in resource-limited settings.
This project explores whether routine knee X-ray images can be used as a lightweight screening tool.

Instead of deep learning, this approach focuses on:
- Handcrafted, interpretable features
- Geometrically meaningful image regions
- Classical ML models suitable for small datasets

# Key Idea
- Resize knee X-ray images to 289 × 289
- Partition the image into 9 concentric square regions using Fibonacci radii
  F = [3, 5, 8, 13, 21, 34, 55, 89, 144]
- Convert nested squares into non-overlapping ring regions
- Extract 10 handcrafted features per region
- Combine them into a 90-dimensional feature vector
- Train and evaluate 10 classical ML classifiers

# Dataset
- Total images: 616 knee X-rays
- Classes:
  - 0 : Normal (221 images)
  - 1 : Osteopenia (154 images)
  - 2 : Osteoporosis (241 images)

# Preprocessing Steps
- Resize to 289 × 289
- Grayscale conversion
- Intensity normalization
- Center alignment of knee joint

# Feature Extraction (Per Region)
Each Fibonacci region contributes 10 features:

1) Median intensity
2) Intensity variance
3) GLCM homogeneity
4) GLRLM long run emphasis
5) GLSZM zone percentage
6) DCT DC energy
7) Permutation entropy
8) Laplacian variance
9) Compactness
10) Approximate Lyapunov exponent
- Total features per image: 9 regions × 10 = 90 features

# Machine Learning Models Used
The following classifiers are implemented and evaluated:

1) Support Vector Machine (Linear)
2) SVM (Polynomial Kernel)
3) SVM (RBF Kernel)
4) SVM (Sigmoid Kernel)
5) K-Nearest Neighbors (KNN)
6) Random Forest
7) Logistic Regression
8) Decision Tree
9) Gradient Boosting
10) Gaussian Naive Bayes

# Experimental Setup
- Train–Test Splits:
  - 60 / 40
  - 70 / 30
  - 80 / 20
  - 90 / 10
- Evaluation Metrics:
  - Accuracy
  - Precision, Recall, F1-score (macro-averaged)
  - Confusion matrices
  - ROC curves and ROC-AUC

# Key Results
- Best-performing models:
  - Gradient Boosting
  - Random Forest
  - SVM with RBF kernel
- Achieved ~0.60–0.71 accuracy across splits
- Osteopenia remains the hardest class due to its transitional nature
- 70/30 and 80/20 splits provide the most reliable performance estimates
