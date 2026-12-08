

# Cancer Type Classification Using Gene Expression Data

## COSC 645 - Data Mining
Frostburg State University  
Charles Schuster  
Fall 2026

## Project Overview

This project explores the application of data mining and machine-learning techniques to classify cancer types using high-dimensional gene-expression data.

The project examines whether Principal Component Analysis (PCA) can reduce dataset dimensionality while maintaining classification performance and improving computational efficiency.

## Research Question

How effectively can machine-learning algorithms classify cancer types using high-dimensional gene-expression data, and how does dimensionality reduction affect model performance?

## Dataset

The project uses the Gene Expression Cancer RNA-Seq dataset from the UCI Machine Learning Repository. The dataset originated from The Cancer Genome Atlas (TCGA) Pan-Cancer project.

Dataset characteristics:

- 801 biological samples
- 20,531 gene-expression features
- Five cancer classifications
- No missing values
- 640 training samples
- 161 testing samples

### Cancer Classifications

| Classification | Cancer Type | Samples |
|---|---|---:|
| BRCA | Breast invasive carcinoma | 300 |
| KIRC | Kidney renal clear cell carcinoma | 146 |
| LUAD | Lung adenocarcinoma | 141 |
| PRAD | Prostate adenocarcinoma | 136 |
| COAD | Colon adenocarcinoma | 78 |

The numerical features represent RNA-Seq gene-expression measurements. The exact measurement units and original transformations are not explicitly defined in the UCI dataset documentation.

Dataset source:
https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq

## Technologies

- Python
- Visual Studio Code
- GitHub
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Methodology

The implementation includes:

1. Dataset inspection and exploratory data analysis
2. Stratified 80/20 training and testing split
3. Constant-feature removal using Variance Threshold
4. Feature standardization using StandardScaler
5. Principal Component Analysis
6. Machine-learning model training
7. Five-fold stratified cross-validation
8. Classification and computational efficiency comparisons
9. Results visualization

Preprocessing transformations were fitted using the appropriate training data to help prevent data leakage.

## Machine-Learning Algorithms

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- Linear Support Vector Machine (SVM)

## Principal Component Analysis Results

Following constant-feature removal, the complete training dataset contained 20,254 features.

| Variance Retained | Components | Dimensionality Reduction |
|---|---:|---:|
| 90% | 310 | 98.47% |
| 95% | 434 | 97.86% |
| 99% | 583 | 97.12% |

These explained-variance thresholds were calculated using the complete standardized training partition.

The final classification comparison evaluated the original features and PCA configurations containing 310 and 434 components.

## Baseline Model Results

| Model | Test Accuracy | Mean CV Accuracy |
|---|---:|---:|
| Logistic Regression | 98.14% | 99.53% |
| K-Nearest Neighbors | 97.52% | 99.84% |
| Gaussian Naive Bayes | 57.14% | 59.69% |
| Linear SVM | 100.00% | 100.00% |

## Classification Performance With and Without PCA

| Model | Original Features | PCA 310 | PCA 434 |
|---|---:|---:|---:|
| Logistic Regression | 99.53% | 99.84% | 99.84% |
| K-Nearest Neighbors | 99.84% | 99.38% | 99.69% |
| Gaussian Naive Bayes | 59.69% | 49.06% | 55.16% |
| Linear SVM | 100.00% | 99.84% | 99.84% |

Results represent mean five-fold cross-validation accuracy.

## Computational Efficiency

Mean pipeline fitting time includes preprocessing, PCA when applicable, and classifier training.

| Model | Original Features | PCA 310 | PCA 434 |
|---|---:|---:|---:|
| Logistic Regression | 1.73 sec. | 3.95 sec. | 4.47 sec. |
| K-Nearest Neighbors | 1.48 sec. | 3.73 sec. | 4.27 sec. |
| Gaussian Naive Bayes | 1.60 sec. | 3.76 sec. | 4.42 sec. |
| Linear SVM | 5.79 sec. | 3.73 sec. | 5.30 sec. |

## Key Findings

- Linear SVM achieved 100% accuracy during both baseline held-out testing and cross-validation.
- PCA reduced input dimensionality by approximately 98.47% using 310 principal components.
- Logistic Regression, KNN, and Linear SVM maintained cross-validation accuracy exceeding 99% following dimensionality reduction.
- Linear SVM with 310 components reduced pipeline fitting time by approximately 35.60%.
- PCA did not consistently improve accuracy or computational efficiency across all algorithms.

## Results and Visualizations

### PCA Explained Variance

![PCA Explained Variance](results/pca_explained_variance.png)

### PCA Cancer Classification Visualization

![PCA Cancer Scatter Plot](results/pca_cancer_scatter.png)

### Model Accuracy Comparison

![Model Accuracy Comparison](results/model_accuracy_comparison.png)

### Model Fitting Time Comparison

![Model Fitting Time Comparison](results/model_training_time_comparison.png)

### Accuracy vs. Feature Count

![Accuracy vs. Feature Count](results/accuracy_vs_feature_count.png)

### Linear SVM Confusion Matrix

![Linear SVM Confusion Matrix](results/linear_svm_confusion_matrix.png)

## Project Structure

- `data/raw/` - Original dataset files (download separately)
- `src/` - Python implementation scripts
- `results/` - Generated visualizations and evaluation results
- `requirements.txt` - Required Python libraries
- `README.md` - Project documentation

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/cschusterjr/FSU_COSC_645_Data_Mining.git
cd FSU_COSC_645_Data_Mining/Cancer-Gene-Expression-Classification_Project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the Dataset

Download the Gene Expression Cancer RNA-Seq dataset from:

https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq

Extract the following files into the project's `data/raw/` directory:

- data.csv
- labels.csv

Create the directory if it does not exist.

The raw dataset is excluded from GitHub through the project's .gitignore file.

## Running the Project

Execute the following scripts from the project directory:

```bash
python src/inspect_dataset.py
python src/exploratory_analysis.py
python src/preprocess_data.py
python src/pca_analysis.py
python src/train_models.py
python src/evaluate_models.py
python src/compare_pca_models.py
python src/visualize_model_results.py
```

Generated results and visualizations will be saved in the results directory.

## Project Limitations

- The dataset contains only 801 samples and five cancer classifications.
- The dataset does not contain non-cancer samples.
- The models have not been externally validated.
- PCA configurations were evaluated through cross-validation rather than held-out testing.
- PCA component counts were selected using exploratory analysis of the complete training partition.
- PCA components do not directly represent individual genes.
- Computational performance may vary depending on hardware and software configurations.

This project was developed for educational and research purposes and is not intended to serve as a clinical diagnostic tool.

## Project Status

| Milestone | Status |
|---|---|
| Environment and GitHub Setup | Completed |
| Dataset Inspection and Exploratory Analysis | Completed |
| Data Preprocessing | Completed |
| Principal Component Analysis | Completed |
| Machine-Learning Model Development | Completed |
| Model Evaluation and Comparison | Completed |
| Final Visualizations and Documentation | Completed |

**Final Project Status: Complete**

## References

Fiorini, S. (2016). Gene expression cancer RNA-Seq [Data set]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5R88H

Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments.
https://doi.org/10.1098/rsta.2015.0202

National Cancer Institute. (n.d.). Bioinformatics pipeline: mRNA analysis.
https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
https://jmlr.org/papers/v12/pedregosa11a.html

