Data-Driven Classification Framework for Metallurgical Slags
This repository contains the complete open-source Python codebase for the unsupervised machine learning framework designed to classify the reactivity of metallurgical slags based on their multidimensional oxide chemistry.

Overview
The framework integrates Principal Component Analysis (PCA) and K-means clustering to construct a physically interpretable Comprehensive Activity Index (CAI). It overcomes the multicollinearity of traditional empirical indices and strictly prevents data leakage by maintaining a consistent geometric feature space.

Repository Structure
The pipeline is divided into three core executable scripts to ensure full mathematical reproducibility:

01_SteelSlagClusterAnalysis.py:

Performs Z-score standardization and executes K-means clustering utilizing the k-means++ initialization.

Computes cluster validity indices: Silhouette Coefficient (SC), Calinski-Harabasz (CH), and Davies-Bouldin (DB).

02_ComprehensiveActivityIndex.py:

Constructs the CAI by linearly projecting multidimensional features.

Mathematical Rationale: Strictly utilizes absolute loadings as variance weights to avoid quadratic distortion.

03_Statistical_Validation.py:

Computes the Kruskal-Wallis H statistic based on rank sums.

Executes Dunn's post-hoc pairwise comparisons utilizing strict Bonferroni correction.

Generates distribution boxplots to visually confirm statistical significance.

Input Data Requirements & Reproducibility
The complete raw dataset of the metallurgical slag samples utilized in this study is provided directly within the manuscript (e.g., Table A1). Researchers wishing to fully reproduce these results can simply extract the data from the manuscript, save it as a sample_data.csv file, place it in the same directory as these scripts, and execute the pipeline directly.

Ensure your compiled CSV contains the following numeric columns:

For Script 02: Basicity, Mass_Coefficient, Activity_Index

For Script 03: Cluster_Label, Comprehensive_Index

Dependencies
To reproduce the results, ensure the following Python libraries are installed:

Bash
pip install pandas numpy scikit-learn scipy scikit-posthocs matplotlib seaborn
