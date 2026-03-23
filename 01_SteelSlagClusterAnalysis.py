import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')

# Remove Chinese font dependency, use standard sans-serif for international compatibility
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False


class SteelSlagClusterAnalysis:
    def __init__(self, file_path):
        """
        Initialize the Steel Slag Cluster Analysis class
        """
        self.file_path = file_path
        self.data = None
        self.original_data = None  # Store original data (including sequence/ID column)
        self.scaled_data = None
        self.scaler = StandardScaler()

    def load_and_preprocess_data(self):
        """
        Load and preprocess data, excluding the first "Sequence/ID" column if it exists
        """
        try:
            # Try reading data with multiple encoding formats
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig', 'latin1', 'cp1252']

            for encoding in encodings:
                try:
                    print(f"Attempting to read data with {encoding} encoding...")
                    self.original_data = pd.read_csv(self.file_path, encoding=encoding)
                    print(f"Successfully loaded data using {encoding} encoding.")
                    break
                except UnicodeDecodeError:
                    continue
                except Exception as e:
                    print(f"Other error occurred using {encoding} encoding: {e}")
                    continue
            else:
                raise Exception("Failed to read file with all attempted encoding formats.")

            print(f"Steel slag data loaded successfully. Shape: {self.original_data.shape}")
            print(f"Original columns: {list(self.original_data.columns)}")

            # Check and remove the first column (sequence/ID column)
            first_column = self.original_data.columns[0]
            print(f"First column name: '{first_column}'")

            # Check if the first column is a sequence/ID column (common names in Chinese/English)
            sequence_indicators = ['序号', '编号', 'id', 'index', 'no', '号码', '序列', 'num']
            is_sequence_column = False

            for indicator in sequence_indicators:
                if indicator.lower() in first_column.lower():
                    is_sequence_column = True
                    break

            # Or check if the first column contains continuous sequence numbers
            if not is_sequence_column:
                try:
                    first_col_values = pd.to_numeric(self.original_data[first_column], errors='coerce')
                    if first_col_values.notna().all():
                        sorted_values = sorted(first_col_values.dropna())
                        if (sorted_values == list(range(1, len(sorted_values) + 1)) or
                                sorted_values == list(range(0, len(sorted_values))) or
                                sorted_values == list(range(len(sorted_values)))):
                            is_sequence_column = True
                            print(f"Detected first column '{first_column}' as a continuous sequence.")
                except:
                    pass

            if is_sequence_column:
                print(f"Removing sequence column: '{first_column}'")
                self.data = self.original_data.iloc[:, 1:].copy()
            else:
                print(f"First column '{first_column}' is not recognized as a sequence column, keeping as feature.")
                self.data = self.original_data.copy()

            print(f"Data shape after processing: {self.data.shape}")

            # Check missing values
            missing_values = self.data.isnull().sum()
            if missing_values.any():
                print(f"\nMissing values summary:\n{missing_values[missing_values > 0]}")
                numeric_columns = self.data.select_dtypes(include=[np.number]).columns
                self.data[numeric_columns] = self.data[numeric_columns].fillna(self.data[numeric_columns].mean())
                print("Filled missing values in numerical columns with column means.")

            # Select numerical columns for clustering
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns
            if len(numeric_columns) == 0:
                raise Exception("No numerical columns found for clustering analysis.")

            self.data = self.data[numeric_columns]
            print(f"\nNumerical features used for clustering: {list(numeric_columns)}")

            print(f"\nData Descriptive Statistics:")
            print(self.data.describe().round(4))

            # Standardize the data
            self.scaled_data = self.scaler.fit_transform(self.data)
            print("\nData standardization (Z-score) completed.")

            return True

        except Exception as e:
            print(f"Data loading failed: {e}")
            return False

    def elbow_method(self, max_k=10):
        """
        Elbow method analysis
        """
        inertias = []
        k_range = range(1, max_k + 1)

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.scaled_data)
            inertias.append(kmeans.inertia_)

        plt.figure(figsize=(10, 6))
        plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
        plt.title('Elbow Method for Optimal k', fontsize=16)
        plt.xlabel('Number of Clusters (k)', fontsize=12)
        plt.ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
        plt.grid(True, alpha=0.3)

        for i, v in enumerate(inertias):
            plt.annotate(f'{v:.2f}', (k_range[i], v),
                         textcoords="offset points", xytext=(0, 10), ha='center')

        plt.tight_layout()
        plt.show()
        return inertias

    def silhouette_analysis(self, max_k=10):
        """
        Silhouette score analysis
        """
        silhouette_scores = []
        k_range = range(2, max_k + 1)

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(self.scaled_data)
            silhouette_avg = silhouette_score(self.scaled_data, cluster_labels)
            silhouette_scores.append(silhouette_avg)

        plt.figure(figsize=(10, 6))
        plt.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
        plt.title('Silhouette Analysis for Optimal k', fontsize=16)
        plt.xlabel('Number of Clusters (k)', fontsize=12)
        plt.ylabel('Average Silhouette Score', fontsize=12)
        plt.grid(True, alpha=0.3)

        for i, v in enumerate(silhouette_scores):
            plt.annotate(f'{v:.3f}', (k_range[i], v),
                         textcoords="offset points", xytext=(0, 10), ha='center')

        plt.tight_layout()
        plt.show()

        print("Silhouette scores for each k:")
        for k, score in zip(k_range, silhouette_scores):
            print(f"k={k}: {score:.4f}")

        return silhouette_scores

    def comprehensive_evaluation(self, max_k=10):
        """
        Comprehensive evaluation method (SC, CH, DB indices)
        """
        k_range = range(2, max_k + 1)
        metrics = {'silhouette': [], 'calinski_harabasz': [], 'davies_bouldin': []}

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(self.scaled_data)

            metrics['silhouette'].append(silhouette_score(self.scaled_data, cluster_labels))
            metrics['calinski_harabasz'].append(calinski_harabasz_score(self.scaled_data, cluster_labels))
            metrics['davies_bouldin'].append(davies_bouldin_score(self.scaled_data, cluster_labels))

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].plot(k_range, metrics['silhouette'], 'bo-', linewidth=2, markersize=8)
        axes[0].set_title('Silhouette Score (Maximize)', fontsize=14)
        axes[0].set_xlabel('Number of Clusters (k)')
        axes[0].set_ylabel('Silhouette Score')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(k_range, metrics['calinski_harabasz'], 'ro-', linewidth=2, markersize=8)
        axes[1].set_title('Calinski-Harabasz Index (Maximize)', fontsize=14)
        axes[1].set_xlabel('Number of Clusters (k)')
        axes[1].set_ylabel('CH Index')
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(k_range, metrics['davies_bouldin'], 'go-', linewidth=2, markersize=8)
        axes[2].set_title('Davies-Bouldin Index (Minimize)', fontsize=14)
        axes[2].set_xlabel('Number of Clusters (k)')
        axes[2].set_ylabel('DB Index')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        print("\nDetailed evaluation metrics:")
        print("k\tSilhouette\tCH Index\tDB Index")
        print("-" * 50)
        for i, k in enumerate(k_range):
            print(
                f"{k}\t{metrics['silhouette'][i]:.4f}\t\t{metrics['calinski_harabasz'][i]:.2f}\t\t{metrics['davies_bouldin'][i]:.4f}")

        return metrics

    def perform_clustering(self, k):
        """
        Execute K-means clustering
        """
        print(f"\nExecuting K-means clustering with k={k}")
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=500)
        cluster_labels = kmeans.fit_predict(self.scaled_data)

        result_data = self.data.copy()
        result_data['Cluster_Label'] = cluster_labels

        sil_score = silhouette_score(self.scaled_data, cluster_labels)
        ch_score = calinski_harabasz_score(self.scaled_data, cluster_labels)
        db_score = davies_bouldin_score(self.scaled_data, cluster_labels)

        print(f"Cluster Evaluation Metrics:")
        print(f"Silhouette Score: {sil_score:.4f}")
        print(f"Calinski-Harabasz Index: {ch_score:.2f}")
        print(f"Davies-Bouldin Index: {db_score:.4f}")

        return kmeans, cluster_labels, result_data

    def visualize_clusters(self, cluster_labels, k):
        """
        Visualize clustering results using PCA
        """
        pca = PCA(n_components=2)
        data_2d = pca.fit_transform(self.scaled_data)

        plt.figure(figsize=(10, 7))
        scatter = plt.scatter(data_2d[:, 0], data_2d[:, 1], c=cluster_labels, cmap='viridis', alpha=0.7, s=60)
        plt.title(f'K-means Clustering Results (k={k})\nPCA Dimensionality Reduction', fontsize=16)
        plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%})')
        plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%})')
        plt.colorbar(scatter, label='Cluster Label')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def analyze_clusters(self, result_data):
        """
        Analyze cluster characteristics and generate heatmap
        """
        cluster_counts = result_data['Cluster_Label'].value_counts().sort_index()
        print("\nSample count per cluster:")
        for cluster, count in cluster_counts.items():
            print(f"Cluster {cluster}: {count} samples ({count / len(result_data) * 100:.1f}%)")

        numeric_columns = result_data.select_dtypes(include=[np.number]).columns.drop('Cluster_Label')
        cluster_means = result_data.groupby('Cluster_Label')[numeric_columns].mean()

        print(f"\nFeature means per cluster:")
        print(cluster_means.round(4))

        plt.figure(figsize=(12, 8))
        sns.heatmap(cluster_means.T, annot=True, cmap='RdYlBu_r', fmt='.3f', cbar_kws={'label': 'Feature Value'})
        plt.title('Comparison of Feature Means Across Clusters', fontsize=16)
        plt.xlabel('Cluster Label')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.show()

        return cluster_means

    def run_analysis_with_k(self, k):
        """
        Run clustering analysis with a specified k value
        """
        print(f"\n=== Target K-means Clustering Analysis (k={k}) ===\n")
        if not self.load_and_preprocess_data():
            return

        kmeans, cluster_labels, result_data = self.perform_clustering(k)
        self.visualize_clusters(cluster_labels, k)
        cluster_means = self.analyze_clusters(result_data)

        # Save results
        output_path = self.file_path.replace('.csv', f'_clustering_k{k}_results.csv')

        if hasattr(self, 'original_data') and self.original_data is not None:
            complete_result = self.original_data.copy()
            complete_result['Cluster_Label'] = cluster_labels
        else:
            complete_result = result_data.copy()

        complete_result.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\nClustering results successfully saved to: {output_path}")

        return {'k': k, 'kmeans_model': kmeans, 'cluster_labels': cluster_labels, 'result_data': result_data}

    def explore_different_k_values(self, max_k=10):
        """
        Explore different k values (Exploratory Analysis)
        """
        print("=== Exploratory Analysis of K-means Clustering ===\n")
        if not self.load_and_preprocess_data():
            return

        print("\n" + "=" * 50)
        print("1. Elbow Method Analysis")
        print("=" * 50)
        inertias = self.elbow_method(max_k)

        print("\n" + "=" * 50)
        print("2. Silhouette Analysis")
        print("=" * 50)
        silhouette_scores = self.silhouette_analysis(max_k)

        print("\n" + "=" * 50)
        print("3. Comprehensive Evaluation Analysis")
        print("=" * 50)
        metrics = self.comprehensive_evaluation(max_k)

        print(f"\nExploratory analysis completed. Proceeding to target clustering...")
        return {'inertias': inertias, 'silhouette_scores': silhouette_scores, 'metrics': metrics}


# Main Execution
if __name__ == "__main__":
    # Updated to relative path for full reproducibility by reviewers
    file_path = 'sample_data.csv'

    analyzer = SteelSlagClusterAnalysis(file_path)

    # 1. Exploratory Analysis to justify the selection of optimal K
    print("Starting exploratory analysis...")
    exploration_results = analyzer.explore_different_k_values(max_k=10)

    # 2. Targeted Analysis using the identified optimal k (e.g., k=3 based on the paper)
    results = analyzer.run_analysis_with_k(k=3)