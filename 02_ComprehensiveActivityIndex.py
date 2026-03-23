import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import seaborn as sns

# Remove Chinese font dependency for international compatibility
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False


class SimpleCompositeIndex:
    def __init__(self, weight_method='pc1_only', n_components=2):
        """
        Comprehensive Activity Index (CAI) Construction Model

        Parameters:
        weight_method: str, Weighting method
            - 'pc1_only': Use only PC1 absolute loadings
            - 'variance_weighted': Variance-weighted absolute loadings of multiple PCs
            - 'equal_weighted': Equal weights
        n_components: int, Number of PCs for variance_weighted method
        """
        # Feature columns (Please ensure your sample_data.csv has these column names)
        self.feature_names = ['Basicity', 'Mass_Coefficient', 'Activity_Index']
        self.mean_values = None
        self.std_values = None
        self.weights = None
        self.pca_model = None
        self.standardized_data = None  # Store standardized data for visualization
        self.weight_method = weight_method
        self.n_components = n_components
        self.is_fitted = False

    def fit(self, data):
        """Train the Comprehensive Index Model"""
        print("=== CAI Construction Process ===")

        if not all(col in data.columns for col in self.feature_names):
            missing_cols = set(self.feature_names) - set(data.columns)
            raise ValueError(f"Missing columns in data: {missing_cols}")

        feature_data = data[self.feature_names].copy()
        print(f"Training data shape: {feature_data.shape}")

        if feature_data.isnull().any().any():
            print("Missing values detected. Filling with column means.")
            feature_data = feature_data.fillna(feature_data.mean())

        # Step 1: Z-score Standardization (Store parameters to prevent Data Leakage)
        print("\nStep 1: Z-score Standardization")
        self.mean_values = feature_data.mean().values
        self.std_values = feature_data.std().values

        self.standardized_data = (feature_data - self.mean_values) / self.std_values

        print("Standardization Parameters:")
        for i, feature in enumerate(self.feature_names):
            print(f"  {feature}: Mean={self.mean_values[i]:.4f}, Std={self.std_values[i]:.4f}")

        # Step 2: PCA Analysis
        print("\nStep 2: PCA Analysis")
        self.pca_model = PCA()
        self.pca_model.fit(self.standardized_data)

        pc1_loadings = self.pca_model.components_[0]
        pc1_variance_ratio = self.pca_model.explained_variance_ratio_[0]

        print(f"PC1 Explained Variance Ratio: {pc1_variance_ratio:.4f}")
        print(f"PC2 Explained Variance Ratio: {self.pca_model.explained_variance_ratio_[1]:.4f}")
        print(f"Cumulative Explained Variance (PC1+PC2): {sum(self.pca_model.explained_variance_ratio_[:2]):.4f}")

        # Step 3: Weight Calculation utilizing Absolute Loadings
        print(f"\nStep 3: Weight Calculation (Method: {self.weight_method})")

        if self.weight_method == 'pc1_only':
            abs_loadings = np.abs(pc1_loadings)
            self.weights = abs_loadings / np.sum(abs_loadings)
            print("Normalized using absolute PC1 loadings:")

        elif self.weight_method == 'variance_weighted':
            n_comp = min(self.n_components, len(self.feature_names))
            weighted_loadings = np.zeros(len(self.feature_names))

            print(f"Weighted by explained variance of the first {n_comp} PCs:")
            for i in range(n_comp):
                # Using Absolute Loadings to avoid quadratic distortion
                component_loadings = np.abs(self.pca_model.components_[i])
                variance_weight = self.pca_model.explained_variance_ratio_[i]
                weighted_loadings += component_loadings * variance_weight
                print(f"  PC{i + 1} (Weight={variance_weight:.3f}): {component_loadings}")

            self.weights = weighted_loadings / np.sum(weighted_loadings)

        elif self.weight_method == 'equal_weighted':
            self.weights = np.ones(len(self.feature_names)) / len(self.feature_names)
            print("Using equal weights:")

        else:
            raise ValueError(f"Unknown weight method: {self.weight_method}")

        print("Final Normalized Weights:")
        for i, feature in enumerate(self.feature_names):
            print(f"  {feature}: {self.weights[i]:.4f} ({self.weights[i] * 100:.1f}%)")

        self.is_fitted = True
        print("\nModel training completed!")
        return self

    def transform(self, data):
        """
        Calculate CAI for unseen data.
        Strictly applies training set parameters to prevent Data Leakage.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")

        feature_data = data[self.feature_names].copy()

        # Handle missing values using training set means
        if feature_data.isnull().any().any():
            for i, col in enumerate(self.feature_names):
                feature_data[col].fillna(self.mean_values[i], inplace=True)

        # Standardize using training set parameters
        standardized_data = (feature_data - self.mean_values) / self.std_values

        # Linear projection to calculate CAI
        composite_index = np.dot(standardized_data, self.weights)
        return composite_index

    def fit_transform(self, data):
        return self.fit(data).transform(data)

    def plot_pca_2d(self, data):
        """Plot PCA 2D Exploratory Analysis Figures"""
        if not self.is_fitted:
            print("Please fit the model first.")
            return

        pca_scores = self.pca_model.transform(self.standardized_data)
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. PC1 vs PC2 Scatter Plot
        scatter = axes[0, 0].scatter(pca_scores[:, 0], pca_scores[:, 1], c=range(len(pca_scores)), cmap='viridis',
                                     alpha=0.7, s=50)
        axes[0, 0].set_xlabel(f'PC1 ({self.pca_model.explained_variance_ratio_[0]:.3f})')
        axes[0, 0].set_ylabel(f'PC2 ({self.pca_model.explained_variance_ratio_[1]:.3f})')
        axes[0, 0].set_title('PCA 2D Scatter Plot')
        axes[0, 0].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[0, 0], label='Sample Index')

        # 2. PCA Biplot
        axes[0, 1].scatter(pca_scores[:, 0], pca_scores[:, 1], alpha=0.5, s=30, c='lightblue', label='Samples')
        loadings = self.pca_model.components_[:2].T
        max_loading = np.max(np.abs(loadings))
        scale_factor = max(np.max(np.abs(pca_scores[:, 0])), np.max(np.abs(pca_scores[:, 1]))) / max_loading * 0.8

        colors = ['red', 'green', 'blue']
        for i, (feature, color) in enumerate(zip(self.feature_names, colors)):
            axes[0, 1].arrow(0, 0, loadings[i, 0] * scale_factor, loadings[i, 1] * scale_factor, head_width=0.05,
                             head_length=0.05, fc=color, ec=color, linewidth=2)
            axes[0, 1].text(loadings[i, 0] * scale_factor * 1.1, loadings[i, 1] * scale_factor * 1.1, feature,
                            fontsize=10, ha='center', va='center',
                            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        axes[0, 1].set_xlabel(f'PC1 ({self.pca_model.explained_variance_ratio_[0]:.3f})')
        axes[0, 1].set_ylabel(f'PC2 ({self.pca_model.explained_variance_ratio_[1]:.3f})')
        axes[0, 1].set_title('PCA Loadings Vector Plot (Biplot)')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[0, 1].axvline(x=0, color='k', linestyle='-', alpha=0.3)
        axes[0, 1].legend()

        # 3. Explained Variance Bar Chart
        variance_ratio = self.pca_model.explained_variance_ratio_
        cumulative_variance = np.cumsum(variance_ratio)
        x_pos = range(1, len(variance_ratio) + 1)

        axes[1, 0].bar(x_pos, variance_ratio * 100, alpha=0.7, color='steelblue', label='Individual Variance')
        axes[1, 0].plot(x_pos, cumulative_variance * 100, 'ro-', label='Cumulative Variance', linewidth=2, markersize=6)
        axes[1, 0].set_xlabel('Principal Component')
        axes[1, 0].set_ylabel('Explained Variance Ratio (%)')
        axes[1, 0].set_title('Explained Variance by Principal Components')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels([f'PC{i}' for i in x_pos])
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        for i, (var, cum_var) in enumerate(zip(variance_ratio, cumulative_variance)):
            axes[1, 0].text(i + 1, var * 100 + 1, f'{var * 100:.1f}%', ha='center', va='bottom')
            axes[1, 0].text(i + 1, cum_var * 100 + 1, f'{cum_var * 100:.1f}%', ha='center', va='bottom')

        # 4. Loadings Matrix Heatmap
        loadings_matrix = self.pca_model.components_[:2].T
        im = axes[1, 1].imshow(loadings_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        axes[1, 1].set_xticks(range(2))
        axes[1, 1].set_xticklabels(['PC1', 'PC2'])
        axes[1, 1].set_yticks(range(len(self.feature_names)))
        axes[1, 1].set_yticklabels(self.feature_names)
        axes[1, 1].set_title('Loadings Matrix Heatmap')

        for i in range(len(self.feature_names)):
            for j in range(2):
                axes[1, 1].text(j, i, f'{loadings_matrix[i, j]:.3f}', ha="center", va="center",
                                color="white" if abs(loadings_matrix[i, j]) > 0.5 else "black")

        plt.colorbar(im, ax=axes[1, 1], label='Loading Value')
        plt.tight_layout()
        plt.show()

    def visualize_analysis(self, data):
        """Enhanced Visualization of CAI Results"""
        if not self.is_fitted:
            print("Please fit the model first.")
            return

        composite_index = self.transform(data)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. Feature Weights Bar Chart
        bars = axes[0, 0].bar(self.feature_names, self.weights, color=['skyblue', 'lightcoral', 'lightgreen'])
        axes[0, 0].set_title(f'Feature Weight Distribution\n(Method: {self.weight_method})')
        axes[0, 0].set_ylabel('Weight Value')
        for i, (v, bar) in enumerate(zip(self.weights, bars)):
            axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center')

        # 2. PC1 and PC2 Loadings Comparison
        pc1_loadings = self.pca_model.components_[0]
        pc2_loadings = self.pca_model.components_[1]
        x = np.arange(len(self.feature_names))
        width = 0.35

        axes[0, 1].bar(x - width / 2, pc1_loadings, width, label='PC1', alpha=0.8, color='orange')
        axes[0, 1].bar(x + width / 2, pc2_loadings, width, label='PC2', alpha=0.8, color='purple')
        axes[0, 1].set_title('Comparison of PC1 and PC2 Loadings')
        axes[0, 1].set_ylabel('Loading Value')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(self.feature_names)
        axes[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[0, 1].legend()

        for i, (v1, v2) in enumerate(zip(pc1_loadings, pc2_loadings)):
            axes[0, 1].text(i - width / 2, v1 + 0.02 if v1 >= 0 else v1 - 0.05, f'{v1:.3f}', ha='center',
                            va='bottom' if v1 >= 0 else 'top')
            axes[0, 1].text(i + width / 2, v2 + 0.02 if v2 >= 0 else v2 - 0.05, f'{v2:.3f}', ha='center',
                            va='bottom' if v2 >= 0 else 'top')

        # 3. CAI Distribution Histogram
        axes[1, 0].hist(composite_index, bins=20, alpha=0.7, color='gold', edgecolor='black')
        axes[1, 0].axvline(composite_index.mean(), color='red', linestyle='--',
                           label=f'Mean: {composite_index.mean():.3f}', linewidth=2)
        axes[1, 0].axvline(np.median(composite_index), color='blue', linestyle='--',
                           label=f'Median: {np.median(composite_index):.3f}', linewidth=2)
        axes[1, 0].set_title('Distribution of Comprehensive Activity Index (CAI)')
        axes[1, 0].set_xlabel('CAI Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()

        # 4. Feature Correlation Matrix
        feature_corr = data[self.feature_names].corr()
        sns.heatmap(feature_corr, annot=True, cmap='coolwarm', center=0, ax=axes[1, 1], square=True, fmt='.3f',
                    cbar_kws={'label': 'Pearson Correlation'})
        axes[1, 1].set_title('Feature Correlation Matrix')

        plt.tight_layout()
        plt.show()

        # Display PCA 2D figures
        self.plot_pca_2d(data)

        # Print Statistics
        print(f"\n=== CAI Statistical Summary ===")
        print(f"Sample Count: {len(composite_index)}")
        print(f"Mean: {composite_index.mean():.4f}")
        print(f"Standard Deviation: {composite_index.std():.4f}")
        print(f"Min: {composite_index.min():.4f}")
        print(f"Max: {composite_index.max():.4f}")
        print(f"Median: {np.median(composite_index):.4f}")

    def save_model(self, filepath):
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        model_params = {
            'mean_values': self.mean_values, 'std_values': self.std_values,
            'weights': self.weights, 'feature_names': self.feature_names,
            'pca_components': self.pca_model.components_,
            'explained_variance_ratio': self.pca_model.explained_variance_ratio_
        }
        np.savez(filepath, **model_params)
        print(f"Model saved to: {filepath}")


def main():
    # Modified to relative path to ensure reproducibility
    file_path = 'sample_data.csv'

    try:
        print("Reading data...")
        data = pd.read_csv(file_path)
        print(f"Data successfully loaded. Shape: {data.shape}")

        # Required columns (Ensure sample_data.csv matches these)
        required_cols = ['Basicity', 'Mass_Coefficient', 'Activity_Index']
        missing_cols = [col for col in required_cols if col not in data.columns]

        if missing_cols:
            print(f"Error: Missing columns in dataset: {missing_cols}")
            print(f"Please rename the columns in your CSV to match: {required_cols}")
            return

        print("\n=== Comparing Weighting Methods ===")
        methods = {
            'pc1_only': 'PC1 Only Method',
            'variance_weighted': 'Variance Weighted Method',
            'equal_weighted': 'Equal Weight Method'
        }
        results = {}

        for method, method_name in methods.items():
            print(f"\n--- {method_name} ---")
            model = SimpleCompositeIndex(weight_method=method, n_components=2)
            composite_index = model.fit_transform(data)
            results[method] = {'model': model, 'composite_index': composite_index, 'weights': model.weights.copy()}

        print(f"\n=== Weight Comparison Table ===")
        print(f"{'Feature':<20} {'PC1 Only':<15} {'Var Weighted':<15} {'Equal Weight':<15}")
        print("-" * 65)
        for i, feature in enumerate(required_cols):
            print(f"{feature:<20} {results['pc1_only']['weights'][i]:<15.3f} "
                  f"{results['variance_weighted']['weights'][i]:<15.3f} "
                  f"{results['equal_weighted']['weights'][i]:<15.3f}")

        # Proceeding with the primary method used in the paper (Variance Weighted)
        model = results['variance_weighted']['model']
        composite_index = results['variance_weighted']['composite_index']

        # Execute comprehensive visualizations
        model.visualize_analysis(data)

        # Predicting CAI for unseen data (Leakage Prevention Demonstration)
        print(f"\n=== Unseen Data Prediction Demonstration ===")
        new_data = data[required_cols].head(5)
        new_composite = model.transform(new_data)
        print("Predicted CAI for first 5 samples:")
        for i, idx in enumerate(new_data.index):
            print(f"Sample {idx}: {new_composite[i]:.4f}")

    except FileNotFoundError:
        print(f"Error: Cannot find file {file_path}. Please place it in the same directory.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")


if __name__ == "__main__":
    main()