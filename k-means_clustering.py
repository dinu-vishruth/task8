import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

# Load the dataset
try:
    df = pd.read_csv("Mall_Customers.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'Mall_Customers.csv' not found. Please make sure the file is in the correct directory.")
    exit()

# Display the first few rows and column information
print("\nDataset info:")
df.info()
print(df.head())

# Preprocessing
# Drop 'CustomerID' as it is a unique identifier and not useful for clustering
if 'CustomerID' in df.columns:
    df = df.drop('CustomerID', axis=1)

# Convert all object (string) columns to numeric using LabelEncoder
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        print(f"'{col}' column encoded.")

# Use the processed data for clustering
data = df.copy()
print("\nFinal data for clustering (first 5 rows):")
print(data.head())
print(data.dtypes)

# Step 1: Find the Optimal Number of Clusters (K) using the Elbow Method
wcss = []
K = range(1, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(data)
    wcss.append(kmeans.inertia_)

# Plot the Elbow curve to visualize the optimal K
plt.figure(figsize=(10, 6))
plt.plot(K, wcss, 'bo-')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.title('Elbow Method for Optimal K')
plt.grid(True)
plt.show()

print("\nBased on the elbow method plot, an optimal K is typically found where the curve 'bends'. A common choice for this dataset is K=5.")

# Step 2: Apply KMeans with the Optimal K
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)

# Fit the model and predict the cluster for each customer
df['Cluster'] = kmeans.fit_predict(data)
print(f"\nK-means clustering applied with K = {optimal_k}.")

# Step 3: Visualize the Clusters
# Use PCA to reduce the data to 2 dimensions for plotting
pca = PCA(n_components=2)
pca_components = pca.fit_transform(data)

# Add the PCA components to the DataFrame for plotting
df['PCA1'] = pca_components[:, 0]
df['PCA2'] = pca_components[:, 1]

# Plot the clusters using the PCA components
plt.figure(figsize=(10, 8))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=df, palette='viridis', s=100, alpha=0.8)
plt.title('Clusters Visualized with PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()
print("Clusters visualized successfully.")

# Step 4: Evaluate the Clustering with the Silhouette Score
score = silhouette_score(data, df['Cluster'])
print(f"\n✅ Silhouette Score: {score:.3f}")
print("A higher Silhouette Score indicates a more effective clustering result.")

# Display the size of each cluster
print("\nCluster Sizes:")
print(df['Cluster'].value_counts().sort_index())
