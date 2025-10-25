import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

# Load dataset
df = pd.read_csv('Mall_Customers.csv')

# Encode gender
df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})

# Select features
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
x = StandardScaler().fit_transform(df[features])

# KMeans clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init='auto')
df['Cluster'] = kmeans.fit_predict(x)

# t-SNE dimensionality reduction
tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
x_embedded = tsne.fit_transform(x)

# Visualization
plt.figure(figsize=(8,6))
plt.scatter(x_embedded[:, 0], x_embedded[:, 1], c=df['Cluster'], cmap='viridis')
plt.title('Customer Segments via KMeans + t-SNE')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.colorbar(label='Cluster')
plt.show()
