
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

df = pd.read_csv("../data/Mall_Customers.csv")

if "Gender" in df.columns:
    gender_col = "Gender"
elif "Genre" in df.columns:
    gender_col = "Genre"
else:
    gender_col = None

df = df.drop_duplicates()
df = df.dropna()

if gender_col is not None:
    le = LabelEncoder()
    df["Gender_num"] = le.fit_transform(df[gender_col])

features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
k_values = range(1, 11)

for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(k_values, inertia, marker="o")
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.grid(True)
plt.tight_layout()
plt.savefig("../outputs/elbow_plot.png")
plt.close()

optimal_k = 5

kmeans = KMeans(n_clusters=optimal_k, n_init=20, random_state=42)
labels = kmeans.fit_predict(X_scaled)

df["Cluster"] = labels

sil_score = silhouette_score(X_scaled, labels)
db_index = davies_bouldin_score(X_scaled, labels)
ch_index = calinski_harabasz_score(X_scaled, labels)

plt.figure(figsize=(7, 5))
sns.scatterplot(
    x=df["Age"],
    y=df["Spending Score (1-100)"],
    hue=df["Cluster"],
    palette="Set1",
)
plt.title("Clusters by Age vs Spending Score")
plt.tight_layout()
plt.savefig("../outputs/age_spending_clusters.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.scatterplot(
    x=df["Annual Income (k$)"],
    y=df["Spending Score (1-100)"],
    hue=df["Cluster"],
    palette="Set2",
)
plt.title("Clusters by Income vs Spending Score")
plt.tight_layout()
plt.savefig("../outputs/income_spending_clusters.png")
plt.close()

df.to_csv("../outputs/Mall_Customers_with_clusters.csv", index=False)
