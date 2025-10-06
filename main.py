import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from IPython.display import clear_output   
from sklearn.cluster import KMeans



# Load Dataset
players = pd.read_csv("players_22.csv")
#print(players.head())
#print(players.loc[:, ["short_name", "value_eur"]])
#print(players.shape)

features = ["overall", "potential", "wage_eur", "value_eur", "age"]
#print(players[features].isnull().sum())
#print(players.isnull().sum())
players = players.dropna(subset=features)
#print(players[features].isnull().sum())

data = players[features].copy()
#print(data.head())

# scale our data. Min/Max scaling
data = ((data - data.min())/ (data.max() - data.min())) * 9 + 1

#print(data.describe())
#print(data.head())

# initialize random centroids
def random_centroids(data, k):
    centroids = []
    for i in range(k):
        centroid = data.apply(lambda x: float(x.sample()))
        centroids.append(centroid)
    return pd.concat(centroids, axis=1)

centroids = random_centroids(data, 5)
#print(centroids)
#print(centroid)

# label each data point according to the cluster centers
def get_labels(data, centroids):
    # euclidean distance formula
    distances = centroids.apply(lambda x : np.sqrt(((data - x) ** 2).sum(axis=1)))
    # Find which cluster each player should be in
    return distances.idxmin(axis=1)

labels = get_labels(data, centroids)
#print(labels.value_counts())

#determine the centroids in each column
def new_centroids(data, labels, k):
    return data.groupby(labels).apply(lambda x : np.exp(np.log(x).mean())).T

def plot_clusters(data, labels, centroids, iteration) :
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    centroids_2d = pca.transform(centroids.T)
    clear_output(wait=True)
    plt.title(f"Iteration {iteration}")
    plt.scatter(x=data_2d[:,0], y=data_2d[:,1], c=labels)
    plt.scatter(x=centroids_2d[:,0], y=centroids_2d[:,1])
    plt.show()

max_iterations = 100
k = 3

centroids = random_centroids(data, k)
old_centroids = pd.DataFrame()
iteration = 1

while iteration < max_iterations and not centroids.equals(old_centroids) :
    old_centroids = centroids

    labels = get_labels(data, centroids)
    centroids = new_centroids(data, labels, k)
 #   plot_clusters(data, labels, centroids, iteration)
    iteration += 1

print(centroids)
#print(players[labels ==0][["short_name"] + features])

#Using scikit learn kmeans implementation

kmeans = KMeans(3)
kmeans.fit(data)
KMeans(n_clusters=3)

centers = kmeans.cluster_centers_
print(pd.DataFrame(centers, columns=features).T)
