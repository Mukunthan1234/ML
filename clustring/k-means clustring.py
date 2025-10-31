import pandas as pd 
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

df=pd.read_csv(r"C:\Users\Mukundhan\OneDrive\Desktop\datasets\CC GENERAL.csv")

df.info()
df.describe()
df.isnull().sum()

df.MINIMUM_PAYMENTS.fillna(df.MINIMUM_PAYMENTS.mean(), inplace=True)
df.CREDIT_LIMIT.fillna(df.CREDIT_LIMIT.mean(), inplace=True)

X=df.drop("CUST_ID",axis=1)

scaler=StandardScaler()
X=scaler.fit_transform(X)

pca = PCA(n_components=7)
X = pca.fit_transform(X)
print(X)

X_train,X_test=train_test_split(X,test_size=0.2,random_state=42)

wcss=[]
for k in range(1,11):
    kmeans=KMeans(n_clusters=k,init="k-means++")
    kmeans.fit(X_train)
    wcss.append(kmeans.inertia_)
print(wcss)

plt.plot(range(1,11),wcss)
plt.title("wcss graph")
plt.Xlable("k-value")
plt.ylabel("wcss")
plt.show()



models={
        "k_means":KMeans(n_clusters=4,init="k-means++"),
        
        }
for name,model in models.items():
    model.fit(X_train)
    y_pred=model.predict(X_test)

plt.figure(figsize=(8,6))
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='rainbow')
plt.title("Customer Segmentation using K-Means")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

