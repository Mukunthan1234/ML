import pandas as pd 
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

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

X_sample = X[:500] 
import scipy.cluster.hierarchy as sc
plt.figure(figsize=(20,7))
plt.title("dendrogram")
#create dend
sc.dendrogram(sc.linkage(X_sample))
plt.title("dendrogram")
plt.xlable("sample Index")
plt.ylable("ecl dist")

cluster=AgglomerativeClustering(n_clusters=2)
cluster.fit(X_sample)

cluster.labels_
plt.scatter(X_sample[:,0],X_sample[:,1],c=cluster.labels_)

