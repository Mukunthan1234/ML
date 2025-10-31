import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
#from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load data
df = pd.read_csv(r"C:\Users\Mukundhan\OneDrive\Desktop\datasets\Synthetic_Financial_datasets_log.csv")

# Drop unwanted columns
X = df.drop(columns=["isFraud","isFlaggedFraud","nameOrig","nameDest"])
y = df["isFraud"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Identify column types
cat_features = X.select_dtypes(include="object").columns
num_features = X.select_dtypes(exclude="object").columns

# Preprocessing
numeric_transformer = StandardScaler()
oh_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')

preprocessor = ColumnTransformer([
    ("OneHotEncoder", oh_transformer, cat_features),
    ("StandardScaler", numeric_transformer, num_features)
])

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# Models
models = {
    "KNN": KNeighborsClassifier(),
    
}

# Evaluation
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
"""DecisionTree": DecisionTreeClassifier(),
"RandomForest": RandomForestClassifier(),
"NaiveBayes": GaussianNB(),
"SVC": SVC(),
"LogisticRegression": LogisticRegression(max_iter=500),
"AdaBoost": AdaBoostClassifier()"""