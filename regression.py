import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


#import the dataset and convert the csv in to dataframes 
df=pd.read_csv(r"C:\Users\Mukundhan\OneDrive\Desktop\datasets\myusabank.csv")

df.info()
df.describe()
df.isnull().sum()
df.columns


df.Interest_Income.fillna(df.Interest_Income.mean(), inplace=True)
df.Net_Income.fillna(df.Net_Income.mean(), inplace=True)

#creating a variable for numerical features  
num_features = [feature for feature in df.columns if df[feature].dtype != 'O']
print('Num of Numerical Features :', len(num_features))

#creating independent variable and dependent variable X and y
X=df.drop(columns=["Date","Net_Income"],axis=1)
y=df["Net_Income"]

#scaling the x
scalar=StandardScaler()
X=scalar.fit_transform(X)     

#split the  X and y for train and test
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#creating function for evaluate metrices 
def evalute_model(true,predicted):
    mae=mean_absolute_error(true,predicted)
    mse=mean_squared_error(true, predicted)
    rmse=np.sqrt(mean_squared_error(true,predicted))
    r2_square=r2_score(true,predicted)
    return mae,mse,rmse,r2_square

#this will train all the model with x_train and y_train with in a loop and print the all the valuate metrices for all the model and also testing the model
models={
"LinearRegression":LinearRegression(),
"RandomForestRegressor":RandomForestRegressor(),
"DecisionTreeRegressor":DecisionTreeRegressor(),
"SVR":SVR(),
"HistGradientBoostingRegressor":HistGradientBoostingRegressor(),
"KNeighborsRegressor":KNeighborsRegressor()}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    model_test_mae, model_test_mse, model_test_rmse, model_test_r2 = evalute_model(y_test, y_pred)

    print(name)
    print('Model performance for Test set')
    print("- Root Mean Squared Error: {:.4f}".format(model_test_rmse))
    print("- Mean Absolute Error: {:.4f}".format(model_test_mae))
    print("- R2 Score: {:.4f}".format(model_test_r2))
    print('='*35)
    print('\n') 
    


