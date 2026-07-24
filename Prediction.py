import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv('Hot Coffee Sale Data.csv');
features = data[["temp"]]
target = data["hot-chocolates-sold"]
model = LinearRegression();
model.fit(features, target);
temp = float(input("Enter the temperature:"))
sales = model.predict([[temp]])
print("The total sales of hot coffee on temperature", temp ,"°C is", sales)
