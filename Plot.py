import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = pd.read_csv("Hot Coffee Sale Data.csv");
features = data[["temp"]]
target = data["hot-chocolates-sold"]
model = LinearRegression()
model.fit(features, target);

temp = data["temp"];
sales = data["hot-chocolates-sold"]

plt.figure(figsize = (10,5))
plt.scatter(temp, sales);
plt.plot(temp, model.predict(features));

plt.xlabel('Temperature');
plt.ylabel('Sales');

plt.show()