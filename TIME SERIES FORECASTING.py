import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

# Sample dataset
data = {
    'Engine_Size': [1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0],
    'Horsepower': [70, 85, 100, 120, 135, 150, 180, 220],
    'Age': [10, 8, 7, 6, 5, 4, 3, 2],
    'Mileage': [150000, 120000, 100000, 90000, 80000, 60000, 40000, 30000],
    'Price': [3000, 4500, 6000, 7500, 9000, 11000, 15000, 20000]
}

df = pd.DataFrame(data)

# Features & target
X = df[['Engine_Size', 'Horsepower', 'Age', 'Mileage']]
y = df['Price']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=10)

# Decision Tree Model
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# RMSE
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("Predicted Prices:", pred)
print("RMSE:", rmse)
