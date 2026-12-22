
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Input data
X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)

# Output data
y = np.array([20, 30, 40, 50, 60, 70, 80, 90])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Get user input
hours = float(input("Enter study hours: "))

# Predict marks
prediction = model.predict([[hours]])

# Display output
print("Study Hours:", hours)
print("Predicted Marks:", prediction[0])

# Visualisation
plt.scatter(X, y, color='red', label='Actual Marks')
plt.scatter(hours, prediction[0], color='blue', label='Predicted Marks')

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.legend()
plt.grid()
plt.show()
