import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset/house_data.csv")

# Features and target
X = data[['Area', 'Bedrooms', 'Bathrooms']]
y = data['Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Error
error = mean_absolute_error(y_test, predictions)

print("Model Trained Successfully!")
print("Mean Absolute Error:", error)

# Predict new house price
new_house = pd.DataFrame({
    'Area': [2400],
    'Bedrooms': [4],
    'Bathrooms': [3]
})

predicted_price = model.predict(new_house)
print("Predicted Price:", predicted_price[0])

# Visualization
plt.scatter(y_test, predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
