# student_performance_predictor.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Create the dataset
data = {
    'Hours': [1, 2, 3, 4.5, 5, 6.1, 7, 8, 9.25, 10],
    'Scores': [17, 25, 34, 45, 49, 60, 63, 70, 88, 85]
}
df = pd.DataFrame(data)

# Step 2: Visualize the data
plt.scatter(df['Hours'], df['Scores'], color='blue')
plt.title('Hours Studied vs Exam Score')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.grid(True)
plt.show()

# Step 3: Split the data
X = df[['Hours']]   # Feature (2D array)
y = df['Scores']    # Target (1D array)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict test results
y_pred = model.predict(X_test)
print("\n📌 Predicted Scores on Test Data:", y_pred)
print("🎯 Actual Scores:", list(y_test))

# Step 6: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\n📊 Mean Squared Error: {mse:.2f}")
print(f"✅ R-squared Score: {r2:.2f}")

# Step 7: Plot the regression line
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')  # Regression line
plt.title('Regression Line: Hours vs Scores')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.show()

# Step 8: Make a custom prediction
hours = np.array([[9.25]])
predicted_score = model.predict(hours)
print(f"\n🧠 Predicted Score for studying 9.25 hours: {predicted_score[0]:.2f}")
