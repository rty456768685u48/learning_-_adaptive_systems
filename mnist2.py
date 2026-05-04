# Import required libraries
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load MNIST dataset (70000 images of digits 0–9)
mnist = fetch_openml('mnist_784', version=1)

# Features (pixel values) and labels
X = mnist.data
y = mnist.target.astype(int)

# Normalize pixel values (0–255 → 0–1)
X = X / 255.0

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000, random_state=42
)

# Create model (Logistic Regression)
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

# Display a sample prediction
plt.imshow(X_test.iloc[0].values.reshape(28, 28), cmap='gray')
plt.title(f"Predicted: {y_pred[0]}")
plt.axis('off')
plt.show()