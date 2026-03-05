import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cvxpy as cp
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Dropout, MaxPooling1D
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Load and Prepare Dataset
# ---------------------------------
dataset_path = "C:\\Users\\parka\\Downloads\\ionosphere.csv"
dataset = pd.read_csv(dataset_path)

# Extract features (X) and labels (y)
X = dataset.iloc[:, :-1].values  # Radar signal data (all but last column)
y = dataset.iloc[:, -1].map({'g': 1, 'b': 0}).values  # Convert labels to binary (1 for 'g', 0 for 'b')

# Step 2: Normalize Data
# -----------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Step 3: Apply Compressive Sensing (L1 Minimization)
# ----------------------------------------------------
m, n = X.shape
m_compressed = int(0.5 * n)  # Reduce measurements (50% of original)
A = np.random.randn(m_compressed, n)  # Measurement matrix
y_cs = A @ X.T  # Compressed measurements

# Define L1 minimization problem
x = cp.Variable((n, m))  # Correct variable dimensions
objective = cp.Minimize(cp.norm(x, 1))
constraints = [cp.norm(A @ x - y_cs, 'fro') <= 1e-6]
prob = cp.Problem(objective, constraints)
prob.solve(solver=cp.ECOS)

# Recovered radar signal
X_recovered = x.value.T

# Step 4: Train a CNN Model
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(X_recovered, y, test_size=0.2, random_state=42)
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

model = Sequential([
    Conv1D(32, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(2),
    Conv1D(64, kernel_size=3, activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))

loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")

# Step 5: Visualize Results
plt.figure(figsize=(10, 4))
plt.imshow(X, aspect='auto', cmap='hot')
plt.colorbar()
plt.title("Compressed Sensing Recovered Radar Signal Data")
plt.xlabel("Features")
plt.ylabel("Samples")
plt.show()

from sklearn.metrics import classification_report, confusion_matrix
y_pred = (model.predict(X_test) > 0.5).astype(int)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

plt.figure(figsize=(10, 4))
plt.plot(X_test[0], label="Radar Signal Sample")
plt.title(f"Predicted: {y_pred[0][0]}, Actual: {y_test[0]}")
plt.legend()
plt.show()
