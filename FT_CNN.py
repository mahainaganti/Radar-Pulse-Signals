import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Dropout, MaxPooling1D

from scipy.fft import fft
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error

# Step 1: Load and Prepare Dataset
dataset_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\mfc_eoc\ionosphere.csv"
dataset = pd.read_csv(dataset_path)

# Extract features (X) and labels (y)
X = dataset.iloc[:, :-1].values  # Radar signal data
y = dataset.iloc[:, -1].map({'g': 1, 'b': 0}).values  # Convert labels to binary

# Step 2: Apply Fourier Transform (FFT)
X_ft = np.abs(fft(X, axis=1))  # Convert to frequency domain

# Step 3: Normalize Data (to bring values to a common scale)
scaler = StandardScaler()
X_ft = scaler.fit_transform(X_ft)

# Step 4: Train a CNN Model
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_ft, y, test_size=0.2, random_state=42)

# Reshape data for CNN input (Adding channel dimension)
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

# Build CNN Model
model = Sequential([
    Conv1D(32, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),  # 1D convolution
    MaxPooling1D(2),
    Conv1D(64, kernel_size=3, activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),  # Prevent overfitting
    Dense(1, activation='sigmoid')  # Binary classification output
])

# Compile Model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train Model
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")

# Step 5: Visualize Results
plt.figure(figsize=(10, 4))
plt.imshow(X_ft, aspect='auto', cmap='hot')
plt.colorbar()
plt.title("Fourier Transformed Radar Signal Data")
plt.xlabel("Features (Frequency Components)")
plt.ylabel("Samples")
plt.show()

# Predictions
y_pred_prob = model.predict(X_test)  # Get probability predictions
y_pred = (y_pred_prob > 0.5).astype(int)

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Mean Squared Error (MSE)
mse = mean_squared_error(y_test, y_pred_prob)
print(f"\nMean Squared Error (MSE): {mse:.6f}")

plt.figure(figsize=(10, 4))
plt.plot(X_test[0], label="Radar Signal Sample")
plt.title(f"Predicted: {y_pred[0][0]}, Actual: {y_test[0]}")
plt.legend()
plt.show()