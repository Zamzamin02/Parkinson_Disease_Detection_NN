# 1. Import necessary libraries for data processing and machine learning
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 2. Load the Parkinson's dataset directly from UCI Repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
df = pd.read_csv(url)

# 3. Data Preprocessing: Remove 'name' column and separate the 'status' target
X = df.drop(['name', 'status'], axis=1) 
y = df['status'] # 0 for Healthy, 1 for Parkinson's

# 4. Split data into 80% Training & 20% Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Feature Scaling: Standardize data range for better Neural Network performance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Construct the Neural Network (NN) Model Architecture
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)), # First Hidden Layer
    Dense(32, activation='relu'),                                 # Second Hidden Layer
    Dense(1, activation='sigmoid')                                # Output Layer for Binary Classification
])

# 7. Configure the model training process (Optimizer & Loss function)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 8. Train the model using the training dataset
model.fit(X_train, y_train, epochs=50, batch_size=10, verbose=0)

# 9. Model Evaluation: Generate mandatory performance metrics 
predictions = (model.predict(X_test) > 0.5).astype("int32")

# Display Confusion Matrix and Classification Report (Precision, Recall, F1-Score)
print("--- MODEL ANALYSIS RESULTS ---")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nPerformance Metrics (F1-Score, Precision, Recall):")
print(classification_report(y_test, predictions))
