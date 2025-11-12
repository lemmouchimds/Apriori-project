import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time
import warnings
warnings.filterwarnings('ignore')

# Start timing
start_time = time.time()

# Load the data
df = pd.read_csv('StudentPerformanceFactors.csv')

# Data preprocessing
print("Data preprocessing...")

# Handle missing values
df = df.fillna(method='ffill')

# Encode categorical variables
categorical_columns = ['Parental_Involvement', 'Access_to_Resources', 'Extracurricular_Activities', 
                      'Motivation_Level', 'Internet_Access', 'Family_Income', 'Teacher_Quality', 
                      'School_Type', 'Peer_Influence', 'Learning_Disabilities', 
                      'Parental_Education_Level', 'Distance_from_Home', 'Gender']

label_encoders = {}
for col in categorical_columns:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# Prepare features and target
X = df.drop('Exam_Score', axis=1)
y = df['Exam_Score']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numerical features (optional but can help some algorithms)
numerical_cols = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores', 
                 'Tutoring_Sessions', 'Physical_Activity']
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# Initialize and train the model
print("Training model...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Make predictions
print("Making predictions...")
y_pred = model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

# End timing
end_time = time.time()
execution_time = end_time - start_time

# Display results
print("\n" + "="*50)
print("MODEL PERFORMANCE RESULTS")
print("="*50)
print(f"Execution Time: {execution_time:.4f} seconds")
print(f"Mean Absolute Error: {mae:.4f}")
print(f"Mean Squared Error: {mse:.4f}")
print(f"Root Mean Squared Error: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

print("\nTOP 10 MOST IMPORTANT FEATURES:")
print("="*30)
for i, row in feature_importance.head(10).iterrows():
    print(f"{row['feature']}: {row['importance']:.4f}")

# Sample predictions vs actual
print(f"\nSAMPLE PREDICTIONS (First 10 test samples):")
print("Actual vs Predicted:")
for i in range(min(10, len(y_test))):
    print(f"  Actual: {y_test.iloc[i]:.1f}, Predicted: {y_pred[i]:.1f}, Difference: {abs(y_test.iloc[i] - y_pred[i]):.1f}")