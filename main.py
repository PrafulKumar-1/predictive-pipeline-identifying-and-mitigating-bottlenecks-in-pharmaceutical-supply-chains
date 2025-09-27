import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import LabelEncoder

# Generate synthetic data
np.random.seed(42)
n_samples = 200

data = {
    'ShipmentID': range(1, n_samples + 1),
    'Origin': np.random.choice(['Factory A', 'Factory B', 'Factory C'], n_samples),
    'Destination': np.random.choice(['Warehouse X', 'Warehouse Y', 'Warehouse Z'], n_samples),
    'Product': np.random.choice(['Drug A', 'Drug B', 'Drug C'], n_samples),
    'Quantity': np.random.randint(100, 1000, n_samples),
    'ShippingTime': np.random.randint(1, 15, n_samples),
    'Temperature': np.random.normal(25, 5, n_samples),
    'Humidity': np.random.normal(60, 10, n_samples),
    'TransportationMode': np.random.choice(['Air', 'Road', 'Sea'], n_samples),
    'Delay': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # 0: No Delay, 1: Delay
}

df = pd.DataFrame(data)

# Preprocessing
label_encoder = LabelEncoder()
df['Origin'] = label_encoder.fit_transform(df['Origin'])
df['Destination'] = label_encoder.fit_transform(df['Destination'])
df['Product'] = label_encoder.fit_transform(df['Product'])
df['TransportationMode'] = label_encoder.fit_transform(df['TransportationMode'])

# Feature Engineering (Example: Interaction term)
df['Quantity_ShippingTime'] = df['Quantity'] * df['ShippingTime']

# Split data
X = df.drop(['ShipmentID', 'Delay'], axis=1)
y = df['Delay']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model Training (Random Forest)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Feature Importance
feature_importances = model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values('Importance', ascending=False)
print("\nFeature Importance:\n", importance_df)

# Time Series Analysis (Example: Predicting future shipping times for a specific route)
# Aggregate shipping times by origin and destination
ts_data = df.groupby(['Origin', 'Destination'])['ShippingTime'].mean().reset_index()

# Select a specific route for time series analysis (e.g., Origin 0, Destination 0)
route_data = df[(df['Origin'] == 0) & (df['Destination'] == 0)]['ShippingTime']

# Fit ARIMA model (simplified - requires more data for robust results)
try:
    model_arima = ARIMA(route_data, order=(5,1,0)) # Example order
    model_fit = model_arima.fit()
    # Make a forecast (example: next 5 periods)
    forecast = model_fit.forecast(steps=5)
    print("\nARIMA Forecast for Shipping Time (Origin 0, Destination 0):\n", forecast)
except Exception as e:
    print("\nARIMA model failed. Likely insufficient data for specified route.")
    print(f"Error: {e}")

# Visualization (Example: Distribution of Shipping Times)
plt.figure(figsize=(8, 6))
sns.histplot(df['ShippingTime'], kde=True)
plt.title('Distribution of Shipping Times')
plt.xlabel('Shipping Time')
plt.ylabel('Frequency')
plt.show()

# Visualization (Example: Feature Importances)
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importances')
plt.show()