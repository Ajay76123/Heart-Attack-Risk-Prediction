import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv(r"C:\Users\Ajay S\Desktop\Heart_app\heart (1).csv")

# Numeric columns that were scaled during training
columns = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']

# Create and fit scaler
scaler = StandardScaler()
scaler.fit(df[columns])

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ New scaler.pkl created successfully!")