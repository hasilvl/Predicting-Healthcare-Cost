import joblib
import pandas as pd

# Load trained model
model = joblib.load("model.pkl")

# Sample data
sample_data = pd.DataFrame([{
    "age": 35,
    "sex": "male",
    "bmi": 27.5,
    "children": 2,
    "smoker": "no",
    "region": "southeast"
}])

# Predict
prediction = model.predict(sample_data)

print(f"Predicted Medical Cost: ${prediction[0]:.2f}")