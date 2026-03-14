# Healthcare Cost Prediction

## Project Overview
This project is a Machine Learning model that predicts medical insurance costs based on personal and lifestyle factors. The model is built using **Linear Regression** in Python and trained on the **Medical Cost Personal Dataset**.

The goal of this project is to analyze healthcare cost patterns and predict insurance charges using features such as age, BMI, smoking status, region, and number of children.

---

## Dataset
The dataset used in this project contains the following features:

- **age** – Age of the person
- **sex** – Gender of the person
- **bmi** – Body Mass Index
- **children** – Number of children covered by insurance
- **smoker** – Whether the person is a smoker or not
- **region** – Residential area
- **charges** – Medical insurance cost (target variable)

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Joblib

---

## Project Structure


Predicting-Healthcare-Cost
│
├── data
│ └── insurance.csv
│
├── outputs
│ ├── age_vs_charges.png
│ ├── bmi_vs_charges.png
│ └── actual_vs_predicted.png
│
├── train.py
├── predict.py
├── model.pkl
├── requirements.txt
├── README.md
└── .gitignore


---

## Model Training

The model is trained using **Linear Regression**.

Evaluation metrics:

- **MAE (Mean Absolute Error):** ~4181
- **MSE (Mean Squared Error):** ~33596915
- **R² Score:** ~0.78

The trained model is saved as:


model.pkl


---

## Data Visualization

The project generates the following graphs:

- Age vs Medical Charges
- BMI vs Medical Charges
- Actual vs Predicted Charges

These graphs help visualize the relationship between features and healthcare costs.

---

## Prediction Example

Example input:


Age: 35
Sex: Male
BMI: 27.5
Children: 2
Smoker: No
Region: Southeast


Output:


Predicted Medical Cost: $6507.08


---

## How to Run the Project

### 1. Clone the repository


git clone https://github.com/hasilvl/Predicting-Healthcare-Cost.git


### 2. Install dependencies


pip install -r requirements.txt


### 3. Train the model


python train.py


### 4. Run prediction


python predict.py


---

## Author

Hasilvl
