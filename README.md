# 🏦 Customer Churn Prediction using ANN

A Deep Learning based Customer Churn Prediction Web Application built using **TensorFlow**, **Streamlit**, and **Scikit-learn**.

This project predicts whether a bank customer is likely to churn based on customer information such as credit score, balance, geography, age, and account activity.

---

# 🚀 Live Demo

## 🌐 Deployment Link

https://customerchurnpredictionann-4ptqrqcgm9wu5nrf7pf5gc.streamlit.app/

---

# 📌 What is Customer Churn?

Customer churn means a customer stops using the company’s services.

In banking systems, churn can happen when a customer:

- Closes their bank account
- Stops using banking services
- Switches to another bank
- Becomes permanently inactive

The ANN model predicts whether a customer is likely to:

- Stay with the bank
- Leave the bank (churn)

---

# 📊 About the Dataset

The project uses a Bank Customer Churn dataset containing customer information and banking activity records.

### Dataset includes features like:

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer location |
| Gender | Male / Female |
| Age | Customer age |
| Tenure | Years with bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products |
| HasCrCard | Whether customer has credit card |
| IsActiveMember | Whether customer is active |
| EstimatedSalary | Estimated salary |

### Target Column

| Exited | Meaning |
|---|---|
| 0 | Customer stays |
| 1 | Customer churns |

This is a **Binary Classification Problem**.

---

# 🧠 Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Pickle

---

# ✨ Features

- Deep Learning based churn prediction
- Interactive Streamlit dashboard
- Real-time prediction probability
- Customer risk analysis
- Responsive modern UI
- Feature preprocessing pipeline
- ANN model integration

---

# 📂 Project Structure

```bash
├── ann_model.h5
├── Input_Scaler.pkl
├── Label_Gender.pkl
├── OHE_Geography.pkl
├── app.py
├── ann1.ipynb
├── ann1_pred.ipynb
├── requirements.txt
└── README.md
```

---

# ⚙️ Data Preprocessing

The project performs several preprocessing steps before prediction.

## 1️⃣ Label Encoding

Used for Gender column:

```txt
Male → 1
Female → 0
```

---

## 2️⃣ One Hot Encoding

Used for Geography column:

```txt
France → [1,0,0]
Germany → [0,1,0]
Spain → [0,0,1]
```

---

## 3️⃣ Feature Scaling

The project uses:

```python
StandardScaler()
```

to normalize numerical values before model prediction.

---

# 🧠 ANN Model Architecture

The model is based on an Artificial Neural Network (ANN).

```txt
Input Layer
    ↓
Hidden Layer(s)
    ↓
Output Layer
```

### Activation Functions

- ReLU → Hidden Layers
- Sigmoid → Output Layer

The output layer predicts churn probability between:

```txt
0 → Customer stays
1 → Customer churns
```

---

# 📈 Model Workflow

1. Data Collection
2. Data Cleaning
3. Label Encoding
4. One Hot Encoding
5. Feature Scaling
6. ANN Training
7. Model Saving
8. Streamlit Deployment

---

# 🖥️ Application Features

The deployed Streamlit app includes:

- Sidebar based customer input
- Churn probability meter
- Risk status indicator
- Prediction dashboard
- Interactive UI components
- Responsive layout

---

# ▶️ Run Locally

## Clone Repository

```bash
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Streamlit App

```bash
streamlit run app.py
```

---

# 📦 Requirements

```txt
streamlit
tensorflow
pandas
numpy
scikit-learn
```

---

# 🔮 Future Improvements

- Cloud database integration
- User authentication
- Prediction analytics dashboard
- Better visualization
- Model explainability
- Improved model accuracy

---

# 👨‍💻 Author

Built using TensorFlow + Streamlit 🚀

“From raw CSV to real-time prediction —
turning data into decisions.” 💀
