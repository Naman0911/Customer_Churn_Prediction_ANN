# import pandas as pd
# import pickle
# import numpy as np
# import streamlit as st
# import tensorflow as tf
# from sklearn.preprocessing import StandardScaler , LabelEncoder , OneHotEncoder


# # -------------------- Loading the trained model ------------------------ #

# # Deep learning model
# model = tf.keras.models.load_model("ann_model.h5")

# # StandardScaler
# with open("Input_Scaler.pkl",'rb') as file:
#     scaler = pickle.load(file)
    
# # Label Encoder
# with open("Label_Gender.pkl",'rb') as file:
#     label = pickle.load(file)
    
# # One hot Encoder
# with open("OHE_Geography.pkl",'rb') as file:
#     OHE = pickle.load(file)
    

# # ---------------------------------- Streamlit App ------------------------------------ # 
# st.title('Customer Churn Prediction')

# # User Input / Features input
# geogrpahy = st.selectbox("Geography",OHE.categories_[0])
# gender = st.selectbox("Gender",label.classes_)
# age = st.slider('Age',18,100)
# balance = st.number_input('Balance')
# credit_score = st.number_input("Credit Score")
# estimated_salary = st.number_input("Estimated Salary")
# tenure = st.slider("Tenure",0,12)
# num_of_products = st.slider("Number of Products",1,4)
# has_cr_card = st.selectbox("Has Credit Card", [0,1])
# is_active_member = st.selectbox("Is Active Member",[0,1])
    
    
# # -------------------------------------- Data Processing --------------------------------------------- #
# # Creating Dataframe for the recieved input
# input_data = pd.DataFrame({
#     'CreditScore' :[credit_score],
#     'Gender' : [label.transform([gender])[0]],
#     'Age' : [age],
#     'Tenure' : [tenure],
#     'Balance' : [balance],
#     'NumOfProducts' : [num_of_products],
#     'HasCrCard' :[has_cr_card],
#     'IsActiveMember' : [is_active_member],
#     'EstimatedSalary' : [estimated_salary]
# })

# # OHE for the Geography column
# geography_encoded = OHE.transform([[geogrpahy]]).toarray()
# geo_df = pd.DataFrame(geography_encoded , columns = OHE.get_feature_names_out(['Geography']))
# input_data = pd.concat([input_data,geo_df],axis = 1)

# # Scaling the Input Data
# input_data = scaler.transform(input_data)




# # ---------------------------------------- Prediction ------------------------------------------------#
# # Prediction
# pred = model.predict(input_data)
# pred_prob = pred[0][0]

# # Output

# st.write("The Churining Probability",pred_prob)
# if(pred_prob > 0.5):
#     st.markdown("The Customer Will Churn")
# else:
#     st.markdown("The customer will not Churn")




import pandas as pd
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf

# -------------------- Page Config -------------------- #
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -------------------- Custom CSS -------------------- #
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

.high-risk {
    background-color: rgba(255,0,0,0.15);
    color: #ff4b4b;
}

.low-risk {
    background-color: rgba(0,255,0,0.15);
    color: #00cc66;
}
</style>
""", unsafe_allow_html=True)

# -------------------- Loading Model -------------------- #

model = tf.keras.models.load_model("ann_model.h5")

with open("Input_Scaler.pkl", 'rb') as file:
    scaler = pickle.load(file)

with open("Label_Gender.pkl", 'rb') as file:
    label = pickle.load(file)

with open("OHE_Geography.pkl", 'rb') as file:
    OHE = pickle.load(file)

# -------------------- Title -------------------- #

st.title("🏦 Customer Churn Prediction Dashboard")
st.markdown("Predict whether a customer is likely to churn using Deep Learning.")

# -------------------- Sidebar -------------------- #

st.sidebar.header("📝 Customer Details")

geography = st.sidebar.selectbox(
    "🌍 Geography",
    OHE.categories_[0]
)

gender = st.sidebar.selectbox(
    "👤 Gender",
    label.classes_
)

age = st.sidebar.slider("🎂 Age", 18, 100)

balance = st.sidebar.number_input(
    "💰 Balance",
    min_value=0.0
)

credit_score = st.sidebar.number_input(
    "💳 Credit Score",
    min_value=300,
    max_value=900,
    value=300
)

estimated_salary = st.sidebar.number_input(
    "💵 Estimated Salary",
    min_value=0.0
)

tenure = st.sidebar.slider(
    "📆 Tenure",
    0, 12, 1
)

num_of_products = st.sidebar.slider(
    "📦 Number of Products",
    1, 4, 1
)

has_cr_card = st.sidebar.selectbox(
    "💳 Has Credit Card",
    [0, 1]
)

is_active_member = st.sidebar.selectbox(
    "⚡ Is Active Member",
    [0, 1]
)

# -------------------- Input Data -------------------- #

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# Geography Encoding
geography_encoded = OHE.transform([[geography]]).toarray()

geo_df = pd.DataFrame(
    geography_encoded,
    columns=OHE.get_feature_names_out(['Geography'])
)

input_data = pd.concat([input_data, geo_df], axis=1)

# Scaling
input_data = scaler.transform(input_data)

# -------------------- Prediction Button -------------------- #

if st.button("🔍 Predict Churn"):

    pred = model.predict(input_data)
    pred_prob = pred[0][0]

    st.subheader("📈 Prediction Result")

    # Probability Bar
    st.progress(float(pred_prob))

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Churn Probability",
            value=f"{pred_prob*100:.2f}%"
        )

    with col2:
        risk = "High Risk" if pred_prob > 0.5 else "Low Risk"
        st.metric(
            label="Risk Status",
            value=risk
        )

    # Result Box
    if pred_prob > 0.5:
        st.markdown(
            """
            <div class="result-box high-risk">
            ⚠️ Customer is likely to CHURN
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="result-box low-risk">
            ✅ Customer is likely to STAY
            </div>
            """,
            unsafe_allow_html=True
        )

# -------------------- Footer -------------------- #

st.markdown("---")
