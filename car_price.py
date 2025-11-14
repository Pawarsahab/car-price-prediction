import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Car Purchase Predictor", page_icon="🚗", layout="wide")

# -------------------------------------------------
# Load Model
# -------------------------------------------------
@st.cache_resource
def load_model():
    with open("car_price_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.title("⚙️ App Controls")
st.sidebar.info("""
### 📝 Instructions  
1. Enter customer details  
2. Click **Predict**  
3. Get estimated purchase amount 💵  
""")

st.sidebar.write("Created with ❤️ for Data Science")

# -------------------------------------------------
# Main Title
# -------------------------------------------------
st.markdown("""
<h1 style='text-align:center; color:#2E86C1;'>🚗 Car Purchase Amount Predictor 💰</h1>
<h4 style='text-align:center; color:gray;'>Predict how much a customer may spend on buying a car</h4>
""", unsafe_allow_html=True)

st.write("---")

# -------------------------------------------------
# Two Column Layout
# -------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    country = st.selectbox("🌍 Country", 
        ["Australia", "Canada", "China", "France", "Germany", "India", "UK", "USA"])

    gender = st.selectbox("🧑 Gender", ["Male", "Female"])

    age = st.number_input("🎂 Age", min_value=18, max_value=100, value=30)

with col2:
    annual_salary = st.number_input("💼 Annual Salary ($)", 
                                    min_value=10000, max_value=20000000, value=50000)

    credit_card_debt = st.number_input("💳 Credit Card Debt ($)", 
                                       min_value=0, max_value=2000000, value=2000)

    net_worth = st.number_input("💰 Net Worth ($)", 
                                min_value=0, max_value=100000000, value=100000)

# -------------------------------------------------
# Prepare Input
# -------------------------------------------------
input_data = pd.DataFrame([{
    "country": country,
    "gender": gender,
    "age": age,
    "annual Salary": annual_salary,
    "credit card debt": credit_card_debt,
    "net worth": net_worth
}])

# -------------------------------------------------
# Predict Button
# -------------------------------------------------
st.write("")
center_col = st.columns(3)[1]

with center_col:
    predict_btn = st.button("🔮 Predict Purchase Amount")


# -------------------------------------------------
# Prediction Output
# -------------------------------------------------
if predict_btn:
    try:
        prediction = model.predict(input_data)[0]

        st.markdown("""
        <div style="
            background-color:#D4EFDF; 
            padding:20px; 
            border-radius:10px; 
            text-align:center; 
            border:2px solid #27AE60;">
            <h2 style="color:#196F3D;">💵 Estimated Car Purchase Amount 💵</h2>
            <h1 style="color:#145A32;">${:,.2f}</h1>
            <h3>🚗💨 Based on your financial profile</h3>
        </div>
        """.format(prediction), unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

st.write("---")

st.markdown("""
### 🔍 Additional Notes  
- Your data is processed using **OneHotEncoding** + **Scaling**  
- The prediction is made using a **Random Forest Regressor**  
""")
