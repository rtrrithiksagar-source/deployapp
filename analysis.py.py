import streamlit as st
import pandas as pd
import joblib
import kagglehub
import os
import sqlite3
import hashlib
import plotly.express as px

# --- 1. DATABASE LOGIC (Local Storage in VS Code) ---
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (username TEXT PRIMARY KEY, password TEXT)''')
    conn.commit()
    conn.close()

def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def add_userdata(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    try:
        c.execute('INSERT INTO users(username,password) VALUES (?,?)', (username, password))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def login_user(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE username =? AND password =?', (username, password))
    data = c.fetchall()
    conn.close()
    return data

# --- 2. ASSET LOADING ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('attrition_model.pkl')
        encoders = joblib.load('encoders.pkl')
        return model, encoders
    except Exception as e:
        st.warning("Model or Encoders not found. Running in UI-only mode.")
        return None, None

# --- 3. PAGE CONFIG & STATE ---
st.set_page_config(page_title="Universal HR Predictor", layout="wide")
init_db()

if 'auth_status' not in st.session_state:
    st.session_state.auth_status = False

# --- 4. LOGIN & SIGNUP UI ---
if not st.session_state.auth_status:
    cols = st.columns([1, 2, 1])
    with cols[1]:
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Sign Up"])
        
        with tab1:
            st.subheader("Login to Dashboard")
            user = st.text_input("Username", key="l_user")
            pwd = st.text_input("Password", type="password", key="l_pwd")
            if st.button("Login"):
                hashed_pswd = make_hashes(pwd)
                if login_user(user, hashed_pswd):
                    st.session_state.auth_status = True
                    st.session_state.username = user
                    st.rerun()
                else:
                    st.error("Invalid credentials. Please try again.")

        with tab2:
            st.subheader("Create New Account")
            new_user = st.text_input("Username", key="s_user")
            new_pwd = st.text_input("Password", type="password", key="s_pwd")
            if st.button("Register"):
                if new_user and new_pwd:
                    if add_userdata(new_user, make_hashes(new_pwd)):
                        st.success("Account created! Please switch to Login tab.")
                    else:
                        st.error("Username already exists.")
                else:
                    st.warning("Please fill in all fields.")
    st.stop()

# --- 5. MAIN APP DASHBOARD ---
model, encoders = load_assets()

# Sidebar
st.sidebar.title(f"Welcome, {st.session_state.username}")
if st.sidebar.button("Logout"):
    st.session_state.auth_status = False
    st.rerun()

st.title("🛡️ Universal Employee Risk Scanner")

# Data Source Input
user_input = st.text_input(
    "Enter Kaggle Slug or CSV URL:", 
    placeholder="e.g., username/dataset-name OR https://raw.github...data.csv"
)

if st.button("Analyze Data"):
    try:
        with st.spinner("Fetching and processing data..."):
            if user_input.startswith(("http://", "https://")):
                df = pd.read_csv(user_input)
                source = "Direct URL"
            else:
                path = kagglehub.dataset_download(user_input)
                files = [f for f in os.listdir(path) if f.endswith('.csv')]
                df = pd.read_csv(os.path.join(path, files[0]))
                source = f"Kaggle ({files[0]})"

            # Pre-processing
            X = df.copy()
            cols_to_drop = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber', 'Attrition']
            X = X.drop(columns=[c for c in cols_to_drop if c in X.columns], errors='ignore')

            # Prediction Logic
            if model and encoders:
                for col, le in encoders.items():
                    if col in X.columns:
                        X[col] = X[col].apply(lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else 0)
                
                risk_probs = model.predict_proba(X)[:, 1]
                df['Risk_Score'] = risk_probs
            else:
                # Placeholder if model is missing
                df['Risk_Score'] = 0.35 

            df['Status'] = df['Risk_Score'].apply(
                lambda x: "🚨 High Risk" if x > 0.7 else ("⚠️ Warning" if x > 0.4 else "✅ Stable")
            )
            
            st.session_state.df = df
            st.session_state.source = source
            st.success("Data loaded successfully!")

    except Exception as e:
        st.error(f"Error: {e}")

# --- 6. VISUALIZATION & FILTERS ---
if 'df' in st.session_state:
    df = st.session_state.df
    
    # Department Filter
    if 'Department' in df.columns:
        all_depts = df['Department'].unique().tolist()
        selected_depts = st.sidebar.multiselect("Filter Departments", all_depts, default=all_depts)
        df_display = df[df['Department'].isin(selected_depts)]
    else:
        df_display = df

    # Summary Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Employees", len(df_display))
    m2.metric("Avg Risk Score", f"{df_display['Risk_Score'].mean():.1%}")
    m3.info(f"Source: {st.session_state.source}")

    # Visual Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk Distribution")
        fig_pie = px.pie(df_display, names='Status', hole=0.4, 
                         color='Status',
                         color_discrete_map={"🚨 High Risk": "#FF4B4B", "⚠️ Warning": "#FFAA00", "✅ Stable": "#00CC96"})
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.subheader("Departmental Risk Levels")
        if 'Department' in df_display.columns:
            avg_risk = df_display.groupby('Department')['Risk_Score'].mean().reset_index()
            fig_bar = px.bar(avg_risk, x='Department', y='Risk_Score', color='Risk_Score', color_continuous_scale='Reds')
            st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Detailed Employee Report")
    st.dataframe(df_display.sort_values(by='Risk_Score', ascending=False), use_container_width=True)