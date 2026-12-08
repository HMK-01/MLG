import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("MLGUARD_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="MLGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ MLGuard — ML Reliability & Monitoring")
st.caption("Monitor → Detect → Explain → Assess → Recommend")

# 1. Live Backend Health Check
st.subheader("1. Platform Health")
try:
    health_resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
    if health_resp.status_code == 200:
        st.success(f"Backend Connected: {health_resp.json()}")
    else:
        st.error(f"Backend returned HTTP {health_resp.status_code}")
except requests.RequestException as exc:
    st.error(f"Cannot reach backend at {API_BASE_URL}. Is uvicorn running? ({exc})")

st.divider()

# 2. Authentication Check
st.subheader("2. Sign In")
if "token" not in st.session_state:
    st.session_state["token"] = None
    st.session_state["user_info"] = None

if st.session_state["token"] is None:
    with st.form("login_form"):
        email = st.text_input("Email", value="admin@example.com")
        password = st.text_input("Password", type="password", value="AdminPass123!")
        submitted = st.form_submit_button("Sign In")

    if submitted:
        try:
            resp = requests.post(
                f"{API_BASE_URL}/api/v1/auth/login",
                json={"email": email, "password": password},
                timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.session_state["token"] = data["access_token"]
                st.session_state["user_info"] = data
                st.rerun()
            else:
                st.error(f"Login failed ({resp.status_code}): {resp.json().get('detail')}")
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
else:
    info = st.session_state["user_info"]
    st.success(f"Signed in as **{info['email']}** (Role: `{info['role']}`)")
    headers = {"Authorization": f"Bearer {st.session_state['token']}"}

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Test Admin-Only Endpoint"):
            res = requests.get(
                f"{API_BASE_URL}/api/v1/auth/admin-check",
                headers=headers,
                timeout=5,
            )
            if res.status_code == 200:
                st.success(f"Admin check passed: {res.json()}")
            else:
                st.warning(f"Access denied ({res.status_code}): {res.json().get('detail')}")

    with col2:
        if st.button("Sign Out"):
            st.session_state["token"] = None
            st.session_state["user_info"] = None
            st.rerun()
