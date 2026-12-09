import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="MLGuard — Model Health & Accuracy Advisor", layout="wide")
st.title("MLGuard — Model Health & Accuracy Advisor")

with st.sidebar:
    st.subheader("System Status")
    try:
        health_resp = requests.get(f"{API_BASE}/health", timeout=3)
        if health_resp.status_code == 200:
            st.success("API Connected")
        else:
            st.error(f"API Error: {health_resp.status_code}")
    except requests.RequestException as exc:
        st.error(f"Backend unreachable: {exc}")

    st.divider()
    if "token" not in st.session_state:
        st.subheader("Sign In")
        email = st.text_input("Email", value="", placeholder="Enter your email")
        password = st.text_input(
            "Password", value="", type="password", placeholder="Enter your password"
        )

        if st.button("Sign In", use_container_width=True):
            try:
                resp = requests.post(
                    f"{API_BASE}/api/v1/auth/login",
                    json={"email": email, "password": password},
                    timeout=5,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state["token"] = data["access_token"]
                    st.session_state["role"] = data["role"]
                    st.session_state["email"] = email
                    st.rerun()
                else:
                    st.error("Invalid email or password.")
            except requests.RequestException as exc:
                st.error(f"Request error: {exc}")
    else:
        st.subheader("Account")
        st.write(f"**User:** {st.session_state.get('email')}")
        st.write(f"**Role:** `{st.session_state.get('role')}`")
        if st.button("Sign Out", use_container_width=True):
            for key in ["token", "role", "email", "latest_report"]:
                st.session_state.pop(key, None)
            st.rerun()

token = st.session_state.get("token")
if not token:
    st.info("Sign in from the left sidebar to upload your model and check your datasets.")
    st.stop()

headers = {"Authorization": f"Bearer {token}"}
role = st.session_state.get("role", "VIEWER")

st.markdown(
    "Upload your trained ML model and datasets to see whether predictions are dropping, "
    "explore **interactive charts** of what changed, and get **clear steps** to improve accuracy."
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Upload Model & Training Data")
    model_upload = st.file_uploader(
        "Trained ML Model (.pkl or .joblib) — optional",
        type=["pkl", "joblib"],
        disabled=(role == "VIEWER"),
        help="Skip this if your CSV files already include a prediction column.",
    )
    if role == "VIEWER":
        st.caption("Viewer accounts can compare CSV datasets; model upload is restricted.")

    baseline_upload = st.file_uploader(
        "Baseline / Training Dataset (.csv)",
        type=["csv"],
        key="simple_baseline_csv",
    )

with col2:
    st.subheader("2. Upload New Data & Target Column")
    new_upload = st.file_uploader(
        "New Production Dataset (.csv)",
        type=["csv"],
        key="simple_new_csv",
    )
    target_col_input = st.text_input(
        "Target / Answer Column (optional — auto-detected if blank)",
        value="",
        placeholder="e.g. churn, target, label, price",
    )

if st.button(
    "Check Model Health & Visualize Changes",
    type="primary",
    use_container_width=True,
    disabled=(baseline_upload is None or new_upload is None),
):
    if baseline_upload is not None and new_upload is not None:
        files: dict[str, tuple[str, bytes, str]] = {
            "baseline_file": (baseline_upload.name, baseline_upload.getvalue(), "text/csv"),
            "new_file": (new_upload.name, new_upload.getvalue(), "text/csv"),
        }
        if model_upload is not None:
            files["model_file"] = (
                model_upload.name,
                model_upload.getvalue(),
                "application/octet-stream",
            )

        with st.spinner("Analyzing model predictions and data distributions..."):
            resp = requests.post(
                f"{API_BASE}/api/v1/simple/analyze",
                files=files,
                data={"target_column": target_col_input.strip()},
                headers=headers,
                timeout=30,
            )

        if resp.status_code != 200:
            st.error(f"Could not analyze files ({resp.status_code}): {resp.text}")
        else:
            st.session_state["latest_report"] = resp.json()

report = st.session_state.get("latest_report")
if report:
    st.divider()
    if report["health_status"] == "HEALTHY":
        st.success(report["headline"])
    else:
        st.warning(report["headline"])

    tab_health, tab_factors, tab_actions = st.tabs(
        [
            "1. Prediction Health",
            "2. Interactive Factor Explorer",
            "3. How to Improve Accuracy",
        ]
    )

    with tab_health:
        perf = report.get("performance")
        if perf:
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Baseline {perf['metric_name']}", f"{perf['baseline_score_pct']}%")
            m2.metric(
                f"New {perf['metric_name']}",
                f"{perf['current_score_pct']}%",
                delta=f"{perf['delta_pct']:+.2f}%",
            )
            m3.metric("New Rows Checked", f"{report['current_rows']}")

            fig_perf = go.Figure(
                data=[
                    go.Bar(
                        x=["Baseline (Training)", "New Data (Production)"],
                        y=[perf["baseline_score_pct"], perf["current_score_pct"]],
                        text=[f"{perf['baseline_score_pct']}%", f"{perf['current_score_pct']}%"],
                        textposition="auto",
                        marker_color=["#2E86AB", "#E07A5F" if perf["dropped"] else "#3D9970"],
                    )
                ]
            )
            fig_perf.update_layout(
                title=f"{perf['metric_name']} Comparison (Before vs. Now)",
                yaxis_title=f"{perf['metric_name']} (%)",
                yaxis_range=[0, 105],
                height=360,
            )
            st.plotly_chart(fig_perf, use_container_width=True)
        else:
            st.info(
           "No target/prediction pair was found, so input data stability "
           "was analyzed directly."
        )
            c1, c2 = st.columns(2)
            c1.metric("Baseline Rows", report["baseline_rows"])
            c2.metric("New Dataset Rows", report["current_rows"])

    with tab_factors:
        factors = report.get("changing_factors", [])
        if factors:
            st.subheader("Which Factors Changed Most?")
            factor_names = [f["factor"] for f in factors]
            impacts = [f["impact"] for f in factors]
            severities = [f["severity"] for f in factors]

            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=impacts,
                        y=factor_names,
                        orientation="h",
                        text=severities,
                        textposition="auto",
                        marker_color=[
                            "#D9534F" if sev == "High" else "#F0AD4E" for sev in severities
                        ],
                    )
                ]
            )
            fig_imp.update_layout(
                title="Top Factors Driving the Change (Hover for Details)",
                xaxis_title="Relative Change Score",
                yaxis={"autorange": "reversed"},
                height=320,
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            for idx, item in enumerate(factors, start=1):
                st.write(
                    f"**{idx}. {item['factor']}** ({item['severity']} impact): "
                    f"{item['explanation']}"
                )
        else:
            st.success("All input columns stayed consistent with your baseline data.")

        st.divider()
        st.subheader("Compare Any Column Visually")
        visuals = report.get("technical_details", {}).get("visual_distributions", {})
        if visuals:
            chosen_col = st.selectbox("Select a column to inspect", list(visuals.keys()))
            vdata = visuals[chosen_col]

            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Bar(
                    name="Baseline (Training)",
                    x=vdata["labels"],
                    y=vdata["baseline_pct"],
                    marker_color="#2E86AB",
                )
            )
            fig_dist.add_trace(
                go.Bar(
                    name="New Data (Production)",
                    x=vdata["labels"],
                    y=vdata["current_pct"],
                    marker_color="#E07A5F",
                )
            )
            fig_dist.update_layout(
                barmode="group",
                title=f"Distribution Shift for '{chosen_col}' (% of Rows)",
                xaxis_title=chosen_col,
                yaxis_title="Share of Rows (%)",
                height=380,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            b_miss = vdata.get("baseline_missing_pct", 0.0)
            c_miss = vdata.get("current_missing_pct", 0.0)
            if b_miss > 0 or c_miss > 0:
                st.caption(
                    f"Missing values in '{chosen_col}': **{b_miss}%** in baseline vs. "
                    f"**{c_miss}%** in new data."
                )

    with tab_actions:
        st.subheader("Recommended Steps to Improve Accuracy")
        suggestions = report.get("improvement_suggestions", [])
        for idx, tip in enumerate(suggestions, start=1):
            st.info(f"**Step {idx}:** {tip}")

        summary_df = pd.DataFrame(
            {
                "Step": list(range(1, len(suggestions) + 1)),
                "Recommended Action": suggestions,
            }
        )
        st.download_button(
            "Download Action Plan (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="mlguard_action_plan.csv",
            mime="text/csv",
        )