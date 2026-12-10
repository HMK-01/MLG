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
    st.info("Sign in from the left sidebar to diagnose your ML model and datasets.")
    st.stop()

headers = {"Authorization": f"Bearer {token}"}
role = st.session_state.get("role", "VIEWER")

st.markdown(
    "Upload your **ML model**, your **training dataset**, and your **new shifted dataset** "
    "to uncover why predictions fail, explore interactive charts, and get model upgrade advice."
)

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("1. Upload ML Model")
    model_upload = st.file_uploader(
        "Trained Model (.pkl or .joblib)",
        type=["pkl", "joblib"],
        help="Supports classification or regression models (Scikit-learn, XGBoost, etc.).",
    )
with c2:
    st.subheader("2. Training Data")
    baseline_upload = st.file_uploader(
        "Baseline Training CSV (.csv)",
        type=["csv"],
        key="diag_base_csv",
    )
with c3:
    st.subheader("3. Shifted New Data")
    new_upload = st.file_uploader(
        "New / Shifted CSV (.csv)",
        type=["csv"],
        key="diag_new_csv",
    )

target_col_input = st.text_input(
    "Target / Answer Column Name (optional — auto-detected if left blank)",
    value="",
    placeholder="e.g. churn, target, label, price",
)

if st.button(
    "Diagnose Model & Visualize Shifts",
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

        with st.spinner("Running diagnostic checks and building interactive charts..."):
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

# Build dynamic tabs (Admin gets an extra Control Center tab)
base_tab_names = [
    "1. Overview & Health",
    "2. Failure Breakdown (Pie & Bar)",
    "3. Feature Drill-Down (Line & Bar)",
    "4. Failing Rows Explorer",
    "5. Fixes & Model Upgrade Advice",
]
if role == "ADMIN":
    base_tab_names.append("6. Admin Control Center")

tabs = st.tabs(base_tab_names)

if not report:
    with tabs[0]:
        st.info("Upload your model and CSV files above, then click **Diagnose Model**.")
else:
    st.divider()
    if report["health_status"] == "HEALTHY":
        st.success(report["headline"])
    else:
        st.warning(report["headline"])

    st.caption(
        f"**Data Type Detected:** {report['data_mode_description']}"
        + (
            f" | **Model Detected:** `{report['model_class_name']}`"
            if report.get("model_class_name")
            else ""
        )
    )

    # TAB 1: Overview & Health
    with tabs[0]:
        perf = report.get("performance")
        if perf:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Training {perf['metric_name']}", f"{perf['baseline_score_pct']}%")
            m2.metric(
                f"Shifted {perf['metric_name']}",
                f"{perf['current_score_pct']}%",
                delta=f"{perf['delta_pct']:+.2f}%",
            )
            m3.metric("Correct Predictions", perf["right_rows_count"])
            m4.metric("Failing Rows", perf["wrong_rows_count"])

            col_left, col_right = st.columns(2)
            with col_left:
                fig_bar = go.Figure(
                    data=[
                        go.Bar(
                            x=["Training Data", "Shifted New Data"],
                            y=[perf["baseline_score_pct"], perf["current_score_pct"]],
                            text=[
                                f"{perf['baseline_score_pct']}%",
                                f"{perf['current_score_pct']}%",
                            ],
                            textposition="auto",
                            marker_color=["#2E86AB", "#E07A5F" if perf["dropped"] else "#3D9970"],
                        )
                    ]
                )
                fig_bar.update_layout(
                    title=f"{perf['metric_name']} (Training vs. Shifted)",
                    yaxis_title=f"{perf['metric_name']} (%)",
                    yaxis_range=[0, 105],
                    height=350,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with col_right:
                fig_pie_acc = go.Figure(
                    data=[
                        go.Pie(
                            labels=["Correct Predictions", "Wrong Predictions"],
                            values=[perf["right_rows_count"], perf["wrong_rows_count"]],
                            hole=0.45,
                            marker_colors=["#3D9970", "#D9534F"],
                        )
                    ]
                )
                fig_pie_acc.update_layout(
                    title="Shifted Dataset Prediction Split",
                    height=350,
                )
                st.plotly_chart(fig_pie_acc, use_container_width=True)
        else:
            st.info(
                "No ground-truth answer column was found in the shifted CSV. Showing input data "
                "stability across your columns."
            )
            k1, k2 = st.columns(2)
            k1.metric("Training Rows", report["baseline_rows"])
            k2.metric("Shifted Rows", report["current_rows"])

    # TAB 2: Failure Breakdown (Pie & Bar)
    with tabs[1]:
        factors = report.get("changing_factors", [])
        if factors:
            names = [f["factor"] for f in factors]
            shares = [f["share_pct"] for f in factors]
            impacts = [f["impact"] for f in factors]
            severities = [f["severity"] for f in factors]

            p_col, b_col = st.columns(2)
            with p_col:
                fig_pie = go.Figure(
                    data=[
                        go.Pie(
                            labels=names,
                            values=shares,
                            hole=0.4,
                            textinfo="label+percent",
                        )
                    ]
                )
                fig_pie.update_layout(
                    title="Share of Total Data Shift / Failure Risk",
                    height=360,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with b_col:
                fig_rank = go.Figure(
                    data=[
                        go.Bar(
                            x=impacts,
                            y=names,
                            orientation="h",
                            text=severities,
                            textposition="auto",
                            marker_color=[
                                "#D9534F" if s == "High" else "#F0AD4E" for s in severities
                            ],
                        )
                    ]
                )
                fig_rank.update_layout(
                    title="Severity Ranking by Feature",
                    xaxis_title="Shift Impact Score",
                    yaxis={"autorange": "reversed"},
                    height=360,
                )
                st.plotly_chart(fig_rank, use_container_width=True)

            st.subheader("Personalized Failure Reasons")
            for idx, item in enumerate(factors, start=1):
                st.write(
                    f"**{idx}. {item['factor']}** ({item['share_pct']}% of shift impact): "
                    f"{item['explanation']}"
                )
        else:
            st.success("No major shifts detected across your columns.")

    # TAB 3: Feature Drill-Down (Line & Bar)
    with tabs[2]:
        visuals = report.get("visual_distributions", {})
        if visuals:
            chosen_col = st.selectbox(
                "Drill down into any column",
                list(visuals.keys()),
                key="drill_col_select",
            )
            vdata = visuals[chosen_col]

            d1, d2 = st.columns(2)
            with d1:
                fig_dist = go.Figure()
                fig_dist.add_trace(
                    go.Bar(
                        name="Training Data",
                        x=vdata["labels"],
                        y=vdata["baseline_pct"],
                        marker_color="#2E86AB",
                    )
                )
                fig_dist.add_trace(
                    go.Bar(
                        name="Shifted New Data",
                        x=vdata["labels"],
                        y=vdata["current_pct"],
                        marker_color="#E07A5F",
                    )
                )
                fig_dist.update_layout(
                    barmode="group",
                    title=f"Distribution Shift: '{chosen_col}' (Bar Chart)",
                    xaxis_title=chosen_col,
                    yaxis_title="Share of Rows (%)",
                    height=370,
                )
                st.plotly_chart(fig_dist, use_container_width=True)

            with d2:
                fig_line = go.Figure()
                fig_line.add_trace(
                    go.Scatter(
                        x=vdata["labels"],
                        y=vdata["error_rate_pct"],
                        mode="lines+markers",
                        name="Error / Risk Rate (%)",
                        line={"color": "#D9534F", "width": 3},
                        marker={"size": 8},
                    )
                )
                fig_line.update_layout(
                    title=f"Where Model Fails Across '{chosen_col}' (Line Chart)",
                    xaxis_title=chosen_col,
                    yaxis_title="Error / High-Risk Rate (%)",
                    yaxis_range=[0, 105],
                    height=370,
                )
                st.plotly_chart(fig_line, use_container_width=True)

    # TAB 4: Failing Rows Explorer
    with tabs[3]:
        st.subheader("Sample Rows Where Your Model Struggled")
        failing_rows = report.get("failing_rows", [])
        if failing_rows:
            st.write(
                "Inspect the exact input values on rows where your model predicted incorrectly "
                "or had low confidence:"
            )
            st.dataframe(pd.DataFrame(failing_rows), use_container_width=True)
        else:
            st.success("No failing or low-confidence rows detected in your shifted dataset.")

    # TAB 5: Fixes & Model Upgrade Advice
    with tabs[4]:
        st.subheader("1. Recommended Model Architecture / Algorithm Changes")
        for rec in report.get("model_recommendations", []):
            with st.container(border=True):
                st.markdown(f"**{rec['title']}**")
                st.write(f"**Why:** {rec['why']}")
                st.write(f"**What to do:** {rec['action']}")

        st.subheader("2. Data & Retraining Action Plan")
        suggestions = report.get("improvement_suggestions", [])
        for idx, tip in enumerate(suggestions, start=1):
            st.info(f"**Step {idx}:** {tip}")

        plan_df = pd.DataFrame(
            {
                "Step": list(range(1, len(suggestions) + 1)),
                "Action": suggestions,
            }
        )
        st.download_button(
            "Download Action Plan (CSV)",
            data=plan_df.to_csv(index=False).encode("utf-8"),
            file_name="mlguard_improvement_plan.csv",
            mime="text/csv",
        )

# TAB 6: Admin Control Center (ADMIN only)
if role == "ADMIN":
    with tabs[-1]:
        st.subheader("Admin Governance & Cleanup")
        st.caption(
            "Remove untrusted or problematic models/datasets from the database and disk, "
            "manage user accounts, and monitor activity."
        )

        art_resp = requests.get(f"{API_BASE}/api/v1/admin/artifacts", headers=headers, timeout=5)
        artifacts = art_resp.json() if art_resp.status_code == 200 else []
        st.markdown("**Uploaded Models & Datasets**")
        if artifacts:
            st.dataframe(pd.DataFrame(artifacts), use_container_width=True)
            del_options = {
                f"#{a['id']} | [{a['artifact_type']}] {a['original_filename']} "
                f"({a['size_bytes']} bytes)": a["id"]
                for a in artifacts
            }
            chosen_del = st.selectbox(
                "Select artifact to quarantine & delete", list(del_options.keys())
            )
            if st.button("Delete Selected Model / Dataset", type="primary"):
                del_id = del_options[chosen_del]
                dr = requests.delete(
                    f"{API_BASE}/api/v1/admin/artifacts/{del_id}",
                    headers=headers,
                    timeout=5,
                )
                if dr.status_code == 200:
                    st.success(f"Removed {dr.json()['filename']} from DB and disk.")
                    st.rerun()
                else:
                    st.error(f"Delete failed: {dr.text}")
        else:
            st.info("No uploaded models or datasets recorded yet.")

        st.divider()
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            st.markdown("**Workspace Users**")
            users_resp = requests.get(f"{API_BASE}/api/v1/admin/users", headers=headers, timeout=5)
            if users_resp.status_code == 200:
                st.dataframe(pd.DataFrame(users_resp.json()), use_container_width=True)

        with u_col2:
            st.markdown("**Create New User Account**")
            new_email = st.text_input("New User Email", key="adm_new_email")
            new_name = st.text_input("Full Name", key="adm_new_name")
            new_pass = st.text_input("Temporary Password", type="password", key="adm_new_pass")
            new_role = st.selectbox("Role", ["VIEWER", "ADMIN"], key="adm_new_role")
            if st.button("Create User"):
                cr = requests.post(
                    f"{API_BASE}/api/v1/admin/users",
                    json={
                        "email": new_email,
                        "full_name": new_name,
                        "password": new_pass,
                        "role": new_role,
                    },
                    headers=headers,
                    timeout=5,
                )
                if cr.status_code == 201:
                    st.success(f"Created user {cr.json()['email']}")
                    st.rerun()
                else:
                    st.error(f"Could not create user: {cr.text}")

        st.divider()
        st.markdown("**Recent Audit Activity**")
        logs_resp = requests.get(f"{API_BASE}/api/v1/admin/audit-logs", headers=headers, timeout=5)
        if logs_resp.status_code == 200 and logs_resp.json():
            st.dataframe(pd.DataFrame(logs_resp.json()), use_container_width=True)