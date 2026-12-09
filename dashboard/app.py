import json

import pandas as pd
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="MLGuard Observability Console", layout="wide")
st.title("MLGuard — Offline ML & Data Drift Observability")

with st.sidebar:
    st.subheader("Backend Status")
    try:
        health_resp = requests.get(f"{API_BASE}/health", timeout=3)
        if health_resp.status_code == 200:
            st.success(f"API Connected ({health_resp.json().get('status')})")
        else:
            st.error(f"API Error: {health_resp.status_code}")
    except requests.RequestException as exc:
        st.error(f"Backend unreachable: {exc}")

    st.divider()
    st.subheader("Authentication")
    email = st.text_input("Email", value="admin@mlguard.local")
    password = st.text_input("Password", value="Admin1234!", type="password")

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
                st.success(f"Logged in as {data['role']}")
            else:
                st.error(f"Login failed ({resp.status_code})")
        except requests.RequestException as exc:
            st.error(f"Request error: {exc}")

token = st.session_state.get("token")
if not token:
    st.info("Sign in from the sidebar to manage schemas, simulate drift, and inspect runs.")
    st.stop()

headers = {"Authorization": f"Bearer {token}"}
st.caption(
    f"Signed in as **{st.session_state.get('email')}** | Role: `{st.session_state.get('role')}`"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Schemas & Datasets",
        "2. Run Drift & Performance",
        "3. Root-Cause & Run History",
        "4. Governance & RBAC",
    ]
)

with tab1:
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Register Schema")
        ws_id = st.number_input("Workspace ID", min_value=1, value=1, step=1)
        schema_name = st.text_input("Schema Name", value="customer_churn")
        schema_ver = st.number_input("Version", min_value=1, value=1, step=1)
        cols_raw = st.text_area(
            "Feature Columns (JSON)",
            value='{"tenure": "numeric", "monthly_charges": "numeric", "contract": "categorical"}',
        )
        target_col = st.text_input("Target Column", value="churn")
        id_col = st.text_input("ID Column", value="customer_id")
        if st.button("Register Schema"):
            try:
                payload = {
                    "workspace_id": int(ws_id),
                    "name": schema_name,
                    "version": int(schema_ver),
                    "columns": json.loads(cols_raw),
                    "target_column": target_col or None,
                    "id_column": id_col or None,
                    "positive_class": "1",
                }
                r = requests.post(
                    f"{API_BASE}/api/v1/schemas", json=payload, headers=headers, timeout=5
                )
                if r.status_code == 201:
                    st.success(f"Registered schema ID {r.json()['id']}")
                else:
                    st.error(f"Failed ({r.status_code}): {r.text}")
            except Exception as exc:
                st.error(str(exc))

    with col_right:
        st.subheader("Simulate Synthetic Dataset")
        schemas_resp = requests.get(f"{API_BASE}/api/v1/schemas", headers=headers, timeout=5)
        schemas = schemas_resp.json() if schemas_resp.status_code == 200 else []
        if schemas:
            schema_map = {f"#{s['id']} - {s['name']} (v{s['version']})": s["id"] for s in schemas}
            chosen_schema_label = st.selectbox("Target Schema", list(schema_map.keys()))
            chosen_schema_id = schema_map[chosen_schema_label]

            sim_name = st.text_input("Dataset Name", value="prod_batch_shifted")
            sim_role = st.selectbox("Dataset Role", ["reference", "current"])
            scenario = st.selectbox(
                "Scenario", ["clean", "covariate_shift", "missingness_spike", "label_drift"]
            )
            severity = st.slider("Severity", min_value=0.0, max_value=1.0, value=0.7, step=0.05)
            row_count = st.number_input("Row Count", min_value=50, max_value=10000, value=400)
            seed = st.number_input("Random Seed", min_value=1, value=42, step=1)

            if st.button("Generate Dataset"):
                sim_payload = {
                    "schema_id": chosen_schema_id,
                    "name": sim_name,
                    "dataset_role": sim_role,
                    "row_count": int(row_count),
                    "scenario": scenario,
                    "severity": float(severity),
                    "random_seed": int(seed),
                }
                sr = requests.post(
                    f"{API_BASE}/api/v1/datasets/simulate",
                    json=sim_payload,
                    headers=headers,
                    timeout=10,
                )
                if sr.status_code == 201:
                    st.success(f"Dataset #{sr.json()['id']} ready ({sr.json()['row_count']} rows)")
                else:
                    st.error(f"Simulation failed: {sr.text}")
        else:
            st.info("Register a schema on the left first.")

with tab2:
    st.subheader("Execute Monitoring Run")
    ds_resp = requests.get(f"{API_BASE}/api/v1/datasets", headers=headers, timeout=5)
    datasets = ds_resp.json() if ds_resp.status_code == 200 else []

    if len(datasets) >= 2:
        ds_options = {
            f"#{d['id']} | {d['name']} ({d['dataset_role']}, {d['row_count']} rows)": d["id"]
            for d in datasets
        }
        base_label = st.selectbox("Baseline (Reference) Dataset", list(ds_options.keys()), index=0)
        curr_label = st.selectbox("Current (Production) Dataset", list(ds_options.keys()), index=1)
        pred_col = st.text_input("Optional Prediction Score Column (e.g. pred_prob)", value="")

        if st.button("Run Drift & Quality Check", type="primary"):
            run_payload = {
                "baseline_dataset_id": ds_options[base_label],
                "current_dataset_id": ds_options[curr_label],
                "prediction_column": pred_col.strip() or None,
            }
            rr = requests.post(
                f"{API_BASE}/api/v1/monitoring/runs",
                json=run_payload,
                headers=headers,
                timeout=10,
            )
            if rr.status_code == 201:
                run_data = rr.json()
                status_val = run_data["overall_status"]
                if status_val == "CRITICAL":
                    st.error(f"Run #{run_data['id']} Status: CRITICAL")
                elif status_val == "WARN":
                    st.warning(f"Run #{run_data['id']} Status: WARN")
                else:
                    st.success(f"Run #{run_data['id']} Status: OK")

                for finding in run_data["results"].get("findings", []):
                    st.write(f"- {finding}")
            else:
                st.error(f"Run failed ({rr.status_code}): {rr.text}")
    else:
        st.info("Create at least two datasets in Tab 1 to compare baseline vs. current.")

with tab3:
    st.subheader("Monitoring Run History & Root-Cause Explainability")
    runs_resp = requests.get(f"{API_BASE}/api/v1/monitoring/runs", headers=headers, timeout=5)
    runs = runs_resp.json() if runs_resp.status_code == 200 else []

    if runs:
        run_map = {
            (
                f"Run #{r['id']} [{r['overall_status']}] "
                f"(Base #{r['baseline_dataset_id']} vs Curr #{r['current_dataset_id']})"
            ): r
            for r in runs
        }
        selected_run_label = st.selectbox("Inspect Monitoring Run", list(run_map.keys()))
        selected_run = run_map[selected_run_label]
        res = selected_run["results"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Status", selected_run["overall_status"])
        m2.metric(
            "Drifted Features",
            f"{selected_run['drifted_feature_count']} / {selected_run['total_feature_count']}",
        )
        target_info = res.get("target_drift")
        m3.metric(
            "Target Drift JS",
            f"{target_info['js_divergence']:.3f}" if target_info else "N/A",
        )

        st.markdown("**Feature-Level Drift & Quality Breakdown**")
        feat_rows = []
        for fname, fdata in res.get("features", {}).items():
            feat_rows.append(
                {
                    "Feature": fname,
                    "Type": fdata.get("logical_type"),
                    "Status": fdata.get("status"),
                    "PSI": fdata.get("psi"),
                    "KS": fdata.get("ks_statistic"),
                    "JS Div": fdata.get("js_divergence"),
                    "Missing Delta %": fdata.get("missing_delta_pct"),
                }
            )
        if feat_rows:
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True)

        exp = res.get("explainability", {})
        st.markdown("**Ranked Root-Cause Drivers**")
        drivers = exp.get("top_drivers", [])
        if drivers:
            st.dataframe(pd.DataFrame(drivers), use_container_width=True)
        else:
            st.write("No drifted features detected.")

        st.markdown("**Recommended Engineering Actions**")
        for rec in exp.get("recommendations", []):
            st.write(f"- {rec}")
    else:
        st.info("No monitoring runs recorded yet.")

with tab4:
    st.subheader("RBAC & Governance Check")
    if st.button("Test Admin-Only Endpoint"):
        admin_resp = requests.get(f"{API_BASE}/api/v1/auth/admin-check", headers=headers, timeout=5)
        if admin_resp.status_code == 200:
            st.success(f"Access Granted: {admin_resp.json()}")
        else:
            st.warning(f"Blocked ({admin_resp.status_code}): {admin_resp.text}")
