import json

import pandas as pd
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="MLGuard — Simple Model Health Check", layout="wide")
st.title("MLGuard — Model Health & Accuracy Advisor")

with st.sidebar:
    st.subheader("Connection")
    try:
        health_resp = requests.get(f"{API_BASE}/health", timeout=3)
        if health_resp.status_code == 200:
            st.success("API Connected")
        else:
            st.error(f"API Error: {health_resp.status_code}")
    except requests.RequestException as exc:
        st.error(f"Backend unreachable: {exc}")

    st.divider()
    st.subheader("Sign In")
    email = st.text_input("Email", value="admin@mlguard.dev")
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
                st.success(f"Signed in ({data['role']})")
            else:
                st.error(f"Login failed ({resp.status_code})")
        except requests.RequestException as exc:
            st.error(f"Request error: {exc}")

    st.divider()
    ui_mode = st.radio(
        "Interface Mode",
        ["Simple Mode (Recommended)", "Advanced Technical View"],
        index=0,
    )

token = st.session_state.get("token")
if not token:
    st.info("Sign in from the left sidebar to check your ML model and datasets.")
    st.stop()

headers = {"Authorization": f"Bearer {token}"}
role = st.session_state.get("role", "VIEWER")
st.caption(f"Signed in as **{st.session_state.get('email')}** | Role: `{role}`")

if ui_mode == "Simple Mode (Recommended)":
    st.markdown(
        "Check whether your ML model's predictions are dropping, see **which factors** "
        "caused the change, and get **clear suggestions** to improve accuracy."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Step 1: Upload Model & Training Data")
        model_upload = st.file_uploader(
            "Upload your trained ML model (.pkl or .joblib) — optional",
            type=["pkl", "joblib"],
            disabled=(role == "VIEWER"),
            help="Skip this if your CSV files already contain a prediction column.",
        )
        if role == "VIEWER":
            st.caption("Viewer accounts can upload CSV datasets; model upload is restricted.")

        baseline_upload = st.file_uploader(
            "Upload Baseline / Training Dataset (.csv)",
            type=["csv"],
            key="simple_baseline_csv",
        )

    with col2:
        st.subheader("Step 2: Upload New Data & Target Column")
        new_upload = st.file_uploader(
            "Upload New Production Dataset (.csv)",
            type=["csv"],
            key="simple_new_csv",
        )
        target_col_input = st.text_input(
            "Target / Answer Column Name (optional — auto-detected if blank)",
            value="",
            placeholder="e.g. churn, target, label, price",
        )

    analyze_clicked = st.button(
        "Check Model Health & Get Suggestions",
        type="primary",
        use_container_width=True,
        disabled=(baseline_upload is None or new_upload is None),
    )

    if analyze_clicked and baseline_upload is not None and new_upload is not None:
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

        form_data = {"target_column": target_col_input.strip()}

        with st.spinner("Analyzing predictions and data changes..."):
            resp = requests.post(
                f"{API_BASE}/api/v1/simple/analyze",
                files=files,
                data=form_data,
                headers=headers,
                timeout=30,
            )

        if resp.status_code != 200:
            st.error(f"Could not analyze files ({resp.status_code}): {resp.text}")
        else:
            report = resp.json()
            st.divider()

            # Step 3: Plain-English Health & Prediction Score
            st.subheader("Step 3: Prediction Health & Why It Changed")
            if report["health_status"] == "HEALTHY":
                st.success(report["headline"])
            else:
                st.warning(report["headline"])

            perf = report.get("performance")
            if perf:
                m1, m2, m3 = st.columns(3)
                m1.metric(f"Baseline {perf['metric_name']}", f"{perf['baseline_score_pct']}%")
                m2.metric(
                    f"New {perf['metric_name']}",
                    f"{perf['current_score_pct']}%",
                    delta=f"{perf['delta_pct']:+.2f}%",
                )
                m3.metric("Rows Compared", f"{report['current_rows']}")
            else:
                st.info(
                    "No target/prediction column pair was detected, so input data stability "
                    "was checked directly."
                )

            factors = report.get("changing_factors", [])
            if factors:
                st.markdown("**Top Factors Causing the Change:**")
                for idx, item in enumerate(factors, start=1):
                    st.write(
                        f"{idx}. **{item['factor']}** ({item['severity']} impact): "
                        f"{item['explanation']}"
                    )
            else:
                st.write("No significant changes detected in your input columns.")

            # Step 4: Concrete Suggestions to Improve the Model
            st.subheader("Step 4: Suggested Actions to Improve Your Model")
            for idx, tip in enumerate(report.get("improvement_suggestions", []), start=1):
                st.write(f"**{idx}.** {tip}")

            with st.expander("Show Technical Metrics (Optional)"):
                st.json(report.get("technical_details", {}))

else:
    # Advanced Technical View (Phases 1-5)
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
                value=(
                    '{"tenure": "numeric", "monthly_charges": "numeric", '
                    '"contract": "categorical"}'
                ),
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
                except (json.JSONDecodeError, requests.RequestException) as exc:
                 st.error(str(exc))

        with col_right:
            st.subheader("Simulate Synthetic Dataset")
            schemas_resp = requests.get(f"{API_BASE}/api/v1/schemas", headers=headers, timeout=5)
            schemas = schemas_resp.json() if schemas_resp.status_code == 200 else []
            if schemas:
                schema_map = {
                    f"#{s['id']} - {s['name']} (v{s['version']})": s["id"] for s in schemas
                }
                chosen_schema_label = st.selectbox("Target Schema", list(schema_map.keys()))
                chosen_schema_id = schema_map[chosen_schema_label]

                sim_name = st.text_input("Dataset Name", value="prod_batch_shifted")
                sim_role = st.selectbox("Dataset Role", ["reference", "current"])
                scenario = st.selectbox(
                    "Scenario",
                    ["clean", "covariate_shift", "missingness_spike", "label_drift"],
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
                        st.success(
                            f"Dataset #{sr.json()['id']} ready ({sr.json()['row_count']} rows)"
                        )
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
            base_label = st.selectbox(
                "Baseline (Reference) Dataset", list(ds_options.keys()), index=0
            )
            curr_label = st.selectbox(
                "Current (Production) Dataset", list(ds_options.keys()), index=1
            )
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
            admin_resp = requests.get(
                f"{API_BASE}/api/v1/auth/admin-check", headers=headers, timeout=5
            )
            if admin_resp.status_code == 200:
                st.success(f"Access Granted: {admin_resp.json()}")
            else:
                st.warning(f"Blocked ({admin_resp.status_code}): {admin_resp.text}")