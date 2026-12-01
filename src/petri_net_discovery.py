import pandas as pd
import streamlit as st
import pm4py
from pm4py.visualization.petri_net import visualizer as pn_vis


# Available algorithms
miners = {
    "Alpha Miner": pm4py.discover_petri_net_alpha,
    "Heuristic Miner": pm4py.discover_petri_net_heuristics,
    "Inductive Miner": pm4py.discover_petri_net_inductive
}


# Load uploaded dataset
def upload_dataset():
    file = st.session_state.petri_file

    if file is not None:
        st.session_state.dataset = pd.read_csv(file)
        st.session_state.dataset_name = file.name

        for chat_state in st.session_state.chats.values():
            chat_state["dataset_sent"] = False


# Sidebar
with st.sidebar:

    st.header("Dataset")

    st.file_uploader(
        "Upload CSV",
        type=["csv"],
        key="petri_file",
        on_change=upload_dataset
    )

    if st.session_state.dataset is not None:
        st.success(st.session_state.dataset_name)

    st.divider()

    st.header("Algorithm")

    algorithm = st.selectbox(
        "Choose algorithm",
        ["All", "Alpha Miner", "Heuristic Miner", "Inductive Miner"]
    )


# Main page
st.title("Petri Nets")
st.divider()

if st.session_state.get("dataset") is None:
    st.warning("Please upload a CSV first.")
    st.stop()


# STEP 1 - Load dataset
raw = st.session_state.dataset.copy()

raw["Timestamp"] = pd.to_datetime(
    raw.Timestamp,
    format="mixed",
    errors="coerce"
)


# STEP 2 - Create raw and clean logs
log_raw = raw.dropna(subset=["Timestamp"])

# Cases with timestamp errors identified in Q1
q1_bad = [
    "Case_28", "Case_34", "Case_70", "Case_77", "Case_84",
    "Case_13", "Case_16", "Case_20", "Case_75", "Case_93",
    "Case_5", "Case_6", "Case_31", "Case_60", "Case_81"
]

log_clean = log_raw[~log_raw.CaseID.isin(q1_bad)]


# Format datasets for PM4Py
logs = {}

for name, df in [("Raw", log_raw), ("Clean", log_clean)]:

    logs[name] = pm4py.format_dataframe(
        df.copy(),
        case_id="CaseID",
        activity_key="Activity",
        timestamp_key="Timestamp"
    )


# STEP 3 - Select algorithms
if algorithm == "All":
    selected_miners = miners
else:
    selected_miners = {
        algorithm: miners[algorithm]
    }


# STEP 4 - Generate Petri nets
rows = []

for log_name, log in logs.items():

    st.header(f"{log_name} Dataset")

    st.write("Cases:", log["case:concept:name"].nunique())
    st.write("Events:", len(log))

    for miner_name, discover in selected_miners.items():

        st.subheader(miner_name)

        # Generate Petri net
        net, im, fm = discover(log)

        # Generate and display image
        gviz = pn_vis.apply(net, im, fm)
        gviz.graph_attr["dpi"] = "300"

        st.image(gviz.pipe(format="png"))

        # Calculate metrics
        sound = pm4py.check_soundness(net, im, fm)

        if isinstance(sound, tuple):
            sound = sound[0]

        fit = pm4py.fitness_token_based_replay(log, net, im, fm)

        prec = pm4py.precision_token_based_replay(log, net, im, fm)

        silent = sum(
            1 for t in net.transitions if t.label is None
        )

        # Store metrics
        rows.append({
            "log": log_name,
            "miner": miner_name,
            "places": len(net.places),
            "transitions": len(net.transitions),
            "silent_transitions": silent,
            "arcs": len(net.arcs),
            "sound": bool(sound),
            "fitness": round(fit["log_fitness"], 3),
            "fitting_traces_%": round(fit["perc_fit_traces"], 1),
            "precision": round(prec, 3)
        })

        st.divider()


# STEP 5 - Display metrics
st.header("Model Comparison")

metrics = pd.DataFrame(rows)

st.dataframe(metrics, hide_index=True)


# STEP 6 - Download metrics
st.download_button(
    "Download Metrics CSV",
    metrics.to_csv(index=False),
    "Q2_metrics.csv",
    on_click="ignore"
)