import re
import pandas as pd
import streamlit as st

FULL_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


# Load dataset when a new CSV is uploaded
def upload_dataset():
    file = st.session_state.timestamp_file

    if file is not None:
        try:
            st.session_state.dataset = pd.read_csv(file)
            st.session_state.dataset_name = file.name

            for chat_state in st.session_state.chats.values():
                chat_state["dataset_sent"] = False

        except Exception as error:
            st.error(f"Could not read CSV: {error}")


# Timestamp Errors sidebar
with st.sidebar:

    st.header("Dataset")

    st.file_uploader(
        "Upload CSV",
        type=["csv"],
        key="timestamp_file",
        on_change=upload_dataset
    )

    if st.session_state.dataset is not None:
        st.success(st.session_state.dataset_name)


# Main page
st.title("Timestamp Error Detection")
st.divider()

if st.session_state.get("dataset") is None:
    st.warning("Please upload a CSV first.")
    st.stop()

df = st.session_state.dataset.copy()

df["Timestamp"] = df.Timestamp.fillna("").astype(str)
df["row"] = range(2, len(df) + 2)

st.write("Events:", len(df))
st.write("Cases:", df.CaseID.nunique())


# CHECK 1 - Missing timestamps
missing = df[df.Timestamp.str.strip() == ""]

st.subheader("1. Missing Timestamps")
st.write("Errors:", len(missing))
st.dataframe(missing[["row", "CaseID", "Activity"]])


# CHECK 2 - Malformed timestamps
present = df[df.Timestamp.str.strip() != ""]
malformed = present[~present.Timestamp.str.match(FULL_TS)]

st.subheader("2. Malformed Timestamps")
st.write("Errors:", len(malformed))
st.dataframe(malformed[["row", "CaseID", "Activity", "Timestamp"]])


# Convert timestamps to datetime
df["ts"] = pd.to_datetime(
    df.Timestamp,
    format="mixed",
    errors="coerce"
)


# CHECK 3 - Backwards timestamps
df["prev_activity"] = df.groupby("CaseID").Activity.shift(1)
df["prev_ts"] = df.groupby("CaseID").ts.shift(1)
df["gap_min"] = (df.ts - df.prev_ts).dt.total_seconds() / 60

backwards = df[df.gap_min < 0]

st.subheader("3. Backwards Timestamps")
st.write("Errors:", len(backwards))

st.dataframe(backwards[
    ["CaseID", "prev_activity", "prev_ts",
     "Activity", "ts", "gap_min"]
])


# CHECK 4 - Unusually long gaps
gaps = df[df.gap_min > 0].gap_min

q1, q3 = gaps.quantile([0.25, 0.75])
fence = q3 + 1.5 * (q3 - q1)

out = df[df.gap_min > fence]

st.subheader("4. Unusually Long Gaps")
st.write("Outlier threshold:", fence, "minutes")

st.dataframe(out[
    ["CaseID", "prev_activity", "Activity", "gap_min"]
])


# CHECK 5 - Activity order
variants = df.groupby("CaseID").Activity.agg(" > ".join)

st.subheader("5. Activity Order")
st.dataframe(variants.value_counts())


# Collect timestamp errors
errors = pd.concat([
    missing.assign(type="missing"),
    malformed.assign(type="malformed"),
    backwards.assign(type="backwards")
])

errors = errors[
    ["row", "CaseID", "Activity", "Timestamp", "type"]
]

st.subheader("Error Summary")
st.write("Total error findings:", len(errors))
st.write("Affected cases:", errors.CaseID.nunique())
st.dataframe(errors)


# Download results
st.download_button(
    "Download Errors CSV",
    errors.to_csv(index=False),
    "q1_errors.csv"
)