import time
import pandas as pd
import streamlit as st
import gemini_chat
import claude_chat

st.set_page_config(page_title="AI Assistant", layout="wide")

# Initialize session state
if "chats" not in st.session_state:
    st.session_state.chats = {
        "Gemini": {"chat": None, "messages": [], "dataset_sent": False},
        "Claude": {"chat": None, "messages": [], "dataset_sent": False},
    }

if "dataset" not in st.session_state:
    st.session_state.dataset = None
    st.session_state.dataset_name = None


# AI Assistant page
def assistant():

    # AI Assistant sidebar
    with st.sidebar:

        model = st.radio(
            "Choose model",
            ["Gemini", "Claude"],
            index=0 if st.session_state.get("selected_model", "Gemini") == "Gemini" else 1
        )

        st.session_state.selected_model = model

        backend = gemini_chat if model == "Gemini" else claude_chat
        state = st.session_state.chats[model]

        st.header("AI Assistant")
        st.info(backend.MODEL)
        st.caption("Analysis Engine: Python Code Execution")
        st.divider()

        if st.button("New Conversation", use_container_width=True):
            st.session_state.chats[model] = {
                "chat": None,
                "messages": [],
                "dataset_sent": False
            }
            st.rerun()

        # Dataset
        st.subheader("Dataset")

        if st.session_state.dataset is not None:
            st.success(st.session_state.dataset_name)
            st.caption(f"{len(st.session_state.dataset)} rows")

            with st.expander("Preview CSV"):
                st.dataframe(st.session_state.dataset.head(10))
        else:
            st.caption("No CSV uploaded (optional).")

        st.divider()

        # Session statistics
        st.subheader("Session Statistics")

        measurements = [
            m["metrics"] for m in state["messages"]
            if "metrics" in m
        ]

        st.metric("Requests", len(measurements))
        st.metric("Input Tokens", f'{sum(m["input"] for m in measurements):,}')
        st.metric("Output Tokens", f'{sum(m["output"] for m in measurements):,}')
        st.metric("Total Tokens", f'{sum(m["total"] for m in measurements):,}')
        st.metric("Total Time", f'{sum(m["time"] for m in measurements):.2f} s')

    # Main page
    st.title("AI Assistant")
    st.caption(backend.MODEL)
    st.divider()

    # Display previous messages
    for message_index, message in enumerate(state["messages"]):
        with st.chat_message(message["role"]):

            if message["role"] == "user":
                st.markdown(message["text"])

            else:
                answer = message["answer"]

                if answer["text"]:
                    st.markdown(answer["text"])

                for image in answer["images"]:
                    st.image(image)

                for method, csv in answer.get("repairs", {}).items():
                    st.download_button(
                        f"Download corrected CSV ({method})",
                        csv,
                        f"corrected_{method}.csv",
                        mime="text/csv",
                        key=f"repair_{message_index}_{method}",
                        on_click="ignore",
                    )

                if answer["code"] or answer["outputs"]:
                    with st.expander("Python code and execution output"):
                        with st.container(height=350):

                            for code in answer["code"]:
                                st.code(code, language="python")

                            for output in answer["outputs"]:
                                st.text(output)

                with st.expander("Response Statistics"):
                    m = message["metrics"]
                    columns = st.columns(5)

                    for column, label, key in zip(
                        columns,
                        ["Input", "Output", "Thinking", "Tool", "Total"],
                        ["input", "output", "thinking", "tool", "total"]
                    ):
                        column.metric(
                            label,
                            f'{m[key]:,}' if m[key] is not None else "N/A"
                        )

                    st.caption(
                        f'Response time: {m["time"]:.3f} s · '
                        f'Tool calls: {m["tool_calls"]}'
                    )

    # Chat input and CSV upload
    prompt = st.chat_input(
        "Send a message or upload a CSV...",
        accept_file=True,
        file_type=["csv"]
    )

    if prompt:
        question = prompt.text.strip()

        # Upload CSV
        if prompt.files:
            try:
                file = prompt.files[0]

                st.session_state.dataset = pd.read_csv(file)
                st.session_state.dataset_name = file.name

                for chat_state in st.session_state.chats.values():
                    chat_state["dataset_sent"] = False

            except Exception as error:
                st.error(f"Could not read CSV: {error}")
                st.stop()

        # Send question
        if question:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Generating response..."):
                    try:
                        if state["chat"] is None or (
                            model == "Gemini" and "repairs" not in state["chat"]
                        ):
                            state["chat"] = backend.create_chat()
                            state["dataset_sent"] = False

                        df = (
                            st.session_state.dataset
                            if not state["dataset_sent"] else None
                        )

                        start = time.perf_counter()

                        response = backend.send_message(
                            state["chat"], question, df
                        )

                        elapsed = time.perf_counter() - start

                        answer = backend.get_response(response, state["chat"])
                        metrics = backend.get_metrics(response, elapsed)

                        state["dataset_sent"] = True

                        state["messages"].append({
                            "role": "user",
                            "text": question
                        })

                        state["messages"].append({
                            "role": "assistant",
                            "answer": answer,
                            "metrics": metrics
                        })

                        st.rerun()

                    except Exception as error:
                        st.error(f"Unable to generate response: {error}")

        elif prompt.files:
            st.rerun()


# Define pages
assistant_page = st.Page(assistant, title="AI Assistant")
timestamp_page = st.Page("timestamp_error_detection.py", title="Timestamp Errors", url_path="timestamp_errors")
petri_page = st.Page("petri_net_discovery.py", title="Petri Nets", url_path="petri_net")

navigation = st.navigation(
    [assistant_page, timestamp_page, petri_page],
    position="hidden"
)

# Shared navigation buttons
with st.sidebar:

    if st.button("Claims Assistant", use_container_width=True):
        st.switch_page(assistant_page)

    if st.button("Event Log Diagnostics", use_container_width=True):
        st.switch_page(timestamp_page)

    if st.button("Petri Net Discovery", use_container_width=True):
        st.switch_page(petri_page)

    st.divider()

# Run selected page
navigation.run()
