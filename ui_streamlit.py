
import streamlit as st
import requests


API_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Local RAG Application",
    page_icon="📚",
    layout="wide"
)


st.title("📚 RAG Application")
st.subheader("Ask questions about your PDF using local AI")


# -------------------------
# PDF SELECTION AND INDEXING
# -------------------------

st.header("1. Choose a local PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)


if st.button("Index PDF"):

    if uploaded_file is None:

        st.warning("Please select a PDF first.")

    else:

        with st.spinner("Extracting and indexing PDF..."):

            try:

                response = requests.post(
                    f"{API_URL}/index",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=600
                )

                response.raise_for_status()

                data = response.json()

                st.session_state["indexed"] = True
                st.session_state["filename"] = data["filename"]

                st.success("PDF indexed successfully!")

                st.write("Filename:", data["filename"])
                st.write("Passages:", data["passages"])

            except requests.RequestException as e:

                st.error(f"Indexing failed: {e}")


# -------------------------
# QUESTION AND RETRIEVAL
# -------------------------

st.divider()

st.header("2. Ask a question")

question = st.text_area(
    "Enter your question:",
    placeholder="Why does the Transformer decoder mask future positions?"
)


k = st.number_input(
    "Number of passages",
    min_value=1,
    max_value=10,
    value=4
)


mode = st.selectbox(
    "Choose an operation",
    [
        "Passages only",
        "Answer with sources"
    ]
)


if st.button("Run"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        endpoint = (
            "/retrieve"
            if mode == "Passages only"
            else "/ask"
        )

        payload = {
            "question": question,
            "mode": "dense",
            "k": int(k)
        }

        try:

            with st.spinner("Searching document..."):

                response = requests.post(
                    f"{API_URL}{endpoint}",
                    json=payload,
                    timeout=600
                )

                response.raise_for_status()

                data = response.json()

            st.divider()

            if mode == "Answer with sources":

                st.header("3. Generated answer")

                st.markdown(data["answer"])

            else:

                st.header("3. Retrieved passages")

            st.header("4. Evidence")

            passages = data.get("passages", data.get("sources", []))

            if passages:

                for passage in passages:

                    with st.expander(
                        f"{passage['source_id']} | "
                        f"Page {passage['page']} | "
                        f"{passage['filename']}"
                    ):

                        st.write(
                            "**Passage ID:**",
                            passage["passage_id"]
                        )

                        st.write(
                            "**Similarity distance:**",
                            passage["score"]
                        )

                        st.write(passage["excerpt"])

            else:

                st.warning("No evidence passages were returned.")

        except requests.RequestException as e:

            st.error(f"Request failed: {e}")
