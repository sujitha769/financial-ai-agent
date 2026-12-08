import os
import streamlit as st
from dotenv import load_dotenv
from agent import FinancialAgent

load_dotenv()

st.set_page_config(
    page_title="Apple Financial AI Assistant",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Apple Financial AI Assistant")

st.caption(
    "Agentic Hybrid RAG | Apple FY2023 Form 10-K"
)

with st.sidebar:

    st.header("⚙️ Configuration")

    provider = st.radio(
        "Select Model Provider",
        ["Groq Cloud API", "Ollama Local LLM"]
    )

    if provider == "Groq Cloud API":

        provider_id = "groq"

        api_key = st.text_input(
            "Groq API Key",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password"
        )

        model = st.text_input(
            "Model",
            value="openai/gpt-oss-20b"
        )

    else:

        provider_id = "ollama"

        api_key = None

        model = st.text_input(
            "Local Model",
            value="llama3.2:1b"
        )

        st.info("Ollama must be running locally.")

    st.divider()

    st.subheader("Knowledge Base")

    st.success("Apple FY2023 Form 10-K")

    st.write("Retrieval: Hybrid Search")
    st.write("Vector Database: ChromaDB")
    st.write("Embeddings: all-MiniLM-L6-v2")
    st.write("Tools: Document Search & Calculator")

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):

        st.session_state.pop("agent", None)
        st.session_state["messages"] = []
        st.rerun()


configuration = (provider_id, model, api_key)

if "messages" not in st.session_state:

    st.session_state.messages = []

if (
    "agent" not in st.session_state
    or st.session_state.get("configuration") != configuration
):

    if provider_id == "groq" and not api_key:

        st.warning("Please enter your Groq API key.")
        st.stop()

    st.session_state.agent = FinancialAgent(
        provider=provider_id,
        api_key=api_key,
        model=model
    )

    st.session_state.configuration = configuration
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


question = st.chat_input(
    "Ask a question about Apple's annual report..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching and analyzing the report..."):

                answer = st.session_state.agent.ask(question)

            st.markdown(answer)

            with st.expander("Tools Used"):

                for tool in st.session_state.agent.tool_logs:

                    st.write(f"✓ {tool}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.error(f"Error: {e}")