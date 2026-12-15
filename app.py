
import streamlit as st
import hashlib

from pathlib import Path

from src.pdf_processor import extract_pdf_text
from src.text_chunker import chunk_pages
from src.embeddings import generate_embeddings

from src.vector_store import (
    store_chunks,
    list_documents,
    delete_document
)

from src.rag_pipeline import answer_question


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Global application */

.stApp {
    background-color: #F7F8F6;
    color: #25312B;
}

html, body, [class*="css"] {
    font-family: "Inter", "Segoe UI", sans-serif;
}

.block-container {
    max-width: 1150px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #EFF2EE;
    border-right: 1px solid #E1E7E1;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

/* Typography */

h1, h2, h3 {
    color: #25312B;
    font-weight: 600;
    letter-spacing: -0.6px;
}

p {
    color: #59665E;
    line-height: 1.65;
}

/* Brand */

.brand {
    font-size: 1.7rem;
    font-weight: 700;
    color: #25312B;
    letter-spacing: -1px;
}

.brand-dot {
    color: #477A70;
}

.small-label {
    color: #7A877E;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 1.1px;
}

.subtitle {
    color: #77837B;
    font-size: 0.95rem;
}

/* Buttons */

.stButton > button {
    background-color: #477A70;
    color: #FFFFFF;
    border: 1px solid #477A70;
    border-radius: 7px;
    min-height: 40px;
    font-weight: 500;
    transition: background-color 0.2s ease;
}

.stButton > button:hover {
    background-color: #38665D;
    color: #FFFFFF;
    border-color: #38665D;
}

/* Secondary buttons */

.stButton > button[kind="secondary"] {
    background-color: #FFFFFF;
    color: #477A70;
    border: 1px solid #DCE4DD;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #BAC9BE;
    border-radius: 9px;
    padding: 0.6rem;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E4E9E4;
    border-radius: 12px;
    padding: 1.1rem;
    margin-bottom: 1rem;
}

/* Chat input */

[data-testid="stChatInput"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE4DD;
    border-radius: 10px;
}

[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF;
    color: #25312B;
}

/* Expanders */

[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E8E3;
    border-radius: 9px;
}

/* Dividers */

hr {
    border-color: #E1E7E1;
}

/* Status and source text */

.source-text {
    color: #477A70;
    font-size: 0.85rem;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 4. DOCUMENT UPLOAD FUNCTION
# ==========================================

def process_document(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    # Generate a unique ID based on file content
    document_id = hashlib.sha256(
        file_bytes
    ).hexdigest()[:16]

    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(uploaded_file.name).name

    file_path = upload_dir / (
        f"{document_id}_{safe_name}"
    )

    # Save PDF locally
    file_path.write_bytes(file_bytes)

    # Extract PDF text
    pages = extract_pdf_text(str(file_path))

    if not pages:
        raise ValueError("No extractable text found in PDF.")

    # Generate chunks
    chunks = chunk_pages(
        pages,
        chunk_size=500,
        overlap=100
    )

    if not chunks:
        raise ValueError("No text chunks generated.")

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Store in ChromaDB
    store_chunks(
        chunks,
        embeddings,
        document_name=safe_name,
        document_id=document_id
    )

    return len(chunks)


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">DocuMind<span class="brand-dot">.</span></div>',
        unsafe_allow_html=True
    )

    st.caption("YOUR DOCUMENT WORKSPACE")

    st.divider()

    # Upload section

    st.markdown(
        '<p class="small-label">UPLOAD DOCUMENTS</p>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if st.button(
        "Add to library",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Select at least one PDF.")

        else:

            for uploaded_file in uploaded_files:

                try:

                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        chunk_count = process_document(
                            uploaded_file
                        )

                    st.success(
                        f"{uploaded_file.name} added "
                        f"({chunk_count} chunks)"
                    )

                except Exception as error:

                    st.error(
                        f"Failed to process "
                        f"{uploaded_file.name}: {error}"
                    )

    st.divider()

    # Document library

    st.markdown(
        '<p class="small-label">YOUR LIBRARY</p>',
        unsafe_allow_html=True
    )

    documents = list_documents()

    if not documents:

        st.caption("No documents uploaded yet.")

    else:

        for document in documents:

            with st.container():

                col1, col2 = st.columns(
                    [5, 1],
                    vertical_alignment="center"
                )

                with col1:

                    st.markdown(
                        f"📄 **{document['source']}**"
                    )

                    st.caption(
                        f"{document['chunks']} chunks"
                    )

                with col2:

                    if st.button(
                        "×",
                        key=f"delete_{document['document_id']}"
                    ):

                        delete_document(
                            document["document_id"]
                        )

                        # Remove corresponding local file
                        if not document["document_id"].startswith("legacy:"):

                            upload_dir = Path("data/uploads")

                            for file in upload_dir.glob(
                                f"{document['document_id']}_*"
                            ):
                                file.unlink(missing_ok=True)

                        st.rerun()

    st.divider()

    # New chat

    if st.button(
        "＋  New chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Local document storage")
    st.caption("Powered by retrieval-augmented generation")


# ==========================================
# 6. MAIN HEADER
# ==========================================

st.markdown(
    '<p class="small-label">DOCUMENT INTELLIGENCE</p>',
    unsafe_allow_html=True
)

st.title("Ask your documents.")

st.markdown(
    '<p class="subtitle">'
    'Find information across your documents using natural language.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 7. WELCOME SCREEN
# ==========================================

if not st.session_state.messages:

    st.markdown("### Start a conversation")

    st.markdown(
        "Ask questions about your uploaded PDFs. "
        "DocuMind retrieves relevant information "
        "and provides answers with source references."
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Understand concepts**")

        st.caption(
            "Explain topics using your uploaded documents."
        )

        st.markdown("**Find specific information**")

        st.caption(
            "Locate definitions, facts and examples."
        )

    with col2:

        st.markdown("**Compare topics**")

        st.caption(
            "Compare concepts from your documents."
        )

        st.markdown("**Summarize documents**")

        st.caption(
            "Get concise explanations of relevant sections."
        )


# ==========================================
# 8. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander(
                    f"Sources ({len(sources)})"
                ):

                    for source in sources:

                        st.markdown(
                            f"📄 **{source['document']}** "
                            f"· Page {source['page']}"
                        )


# ==========================================
# 9. CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about your documents..."
)


if question:

    # Save user message

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    # Generate answer

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching your documents..."
        ):

            try:

                result = answer_question(
                    question,
                    top_k=5
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:

                    with st.expander(
                        f"Sources ({len(sources)})"
                    ):

                        for source in sources:

                            st.markdown(
                                f"📄 **{source['document']}** "
                                f"· Page {source['page']}"
                            )

                # Save assistant message

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                error_message = (
                    f"Something went wrong: {error}"
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
