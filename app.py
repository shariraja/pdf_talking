import os
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import HumanMessage, SystemMessage

# ── Load environment ──────────────────────────────────────────────────────────
load_dotenv()
openai_api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="S.S_AI · PDF Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

/* ── Root variables ── */
:root {
    --gold:       #c9a84c;
    --gold-light: #e8c97a;
    --dark:       #0a0a0f;
    --dark2:      #111118;
    --dark3:      #1a1a24;
    --dark4:      #22222f;
    --border:     rgba(201,168,76,0.18);
    --text:       #e8e8f0;
    --text-muted: #888899;
    --radius:     14px;
}

/* ── Global reset ── */
html, body, .stApp {
    background: var(--dark) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif;
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 2rem 2rem !important; max-width: 100% !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--dark2) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div { padding: 0 !important; }

/* ── Logo block ── */
.ss-logo-wrap {
    background: linear-gradient(135deg, #0e0e16 0%, #1a1624 100%);
    border-bottom: 1px solid var(--border);
    padding: 2rem 1.5rem 1.5rem;
    text-align: center;
}
.ss-logo {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2rem;
    letter-spacing: 0.08em;
    background: linear-gradient(135deg, var(--gold) 0%, var(--gold-light) 50%, var(--gold) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.ss-tagline {
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.25em;
    color: var(--text-muted);
    margin-top: 0.4rem;
    text-transform: uppercase;
}
.ss-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--gold), transparent);
    margin: 1.2rem 0 0;
    opacity: 0.4;
}

/* ── Sidebar sections ── */
.sb-section {
    padding: 1.2rem 1.5rem;
    border-bottom: 1px solid var(--border);
}
.sb-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.2em;
    color: var(--gold);
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: var(--dark3) !important;
    border: 1px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 0.5rem !important;
}
[data-testid="stFileUploader"] label { color: var(--text-muted) !important; font-size: 0.85rem !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { color: var(--text-muted) !important; }

/* ── Buttons ── */
.stButton > button {
    width: 100%;
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--text-muted) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.1em !important;
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    border-color: var(--gold) !important;
    color: var(--gold) !important;
    background: rgba(201,168,76,0.06) !important;
}

/* ── Main header ── */
.main-header {
    background: linear-gradient(135deg, var(--dark2) 0%, var(--dark3) 100%);
    border-bottom: 1px solid var(--border);
    padding: 1.5rem 2.5rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
    margin: 0 -2rem 2rem -2rem;
}
.main-logo-sm {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.4rem;
    letter-spacing: 0.06em;
    background: linear-gradient(135deg, var(--gold), var(--gold-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.main-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1.1rem;
    color: var(--text);
    letter-spacing: 0.02em;
}
.main-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-top: 0.15rem;
}
.header-sep {
    width: 1px;
    height: 40px;
    background: var(--border);
    margin: 0 0.5rem;
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #4ade80;
    box-shadow: 0 0 8px #4ade80;
    animation: pulse 2s infinite;
    flex-shrink: 0;
}
@keyframes pulse {
    0%,100% { opacity: 1; box-shadow: 0 0 8px #4ade80; }
    50% { opacity: 0.6; box-shadow: 0 0 16px #4ade80; }
}
.header-right {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.status-text {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    color: #4ade80;
    letter-spacing: 0.12em;
}

/* ── Stats bar ── */
.stats-bar {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.stat-card {
    flex: 1;
    background: var(--dark2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    text-align: center;
}
.stat-value {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1.5rem;
    color: var(--gold);
    line-height: 1;
}
.stat-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.18em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-top: 0.3rem;
}

/* ── Chat container ── */
.chat-wrap {
    background: var(--dark2);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    min-height: 200px;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.3rem 0 !important;
}
[data-testid="stChatMessageContent"] {
    background: var(--dark3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem 1.2rem !important;
    font-size: 0.93rem !important;
    line-height: 1.65 !important;
    color: var(--text) !important;
}

/* User message accent */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    border-color: rgba(201,168,76,0.3) !important;
    background: linear-gradient(135deg, var(--dark3), #1e1a2e) !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1.5px solid var(--gold) !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea {
    background: #ffffff !important;
    color: #111111 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem !important;
    caret-color: #111111 !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #999999 !important;
}
[data-testid="stChatInputSubmitButton"] {
    color: var(--gold) !important;
}

/* ── Success / error / info ── */
[data-testid="stAlert"] {
    background: var(--dark3) !important;
    border-radius: var(--radius) !important;
    border: 1px solid var(--border) !important;
    font-size: 0.88rem !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--gold) !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--dark3) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    color: var(--text-muted) !important;
    letter-spacing: 0.08em !important;
}

/* ── Progress bar ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, var(--gold), var(--gold-light)) !important;
    border-radius: 4px !important;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    background: var(--dark2);
    border: 1px dashed var(--border);
    border-radius: 18px;
}
.empty-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    opacity: 0.5;
}
.empty-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1.3rem;
    color: var(--text);
    margin-bottom: 0.5rem;
}
.empty-text {
    font-size: 0.88rem;
    color: var(--text-muted);
    line-height: 1.7;
    max-width: 380px;
    margin: 0 auto 2rem;
}
.steps-grid {
    display: flex;
    justify-content: center;
    gap: 1.5rem;
    flex-wrap: wrap;
    margin-top: 1.5rem;
}
.step-item {
    background: var(--dark3);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.3rem;
    min-width: 140px;
    text-align: center;
}
.step-num {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.4rem;
    color: var(--gold);
    opacity: 0.5;
    line-height: 1;
}
.step-text {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.4rem;
    line-height: 1.4;
}

/* ── PDF badge ── */
.pdf-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(201,168,76,0.1);
    border: 1px solid rgba(201,168,76,0.3);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--gold);
    letter-spacing: 0.08em;
    margin-bottom: 1rem;
}

/* ── Section heading ── */
.section-heading {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    color: var(--text);
    letter-spacing: 0.04em;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.section-heading::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Footer ── */
.ss-footer {
    text-align: center;
    padding: 2rem 0 0.5rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.2em;
    color: var(--text-muted);
    text-transform: uppercase;
    opacity: 0.5;
}
.ss-footer span {
    background: linear-gradient(135deg, var(--gold), var(--gold-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
</style>
""", unsafe_allow_html=True)

# ── API Key check ─────────────────────────────────────────────────────────────
if not openai_api_key:
    st.error("⚠️ OpenAI API key not found! Add it to .env or Streamlit secrets.")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history"   not in st.session_state: st.session_state.chat_history   = []
if "vector_store"   not in st.session_state: st.session_state.vector_store   = None
if "pdf_processed"  not in st.session_state: st.session_state.pdf_processed  = False
if "last_file"      not in st.session_state: st.session_state.last_file      = None
if "total_chunks"   not in st.session_state: st.session_state.total_chunks   = 0
if "total_pages"    not in st.session_state: st.session_state.total_pages    = 0

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:

    # Logo
    st.markdown("""
    <div class="ss-logo-wrap">
        <div class="ss-logo">S.S_AI</div>
        <div class="ss-tagline">PDF Intelligence System</div>
        <div class="ss-divider"></div>
    </div>
    """, unsafe_allow_html=True)

    # Upload section
    st.markdown('<div class="sb-section">', unsafe_allow_html=True)
    st.markdown('<div class="sb-label">📁 Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop your PDF here",
        type=["pdf"],
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Controls
    st.markdown('<div class="sb-section">', unsafe_allow_html=True)
    st.markdown('<div class="sb-label">⚙️ Controls</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("🔄 New PDF"):
            st.session_state.pdf_processed = False
            st.session_state.vector_store  = None
            st.session_state.chat_history  = []
            st.session_state.last_file     = None
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

    # Stats (if PDF loaded)
    if st.session_state.pdf_processed:
        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-label">📊 Document Stats</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="display:flex; flex-direction:column; gap:0.6rem;">
            <div style="background:var(--dark3);border:1px solid var(--border);border-radius:10px;padding:0.7rem 1rem;display:flex;justify-content:space-between;align-items:center;">
                <span style="font-family:'Space Mono',monospace;font-size:0.65rem;color:var(--text-muted);letter-spacing:0.1em;">PAGES</span>
                <span style="font-family:'Syne',sans-serif;font-weight:700;color:var(--gold);">{st.session_state.total_pages}</span>
            </div>
            <div style="background:var(--dark3);border:1px solid var(--border);border-radius:10px;padding:0.7rem 1rem;display:flex;justify-content:space-between;align-items:center;">
                <span style="font-family:'Space Mono',monospace;font-size:0.65rem;color:var(--text-muted);letter-spacing:0.1em;">CHUNKS</span>
                <span style="font-family:'Syne',sans-serif;font-weight:700;color:var(--gold);">{st.session_state.total_chunks}</span>
            </div>
            <div style="background:var(--dark3);border:1px solid var(--border);border-radius:10px;padding:0.7rem 1rem;display:flex;justify-content:space-between;align-items:center;">
                <span style="font-family:'Space Mono',monospace;font-size:0.65rem;color:var(--text-muted);letter-spacing:0.1em;">MODEL</span>
                <span style="font-family:'Syne',sans-serif;font-weight:700;color:var(--gold);font-size:0.8rem;">GPT-4o-mini</span>
            </div>
            <div style="background:var(--dark3);border:1px solid var(--border);border-radius:10px;padding:0.7rem 1rem;display:flex;justify-content:space-between;align-items:center;">
                <span style="font-family:'Space Mono',monospace;font-size:0.65rem;color:var(--text-muted);letter-spacing:0.1em;">MESSAGES</span>
                <span style="font-family:'Syne',sans-serif;font-weight:700;color:var(--gold);">{len(st.session_state.chat_history)}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="padding:1.5rem;text-align:center;">
        <div style="font-family:'Space Mono',monospace;font-size:0.55rem;letter-spacing:0.2em;color:#444;text-transform:uppercase;">
            Powered by LangChain + OpenAI<br>
            <span style="color:var(--gold);opacity:0.6;">S.S_AI © 2025</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA — Header
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <div class="main-logo-sm">S.S_AI</div>
    <div class="header-sep"></div>
    <div>
        <div class="main-title">PDF Intelligence Chat</div>
        <div class="main-sub">Retrieval Augmented Generation · v2.0</div>
    </div>
    <div class="header-right">
        <div class="status-dot"></div>
        <div class="status-text">SYSTEM ONLINE</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PDF PROCESSING
# ══════════════════════════════════════════════════════════════════════════════
if uploaded_file:
    if not st.session_state.pdf_processed or st.session_state.last_file != uploaded_file.name:
        with st.spinner("🔍 Analyzing document..."):
            try:
                # Save temp file
                with open("temp.pdf", "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Load
                loader    = PyPDFLoader("temp.pdf")
                documents = loader.load()

                if not documents:
                    st.error("❌ Could not read this PDF. Please try another file.")
                    st.stop()

                # Split
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                chunks   = splitter.split_documents(documents)

                # Embed
                embeddings = OpenAIEmbeddings(api_key=openai_api_key)
                st.session_state.vector_store  = FAISS.from_documents(chunks, embeddings)
                st.session_state.pdf_processed  = True
                st.session_state.last_file      = uploaded_file.name
                st.session_state.chat_history   = []
                st.session_state.total_chunks   = len(chunks)
                st.session_state.total_pages    = len(documents)

                st.success(f"✅ **{uploaded_file.name}** — {len(documents)} pages · {len(chunks)} chunks indexed")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.stop()

    # ── PDF Badge ──────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="pdf-badge">
        📄 &nbsp; {uploaded_file.name} &nbsp;·&nbsp; {st.session_state.total_pages} pages &nbsp;·&nbsp; {st.session_state.total_chunks} chunks
    </div>
    """, unsafe_allow_html=True)

    # ── Chat history ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-heading">Conversation</div>', unsafe_allow_html=True)

    if st.session_state.chat_history:
        for q, a in st.session_state.chat_history:
            with st.chat_message("user", avatar="👤"):
                st.markdown(q)
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(a)
    else:
        st.markdown("""
        <div style="text-align:center;padding:2rem;color:var(--text-muted);font-size:0.85rem;font-family:'Space Mono',monospace;letter-spacing:0.08em;">
            ── ASK YOUR FIRST QUESTION BELOW ──
        </div>
        """, unsafe_allow_html=True)

    # ── Chat input ─────────────────────────────────────────────────────────────
    user_input = st.chat_input("Ask anything about your document...")

    if user_input and st.session_state.vector_store:
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                try:
                    # Retrieve
                    retriever = st.session_state.vector_store.as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": 4, "fetch_k": 10}
                    )
                    docs    = retriever.invoke(user_input)
                    context = "\n\n".join([d.page_content for d in docs])

                    # Build history context
                    history_text = ""
                    for q, a in st.session_state.chat_history[-6:]:
                        history_text += f"User: {q}\nAssistant: {a}\n\n"

                    # LLM
                    llm = ChatOpenAI(
                        api_key=openai_api_key,
                        model="gpt-4o-mini",
                        temperature=0.2,
                        max_tokens=1500,
                    )
                    messages = [
                        SystemMessage(content=f"""You are S.S_AI, an expert document intelligence assistant.
Your role is to provide accurate, detailed, and insightful answers based on the provided PDF content.

Guidelines:
- Always ground your answers in the document context provided
- Be thorough yet concise
- Use markdown formatting for clarity (bullet points, bold, etc.)
- If the answer is not in the document, say so clearly
- Maintain a professional and intelligent tone

DOCUMENT CONTEXT:
{context}

CONVERSATION HISTORY:
{history_text}"""),
                        HumanMessage(content=user_input)
                    ]

                    response = llm.invoke(messages)
                    answer   = response.content
                    st.markdown(answer)

                    # Source expander
                    with st.expander("📚 View Source Passages"):
                        for i, doc in enumerate(docs, 1):
                            page = doc.metadata.get("page", "?")
                            st.markdown(f"""
                            <div style="background:var(--dark4);border:1px solid var(--border);border-radius:10px;
                                        padding:0.8rem 1rem;margin-bottom:0.6rem;">
                                <div style="font-family:'Space Mono',monospace;font-size:0.62rem;
                                            color:var(--gold);letter-spacing:0.12em;margin-bottom:0.4rem;">
                                    SOURCE {i} · PAGE {int(page)+1 if isinstance(page, (int,float)) else page}
                                </div>
                                <div style="font-size:0.82rem;color:var(--text-muted);line-height:1.6;">
                                    {doc.page_content[:300]}{'...' if len(doc.page_content) > 300 else ''}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                except Exception as e:
                    answer = f"⚠️ Error: {str(e)}"
                    st.error(answer)

        st.session_state.chat_history.append((user_input, answer))

# ══════════════════════════════════════════════════════════════════════════════
# EMPTY STATE
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">🤖</div>
        <div class="empty-title">S.S_AI · PDF Intelligence</div>
        <div class="empty-text">
            Upload any PDF document and start an intelligent conversation.
            Powered by RAG — your AI reads, understands, and answers.
        </div>
        <div class="steps-grid">
            <div class="step-item">
                <div class="step-num">01</div>
                <div class="step-text">Upload your PDF from the sidebar</div>
            </div>
            <div class="step-item">
                <div class="step-num">02</div>
                <div class="step-text">Wait for indexing to complete</div>
            </div>
            <div class="step-item">
                <div class="step-num">03</div>
                <div class="step-text">Ask any question about the document</div>
            </div>
            <div class="step-item">
                <div class="step-num">04</div>
                <div class="step-text">Get precise answers with sources</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ss-footer">
    <span>S.S_AI</span> &nbsp;·&nbsp; PDF Intelligence System &nbsp;·&nbsp; Built with LangChain + OpenAI
</div>
""", unsafe_allow_html=True)
