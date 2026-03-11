"""
Second Brain — Multi-PDF Knowledge Base
- Upload once, stored permanently in ChromaDB
- Ask questions across all files OR filter by specific file
- Tables extracted properly with pdfplumber
- Direct Ollama API (no LangChain chains)
"""

import io, re, warnings, requests
import pandas as pd
import pdfplumber
import streamlit as st
from pathlib import Path

warnings.filterwarnings("ignore")

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR  = "./second_brain_db"   # permanent storage folder
LLM_MODEL   = "gemma3:1b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL  = "http://localhost:11434/api/generate"
K_CHUNKS    = 6   # how many chunks to retrieve per query
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════
#  OLLAMA
# ══════════════════════════════════════════════
def ask_ollama(prompt: str) -> str:
    try:
        r = requests.post(OLLAMA_URL, json={
            "model":  LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 2048,
                        "num_predict": 600, "num_thread": 6},
        }, timeout=180)
        result = r.json().get("response", "").strip()
        return result or "⚠️ Empty response from Ollama. Please try again."
    except requests.exceptions.ConnectionError:
        return "❌ Ollama not running! Open terminal → run: ollama serve"
    except Exception as e:
        return f"❌ Error: {e}"


# ══════════════════════════════════════════════
#  PDF → DOCUMENTS
# ══════════════════════════════════════════════
def extract_text_docs(pdf_path: str, source: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "],
    )
    docs = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for pg, page in enumerate(pdf.pages):
                txt = (page.extract_text() or "").replace('\x00', '').strip()
                if txt:
                    docs.append(Document(
                        page_content=txt,
                        metadata={"source": source, "page": pg, "doc_type": "text"}
                    ))
    except Exception as e:
        st.warning(f"Text extraction issue: {e}")
    if docs:
        chunks = splitter.split_documents(docs)
        for c in chunks:
            c.metadata["source"]   = source
            c.metadata["doc_type"] = "text"
        return chunks
    return []


def extract_table_docs(pdf_path: str, source: str) -> list:
    docs = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for pg, page in enumerate(pdf.pages):
                for table in (page.extract_tables() or []):
                    if not table or len(table) < 2:
                        continue
                    try:
                        header = [str(h or f"col{i}").strip() for i, h in enumerate(table[0])]
                        rows   = [[str(c or "").strip() for c in row] for row in table[1:]]
                        df = pd.DataFrame(rows, columns=header)
                        df.dropna(how="all", inplace=True)
                        for col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="ignore")
                        csv = df.to_csv(index=False)
                    except Exception:
                        csv = "\n".join([",".join(str(c) for c in r) for r in table])
                    docs.append(Document(
                        page_content=csv,
                        metadata={"source": source, "page": pg, "doc_type": "table"}
                    ))
    except Exception as e:
        st.warning(f"Table extraction issue: {e}")
    return docs


def get_full_text(pdf_path: str) -> str:
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                text += t + "\n"
    except Exception:
        pass
    return text.replace('\x00', '').strip()


# ══════════════════════════════════════════════
#  VECTOR STORE  (persistent)
# ══════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner=False)
def load_db():
    return Chroma(
        collection_name="second_brain",
        embedding_function=load_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def get_all_sources(db) -> list:
    try:
        r = db.get(include=["metadatas"])
        sources = {m["source"] for m in (r.get("metadatas") or []) if m and m.get("source")}
        return sorted(sources)
    except Exception:
        return []


def get_source_stats(db, source: str) -> dict:
    """Return chunk count and table count for a specific source."""
    try:
        r = db.get(
            where={"source": {"$eq": source}},
            include=["metadatas"]
        )
        metas = r.get("metadatas") or []
        text_count  = sum(1 for m in metas if m.get("doc_type") == "text")
        table_count = sum(1 for m in metas if m.get("doc_type") == "table")
        return {"text": text_count, "tables": table_count, "total": len(metas)}
    except Exception:
        return {"text": 0, "tables": 0, "total": 0}


def ingest_pdf(pdf_path: str, db) -> dict:
    source = Path(pdf_path).name
    # Check if already stored
    existing = get_all_sources(db)
    if source in existing:
        stats = get_source_stats(db, source)
        return {"status": "exists", "source": source, **stats}

    text_docs  = extract_text_docs(pdf_path, source)
    table_docs = extract_table_docs(pdf_path, source)
    all_docs   = text_docs + table_docs

    if not all_docs:
        return {"status": "empty", "source": source, "text": 0, "tables": 0, "total": 0}

    db.add_documents(all_docs)
    return {
        "status": "ok", "source": source,
        "text": len(text_docs), "tables": len(table_docs),
        "total": len(all_docs)
    }


def delete_source(db, source: str):
    """Remove all chunks for a specific source from the DB."""
    try:
        r   = db.get(where={"source": {"$eq": source}}, include=["metadatas"])
        ids = r.get("ids") or []
        if ids:
            db.delete(ids=ids)
        return True
    except Exception as e:
        st.error(f"Delete error: {e}")
        return False


# ══════════════════════════════════════════════
#  RETRIEVAL + ANSWER
# ══════════════════════════════════════════════
def retrieve_chunks(question: str, source_filter: str | None, db) -> list:
    """Get top K relevant chunks from DB."""
    try:
        sk = {"k": K_CHUNKS}
        if source_filter:
            sk["filter"] = {"source": {"$eq": source_filter}}
        return db.as_retriever(
            search_type="mmr",
            search_kwargs={**sk, "fetch_k": K_CHUNKS * 3, "lambda_mult": 0.7}
        ).invoke(question)
    except Exception as e:
        st.warning(f"Retrieval warning: {e}")
        return []


def pandas_filter(question: str, db, source_filter: str | None) -> tuple:
    """Direct pandas filter for numerical questions — fast & exact."""
    nums = re.findall(r"\b(\d+(?:\.\d+)?)\b", question)
    if not nums:
        return "", []
    threshold = float(nums[0])
    q  = question.lower()
    op = (">"  if any(w in q for w in ["above", "more than", "greater", "over", "exceed", "more"]) else
          "<"  if any(w in q for w in ["below", "less than", "under", "fewer"])                     else
          ">=" if any(w in q for w in ["at least", "minimum", "or above", "or more"])               else
          "<=" if any(w in q for w in ["at most", "maximum", "or below", "or less"])                else None)
    if not op:
        return "", []

    # Fetch table chunks
    try:
        where = (
            {"$and": [{"source": {"$eq": source_filter}}, {"doc_type": {"$eq": "table"}}]}
            if source_filter else {"doc_type": {"$eq": "table"}}
        )
        r     = db.get(where=where, include=["documents", "metadatas"])
        tdocs = [Document(page_content=d, metadata=m)
                 for d, m in zip(r.get("documents", []), r.get("metadatas", []))]
    except Exception:
        return "", []

    results, used = [], []
    for doc in tdocs:
        try:
            df = pd.read_csv(io.StringIO(doc.page_content))
            if df.empty:
                continue
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="ignore")
            for nc in df.select_dtypes(include="number").columns:
                sub = df.query(f"`{nc}` {op} {threshold}")
                if not sub.empty:
                    pg  = int(doc.metadata.get("page", 0)) + 1
                    src = doc.metadata.get("source", "")
                    results.append(
                        f"📄 **{src}** — Page {pg}\n"
                        f"Filter: {nc} {op} {threshold}\n\n"
                        + sub.to_string(index=False)
                        + f"\n\n*{len(sub)} record(s) found*"
                    )
                    used.append(doc)
        except Exception:
            continue

    return ("\n\n---\n\n".join(results), used) if results else ("", [])


def answer_question(question: str, source_filter: str | None, db) -> tuple:
    """
    Smart routing:
    1. Summarize  → full text → Ollama
    2. Numerical  → pandas filter → exact answer
    3. General    → MMR retrieval → Ollama
    """
    q_low = question.lower().strip()

    # ── Summarize ──────────────────────────────────────────────────────
    summarize_words = ["summarize", "summary", "overview", "what is this",
                       "about this", "describe", "main topic", "what is the main",
                       "tell me about", "what does this document", "explain"]
    if any(w in q_low for w in summarize_words):
        pdf_path = st.session_state.get("last_pdf", "")
        if pdf_path and Path(pdf_path).exists():
            text   = get_full_text(pdf_path)[:2500]
            prompt = (
                "Summarize the document below in clear bullet points.\n"
                "Cover: main topic, key data, and important findings.\n\n"
                f"Document:\n{text}\n\nSummary:"
            )
            return ask_ollama(prompt), [], "📝 Summary"

    # ── Numerical filter ───────────────────────────────────────────────
    num_words = ["above", "below", "more than", "less than", "greater", "fewer",
                 "at least", "at most", "over", "under", "scored", "marks",
                 "grade", "rank", "highest", "lowest", "top", "bottom",
                 "count", "average", "total", "pass", "fail", "list"]
    if any(w in q_low for w in num_words) or re.search(r"\b\d+\b", question):
        ans, used = pandas_filter(question, db, source_filter)
        if ans:
            return ans, used, "🔢 Pandas Filter"

        # Fallback: LLM over table CSV
        try:
            where = (
                {"$and": [{"source": {"$eq": source_filter}}, {"doc_type": {"$eq": "table"}}]}
                if source_filter else {"doc_type": {"$eq": "table"}}
            )
            r     = db.get(where=where, include=["documents", "metadatas"])
            tdocs = [Document(page_content=d, metadata=m)
                     for d, m in zip(r.get("documents", []), r.get("metadatas", []))]
        except Exception:
            tdocs = []

        if tdocs:
            csv_ctx = "\n\n".join(
                f"File: {d.metadata.get('source','')} | Page {int(d.metadata.get('page',0))+1}\n{d.page_content}"
                for d in tdocs[:4]
            )
            prompt = (
                "You are a data analyst. Read the tables below and answer the question.\n"
                "List all matching rows clearly. Only use data from the tables.\n\n"
                f"{csv_ctx}\n\nQuestion: {question}\nAnswer:"
            )
            return ask_ollama(prompt), tdocs[:4], "📋 Table Analysis"

    # ── General RAG ────────────────────────────────────────────────────
    chunks = retrieve_chunks(question, source_filter, db)
    if not chunks:
        return (
            "No relevant information found.\n\n"
            "Tips:\n"
            "• Make sure your PDF is uploaded and indexed (green tick)\n"
            "• Try selecting a specific file from the dropdown\n"
            "• Rephrase your question",
            [], "🔍 RAG"
        )

    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('source','')} | p.{int(d.metadata.get('page',0))+1}]\n{d.page_content}"
        for d in chunks
    )
    prompt = (
        "You are a helpful assistant with access to documents.\n"
        "Answer the question using ONLY the context below.\n"
        "Cite which file/page the information comes from.\n"
        "If not found, say: This information is not in the uploaded documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )
    return ask_ollama(prompt), chunks, "🔍 RAG"


# ══════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════
st.set_page_config(page_title="Second Brain", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: #f8fafc !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] { background: #0f172a !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] small { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #f1f5f9 !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: #2563eb !important; color: #fff !important;
    border: none !important; border-radius: 7px !important;
    font-weight: 600 !important; width: 100% !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #1d4ed8 !important;
}

/* ── Top bar ── */
.topbar {
    background: linear-gradient(135deg, #0f172a 0%, #1e40af 100%);
    padding: 1.5rem 2rem; border-radius: 14px; margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(15,23,42,0.2);
}
.topbar h1 { font-size: 1.8rem; font-weight: 800; margin: 0;
             color: #ffffff !important; letter-spacing: -.02em; }
.topbar p  { font-size: .8rem; margin: .3rem 0 0; color: #93c5fd !important;
             font-family: 'JetBrains Mono', monospace; }

/* ── Cards ── */
.card {
    background: #ffffff; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 1.2rem 1.5rem; margin-bottom: 1rem;
    box-shadow: 0 1px 6px rgba(0,0,0,0.06);
}
.lbl {
    font-size: .63rem; font-weight: 700; letter-spacing: .12em;
    text-transform: uppercase; color: #64748b !important;
    margin-bottom: .6rem; display: block;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Answer box ── */
.answer-box {
    background: #ffffff !important;
    border: 1.5px solid #e2e8f0;
    border-left: 5px solid #2563eb;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    margin-top: .6rem;
    color: #0f172a !important;
    font-size: .96rem;
    line-height: 1.9;
    white-space: pre-wrap;
    word-wrap: break-word;
    box-shadow: 0 2px 8px rgba(37,99,235,0.08);
}

/* ── Path badge ── */
.path-tag {
    display: inline-flex; align-items: center; gap: .3rem;
    background: #eff6ff; color: #1d4ed8 !important;
    border: 1px solid #bfdbfe; border-radius: 20px;
    padding: .25rem 1rem; font-size: .72rem; font-weight: 700;
    margin-bottom: .6rem; font-family: 'JetBrains Mono', monospace;
}

/* ── File chip ── */
.file-chip {
    display: inline-flex; align-items: center; gap: .3rem;
    background: #f0fdf4; border: 1px solid #bbf7d0;
    color: #166534 !important; border-radius: 6px;
    padding: .3rem .8rem; font-size: .78rem; font-weight: 500;
    margin: .2rem .3rem .2rem 0;
}
.src-chip {
    display: inline-block; background: #f1f5f9;
    border: 1px solid #e2e8f0; border-radius: 4px;
    padding: .12rem .55rem; font-family: 'JetBrains Mono', monospace;
    font-size: .7rem; color: #475569 !important; margin: .12rem .18rem .12rem 0;
}
.src-chip b { color: #2563eb !important; }

/* ── Buttons ── */
.stButton > button {
    background: #2563eb !important; color: #ffffff !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 600 !important; width: 100% !important;
    padding: .6rem 1rem !important;
}
.stButton > button:hover { background: #1d4ed8 !important; }

/* ── Inputs ── */
div[data-testid="stTextArea"] textarea {
    background: #ffffff !important; color: #0f172a !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 10px !important; font-size: .95rem !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: #ffffff !important; color: #0f172a !important;
}

/* ── Stats bar ── */
.stats-row {
    display: flex; gap: 1rem; margin-bottom: 1rem; flex-wrap: wrap;
}
.stat-box {
    background: #ffffff; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: .8rem 1.2rem; flex: 1; min-width: 120px;
    text-align: center; box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.stat-num { font-size: 1.6rem; font-weight: 800; color: #2563eb !important; }
.stat-label { font-size: .72rem; color: #64748b !important; margin-top: .1rem; }

/* General text */
p, li, span, label, div { color: #1e293b; }
h1, h2, h3 { color: #0f172a !important; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="topbar">
  <h1>🧠 Second Brain</h1>
  <p>Upload once · Store forever · Ask anything · Get answers from your files</p>
</div>
""", unsafe_allow_html=True)

# Session state
for key, val in [("last_pdf", ""), ("do_summarize", False)]:
    if key not in st.session_state:
        st.session_state[key] = val

db = load_db()

# ── Sidebar: Upload ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📁 Knowledge Base")
    st.markdown("Upload your important files. They are stored permanently.")

    st.markdown("---")
    uploaded = st.file_uploader(
        "Add a PDF to your brain",
        type=["pdf"],
        label_visibility="visible",
        help="Files are stored permanently in ChromaDB"
    )

    if uploaded:
        tmp = Path("./knowledge_base"); tmp.mkdir(exist_ok=True)
        save_path = tmp / uploaded.name
        save_path.write_bytes(uploaded.read())
        st.session_state["last_pdf"] = str(save_path)

        with st.spinner(f"Indexing {uploaded.name}…"):
            result = ingest_pdf(str(save_path), db)

        if result["status"] == "ok":
            st.success(
                f"✅ **{result['source']}** added!\n\n"
                f"📄 {result['text']} text chunks\n"
                f"📋 {result['tables']} tables"
            )
        elif result["status"] == "exists":
            st.info(
                f"Already in brain: **{result['source']}**\n\n"
                f"📄 {result['text']} chunks · 📋 {result['tables']} tables"
            )
        else:
            st.error("Could not extract content from this PDF.")

    st.markdown("---")

    # Show all stored files with delete option
    all_sources = get_all_sources(db)
    if all_sources:
        st.markdown(f"### 📚 Stored Files ({len(all_sources)})")
        for src in all_sources:
            col1, col2 = st.columns([3, 1])
            with col1:
                stats = get_source_stats(db, src)
                st.markdown(
                    f"**{src}**\n\n"
                    f"<small style='color:#94a3b8'>{stats['text']} chunks · {stats['tables']} tables</small>",
                    unsafe_allow_html=True
                )
            with col2:
                if st.button("🗑️", key=f"del_{src}", help=f"Remove {src}"):
                    if delete_source(db, src):
                        st.success(f"Removed {src}")
                        st.rerun()
    else:
        st.info("No files yet.\nUpload a PDF above ↑")

    st.markdown("---")
    st.markdown("### ⚡ Quick Actions")
    if st.button("📝 Summarize selected PDF"):
        st.session_state["do_summarize"] = True
    st.markdown("---")
    st.caption(f"Model: {LLM_MODEL} · Direct API")


# ── Main ──────────────────────────────────────────────────────────────────────
sources = get_all_sources(db)

# Stats row
if sources:
    total_chunks = sum(get_source_stats(db, s)["total"] for s in sources)
    total_tables = sum(get_source_stats(db, s)["tables"] for s in sources)
    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-box">
            <div class="stat-num">{len(sources)}</div>
            <div class="stat-label">Files Stored</div>
        </div>
        <div class="stat-box">
            <div class="stat-num">{total_chunks}</div>
            <div class="stat-label">Total Chunks</div>
        </div>
        <div class="stat-box">
            <div class="stat-num">{total_tables}</div>
            <div class="stat-label">Tables Found</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

left, right = st.columns([2, 1], gap="large")

with right:
    st.markdown('<div class="card"><span class="lbl">Search in which file?</span>', unsafe_allow_html=True)
    if not sources:
        st.info("No files in brain yet.\nUpload PDFs in the sidebar →")
        sel = None
    else:
        file_options = ["🔍 All Files"] + sources
        choice = st.selectbox("file", file_options, label_visibility="collapsed")
        sel    = None if choice == "🔍 All Files" else choice
        if sel:
            st.markdown(f'<span class="file-chip">📄 {sel}</span>', unsafe_allow_html=True)
        else:
            st.caption(f"Searching across all {len(sources)} file(s)")
    st.markdown("</div>", unsafe_allow_html=True)

    if sources:
        st.markdown('<div class="card"><span class="lbl">Files in Brain</span><br>', unsafe_allow_html=True)
        for s in sources:
            stats = get_source_stats(db, s)
            st.markdown(
                f'<span class="file-chip">📄 {s}</span>'
                f'<small style="color:#94a3b8;font-size:.7rem;"> {stats["total"]} chunks</small><br>',
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

with left:
    # Summarize handler
    if st.session_state["do_summarize"]:
        st.session_state["do_summarize"] = False
        pdf_path = st.session_state.get("last_pdf", "")
        if pdf_path and Path(pdf_path).exists():
            with st.spinner("Reading and summarizing… (30-60 sec)"):
                text   = get_full_text(pdf_path)[:2500]
                prompt = (
                    "Summarize the document below in clear bullet points.\n"
                    "Include: main topic, key data, and important findings.\n\n"
                    f"Document:\n{text}\n\nSummary:"
                )
                summary = ask_ollama(prompt)
            st.markdown('<span class="path-tag">📝 Summary</span>', unsafe_allow_html=True)
            st.markdown(f'<div class="answer-box">{summary}</div>', unsafe_allow_html=True)
        else:
            st.warning("Upload a PDF first, then click Summarize.")

    # Question input
    st.markdown('<span class="lbl">Ask anything about your files</span>', unsafe_allow_html=True)
    question = st.text_area(
        "q", height=120, label_visibility="collapsed",
        placeholder=(
            'Examples:\n'
            '"List all students who scored above 60 marks"\n'
            '"Summarize the project report"\n'
            '"What are the key points from the meeting notes?"\n'
            '"Who has the highest marks in the class?"'
        ),
    )

    ask_btn = st.button(
        "Ask  →",
        disabled=(not sources or not question.strip()),
        help="Select a file or search all files"
    )

    if ask_btn and question.strip():
        with st.spinner("Searching your knowledge base…"):
            ans_text, ans_docs, path_label = answer_question(question, sel, db)

        st.markdown(f'<span class="path-tag">{path_label}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="answer-box">{ans_text}</div>', unsafe_allow_html=True)

        if ans_docs:
            seen  = set()
            chips = ""
            for d in ans_docs:
                src   = d.metadata.get("source", "?")
                pg    = d.metadata.get("page", "?")
                dtype = d.metadata.get("doc_type", "text")
                key   = (src, pg, dtype)
                if key not in seen:
                    seen.add(key)
                    pgl  = int(pg) + 1 if isinstance(pg, (int, float)) else pg
                    icon = "📋" if dtype == "table" else "📄"
                    chips += f'<span class="src-chip">{icon} {src} <b>p.{pgl}</b></span>'
            st.markdown(
                f'<div style="margin-top:.8rem">'
                f'<span class="lbl">Sources Used</span><br>{chips}</div>',
                unsafe_allow_html=True,
            )

    elif not sources:
        st.markdown("""
        <div class="card" style="border:2px dashed #cbd5e1;text-align:center;padding:3rem;">
          <p style="font-size:2rem;margin:0;">🧠</p>
          <p style="color:#64748b;font-size:1rem;margin:.5rem 0 0;font-weight:500;">
            Your Second Brain is empty
          </p>
          <p style="color:#94a3b8;font-size:.85rem;margin:.3rem 0 0;">
            Upload PDFs in the sidebar to get started
          </p>
        </div>
        """, unsafe_allow_html=True)