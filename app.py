import os
import re
import tempfile
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()

from src.ingestion import clone_repo, scan_files
from src.indexing import index_repo, clear_index, get_all_chunks
from src.query import retrieve
from src.generation import generate_answer
from src.graph import load_graph


EXTENSION_LANGUAGE = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "jsx", ".tsx": "tsx", ".java": "java", ".go": "go",
    ".rs": "rust", ".cpp": "cpp", ".c": "c", ".cs": "csharp",
    ".rb": "ruby", ".php": "php", ".sh": "bash", ".yaml": "yaml",
    ".yml": "yaml", ".json": "json", ".md": "markdown", ".html": "html",
    ".css": "css", ".toml": "toml",
}

def get_language(path: str) -> str:
    ext = os.path.splitext(path)[-1].lower()
    return EXTENSION_LANGUAGE.get(ext, "text")


def repo_url_to_id(url: str) -> str:
    name = re.sub(r"https?://github\.com/", "", url).strip("/")
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:60]


st.set_page_config(page_title="Codebase Intelligence", page_icon="🧠", layout="wide")
st.title("🧠 Codebase Intelligence")
st.caption("Ask questions about any GitHub repository using natural language.")

# --- Sidebar: Repo Input ---
with st.sidebar:
    st.header("Repository")
    repo_url = st.text_input("GitHub URL", placeholder="https://github.com/owner/repo")
    reindex = st.checkbox("Force re-index", value=False)
    index_btn = st.button("Index Repository", type="primary", disabled=not repo_url)

# --- Session state ---
if "repo_id" not in st.session_state:
    st.session_state.repo_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []


EXT_COLORS = {
    ".py": "#4B8BBE", ".js": "#F7DF1E", ".ts": "#3178C6",
    ".jsx": "#61DAFB", ".tsx": "#61DAFB", ".java": "#ED8B00",
    ".go": "#00ADD8", ".rs": "#DEA584", ".md": "#83A598",
}


def _render_graph(repo_id: str):
    from pyvis.network import Network

    graph = load_graph(repo_id)
    if not graph:
        st.info("No graph data found. Re-index the repository.")
        return

    # Only include nodes that have at least one edge
    connected = {p for p, e in graph.items() if e["imports"] or e["imported_by"]}
    if not connected:
        st.info("No import relationships detected in this repository.")
        return

    net = Network(height="600px", width="100%", directed=True, bgcolor="#0e1117", font_color="#ffffff")
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

    for path in connected:
        ext = os.path.splitext(path)[-1].lower()
        color = EXT_COLORS.get(ext, "#888888")
        label = os.path.basename(path)
        net.add_node(path, label=label, title=path, color=color, size=18)

    for path, edges in graph.items():
        if path not in connected:
            continue
        for target in edges["imports"]:
            if target in connected:
                net.add_edge(path, target, arrows="to", color="#555555")

    html = net.generate_html()
    st.caption(f"Showing {len(connected)} files with import relationships. Nodes are color-coded by file type. Arrows show import direction.")
    components.html(html, height=620, scrolling=False)


def _chunk_kind(chunk_id: str) -> str:
    """Infer chunk type from its ID suffix."""
    suffix = chunk_id.split("::")[-1]
    if suffix == "module":
        return "module-level"
    if suffix.isdigit():
        return f"line {suffix}"
    return suffix


def _render_chunks(repo_id: str):
    chunks = get_all_chunks(repo_id)
    if not chunks:
        st.info("No chunks found. Index a repository first.")
        return

    # Group by file
    files_map: dict[str, list[dict]] = {}
    for c in chunks:
        files_map.setdefault(c["path"], []).append(c)

    # Sort files; sort chunks within each file by line number
    sorted_files = sorted(files_map.keys())
    for path in sorted_files:
        files_map[path].sort(key=lambda c: (
            0 if c["id"].split("::")[-1] == "module" else
            int(c["id"].split("::")[-1]) if c["id"].split("::")[-1].isdigit() else 0
        ))

    selected_file = st.selectbox(
        "Select a file to inspect chunks",
        sorted_files,
        format_func=lambda p: f"{os.path.basename(p)}  ({p})",
    )

    if not selected_file:
        return

    file_chunks = files_map[selected_file]
    st.caption(f"`{selected_file}` — {len(file_chunks)} chunk(s)")

    for i, chunk in enumerate(file_chunks, 1):
        kind = _chunk_kind(chunk["id"])
        snippet = chunk["text"].split("\n\n", 1)[-1].strip()
        with st.expander(f"Chunk {i} · {kind}", expanded=(i == 1)):
            st.code(snippet, language=get_language(selected_file))


if index_btn and repo_url:
    repo_id = repo_url_to_id(repo_url)

    if reindex:
        clear_index(repo_id)

    with st.status("Processing repository...", expanded=True) as status:
        st.write("📥 Cloning repository...")
        tmp_dir = tempfile.mkdtemp()
        try:
            clone_repo(repo_url, tmp_dir)
        except Exception as e:
            st.error(f"Failed to clone: {e}")
            st.stop()

        st.write("📂 Scanning files...")
        files = scan_files(tmp_dir)
        st.write(f"Found **{len(files)}** files.")

        st.write("🔍 Indexing chunks...")
        progress = st.progress(0)

        def update_progress(done, total):
            progress.progress(done / total, text=f"{done}/{total} chunks indexed")

        index_repo(files, repo_id, progress_callback=update_progress)

        st.session_state.repo_id = repo_id
        st.session_state.messages = []
        status.update(label="✅ Repository indexed!", state="complete")

# --- Tabs ---
if st.session_state.repo_id:
    st.divider()
    tab_chat, tab_graph, tab_chunks = st.tabs(["💬 Chat", "🗺️ Knowledge Graph", "📦 Chunks Explorer"])

    # --- Chat Tab ---
    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"📎 {len(msg['sources'])} source(s) referenced"):
                        for src in msg["sources"]:
                            st.caption(f"📄 `{src['path']}` — relevance: {src['score']:.0%}")
                            st.code(src["snippet"], language=get_language(src["path"]))

        if question := st.chat_input("e.g. How does authentication work?"):
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    chunks = retrieve(question, st.session_state.repo_id)
                    answer = generate_answer(question, chunks, repo_id=st.session_state.repo_id)

                st.markdown(answer)
                unique_sources = list({c["path"]: c for c in chunks}.values())
                with st.expander(f"📎 {len(unique_sources)} source(s) referenced"):
                    for src in unique_sources:
                        st.caption(f"📄 `{src['path']}` — relevance: {src['score']:.0%}")
                        st.code(src["snippet"], language=get_language(src["path"]))

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": unique_sources,
            })

    # --- Knowledge Graph Tab ---
    with tab_graph:
        _render_graph(st.session_state.repo_id)

    # --- Chunks Explorer Tab ---
    with tab_chunks:
        _render_chunks(st.session_state.repo_id)

else:
    st.info("👈 Enter a GitHub repository URL in the sidebar and click **Index Repository** to get started.")
