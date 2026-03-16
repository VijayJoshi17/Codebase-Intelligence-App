import chromadb
from chromadb.config import Settings
from src.processing import chunk_file, embed_texts
from src.graph import build_graph, save_graph

DB_PATH = ".chromadb"


def get_collection(repo_id: str):
    client = chromadb.PersistentClient(path=DB_PATH, settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(name=repo_id)


def index_repo(files: list[dict], repo_id: str, progress_callback=None):
    collection = get_collection(repo_id)

    if collection.count() > 0:
        return collection

    # Build and persist knowledge graph
    graph = build_graph(files)
    save_graph(graph, repo_id, DB_PATH)

    all_chunks, seen_ids = [], set()
    for f in files:
        for chunk in chunk_file(f):
            if chunk["id"] not in seen_ids:
                seen_ids.add(chunk["id"])
                all_chunks.append(chunk)

    batch_size = 50
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i: i + batch_size]
        texts = [c["text"] for c in batch]
        ids = [c["id"] for c in batch]
        metadatas = [{"path": c["path"]} for c in batch]
        embeddings = embed_texts(texts)

        collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)

        if progress_callback:
            progress_callback(min(i + batch_size, len(all_chunks)), len(all_chunks))

    return collection


def get_all_chunks(repo_id: str) -> list[dict]:
    """Return all stored chunks for a repo as {id, path, text} dicts."""
    collection = get_collection(repo_id)
    total = collection.count()
    if total == 0:
        return []
    result = collection.get(include=["documents", "metadatas"])
    return [
        {"id": id_, "path": meta["path"], "text": doc}
        for id_, meta, doc in zip(result["ids"], result["metadatas"], result["documents"])
    ]


def clear_index(repo_id: str):
    import os
    client = chromadb.PersistentClient(path=DB_PATH, settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection(name=repo_id)
    except Exception:
        pass
    graph_file = os.path.join(DB_PATH, f"{repo_id}_graph.json")
    if os.path.exists(graph_file):
        os.remove(graph_file)
