from src.processing import embed_query
from src.indexing import get_collection
from src.graph import load_graph, get_related_files

TOP_K = 5


def retrieve(query: str, repo_id: str) -> list[dict]:
    collection = get_collection(repo_id)
    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    seen_paths = set()
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        snippet = doc.split("\n\n", 1)[-1].strip()
        chunks.append({"text": doc, "snippet": snippet, "path": meta["path"], "score": 1 - dist})
        seen_paths.add(meta["path"])

    # Graph expansion: fetch one representative chunk per related file
    graph = load_graph(repo_id)
    related = get_related_files(list(seen_paths), graph, depth=1)

    if related:
        extra = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(len(related) * 2, collection.count()),
            where={"path": {"$in": related}},
            include=["documents", "metadatas", "distances"],
        )
        added = set()
        for doc, meta, dist in zip(
            extra["documents"][0],
            extra["metadatas"][0],
            extra["distances"][0],
        ):
            if meta["path"] not in added:
                snippet = doc.split("\n\n", 1)[-1].strip()
                chunks.append({
                    "text": doc, "snippet": snippet,
                    "path": meta["path"], "score": (1 - dist) * 0.85,  # slight discount
                })
                added.add(meta["path"])

    return chunks
