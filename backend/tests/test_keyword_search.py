from app.services.keyword_search import BM25Index, tokenize


def test_tokenize_splits_identifiers():
    tokens = tokenize("getUserById and parse_http_request")
    assert {"getuserbyid", "user", "parse_http_request", "http", "request"} <= set(tokens)
    assert "and" not in tokens


def test_bm25_ranks_exact_identifier_first():
    index = BM25Index(
        ["a", "b", "c"],
        [
            "def get_user_by_id(user_id): return db.fetch(user_id)",
            "def list_users(): return db.all()",
            "README about the project",
        ],
    )
    results = index.search("where is get_user_by_id defined?", limit=3)
    assert results[0][0] == "a"
    assert "c" not in [doc_id for doc_id, _ in results]
    assert index.search("zzz", 3) == []
