import re

import pytest

from app.core.errors import InvalidRepoUrl
from app.services.repo_url import parse_repo_url


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/tiangolo/fastapi",
        "https://github.com/tiangolo/fastapi/",
        "https://github.com/tiangolo/fastapi.git",
        "github.com/tiangolo/fastapi",
        "https://www.github.com/tiangolo/fastapi",
        "https://github.com/tiangolo/fastapi/tree/master/docs",
        "  https://github.com/tiangolo/fastapi  ",
    ],
)
def test_parses_valid_urls(url):
    ref = parse_repo_url(url)
    assert (ref.owner, ref.name) == ("tiangolo", "fastapi")
    assert ref.clone_url == "https://github.com/tiangolo/fastapi.git"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "file:///etc/passwd",
        "/home/user/repo",
        "ssh://git@github.com/a/b.git",
        "git@github.com:a/b.git",
        "https://gitlab.com/a/b",
        "https://github.com/a",
        "https://github.com/a/..",
        "https://github.com.evil.com/a/b",
        "https://github.com/a/b; rm -rf /",
    ],
)
def test_rejects_invalid_urls(url):
    with pytest.raises(InvalidRepoUrl):
        parse_repo_url(url)


def test_repo_id_is_valid_chroma_name_and_unique():
    long_a = parse_repo_url("https://github.com/" + "a" * 39 + "/" + "x" * 90 + "1")
    long_b = parse_repo_url("https://github.com/" + "a" * 39 + "/" + "x" * 90 + "2")
    for ref in (long_a, long_b, parse_repo_url("https://github.com/a/_.-")):
        assert 3 <= len(ref.repo_id) <= 63
        assert re.fullmatch(r"[a-z0-9][a-z0-9._-]*[a-z0-9]", ref.repo_id)
    assert long_a.repo_id != long_b.repo_id
    # Case-insensitive: GitHub treats these as the same repository.
    assert parse_repo_url("https://github.com/Foo/Bar").repo_id == parse_repo_url("https://github.com/foo/bar").repo_id
