from app.services.scanner import scan_files
from tests.conftest import write_repo


def test_scan_filters_noise(tmp_path):
    root = write_repo(
        tmp_path,
        {
            "src/app.py": "print('hi')\n",
            "Dockerfile": "FROM python:3.12\n",
            ".env.example": "API_KEY=\n",
            "node_modules/x/index.js": "x\n",
            "dist/bundle.js": "x\n",
            "yarn.lock": "x\n",
            "static/app.min.js": "x\n",
            "empty.py": "   \n",
            "image.png": "not really\n",
            "big.py": "x = 1\n" * 50_000,
            "minified.js": "a" * 6000,
        },
    )
    (root / "binary.py").write_bytes(b"\x00\x01\x02")

    paths = {f.path for f in scan_files(root, max_file_bytes=100_000)}
    assert paths == {"src/app.py", "Dockerfile", ".env.example"}


def test_languages_detected(tmp_path):
    root = write_repo(tmp_path, {"a.ts": "let a = 1\n", "b.go": "package b\n", "Makefile": "all:\n"})
    langs = {f.path: f.language for f in scan_files(root)}
    assert langs == {"a.ts": "typescript", "b.go": "go", "Makefile": "makefile"}
