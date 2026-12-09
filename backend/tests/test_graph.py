from app.services.graph import build_graph, graph_summary, related_files
from app.services.scanner import SourceFile, detect_language


def _files(mapping):
    return [SourceFile(path=p, content=c, language=detect_language(p.split("/")[-1])) for p, c in mapping.items()]


def test_python_absolute_relative_and_src_layout_imports():
    graph = build_graph(
        _files(
            {
                "app/__init__.py": "",
                "app/api/routes.py": "from app.services.store import save\nfrom ..core import config\n",
                "app/services/store.py": "import os\nimport json\nfrom . import helpers\n",
                "app/services/helpers.py": "",
                "app/core/config.py": "",
                "app/core/__init__.py": "from .config import *\n",
                "src/lib/thing.py": "",
                "src/main.py": "from lib.thing import x\nimport logging\n",
                "tools/logging.py": "",  # must NOT be matched by `import logging`
            }
        )
    )
    assert graph["app/api/routes.py"]["imports"] == ["app/services/store.py", "app/core/config.py"]
    assert graph["app/services/store.py"]["imports"] == ["app/services/helpers.py"]
    assert graph["app/core/__init__.py"]["imports"] == ["app/core/config.py"]
    assert graph["src/main.py"]["imports"] == ["src/lib/thing.py"]
    assert "app/api/routes.py" in graph["app/services/store.py"]["imported_by"]


def test_from_package_import_submodule():
    graph = build_graph(_files({"pkg/__init__.py": "", "pkg/a.py": "", "main.py": "from pkg import a\n"}))
    assert graph["main.py"]["imports"] == ["pkg/a.py"]


def test_js_relative_index_and_alias_imports():
    graph = build_graph(
        _files(
            {
                "src/index.ts": "import { a } from './util';\nimport b from './components';\nimport React from 'react';\n",
                "src/util.ts": "export const a = 1;\n",
                "src/components/index.tsx": "export * from './Button';\nconst x = require('../util');\n",
                "src/components/Button.tsx": "import { a } from '@/util';\n",
            }
        )
    )
    assert graph["src/index.ts"]["imports"] == ["src/util.ts", "src/components/index.tsx"]
    assert set(graph["src/components/index.tsx"]["imports"]) == {"src/components/Button.tsx", "src/util.ts"}
    assert graph["src/components/Button.tsx"]["imports"] == ["src/util.ts"]


def test_typescript_esm_imports_with_js_extension():
    # TypeScript ESM projects import "./options.js" for the source file "./options.ts".
    graph = build_graph(
        _files(
            {
                "source/index.ts": "import Ky from './core/Ky.js';\nexport type {Options} from './types/options.js';\n",
                "source/core/Ky.ts": "import {type Options} from '../types/options.js';\nimport {render} from './view.jsx';\n",
                "source/core/view.tsx": "",
                "source/types/options.ts": "",
                "source/legacy.mjs": "import x from './esm.mjs';\nimport y from './shim.js';\n",
                "source/esm.mjs": "",
                "source/shim.js": "",
            }
        )
    )
    assert graph["source/index.ts"]["imports"] == ["source/core/Ky.ts", "source/types/options.ts"]
    assert graph["source/core/Ky.ts"]["imports"] == ["source/types/options.ts", "source/core/view.tsx"]
    # Real .js/.mjs files still resolve to themselves.
    assert graph["source/legacy.mjs"]["imports"] == ["source/esm.mjs", "source/shim.js"]


def test_go_java_c_rust():
    graph = build_graph(
        _files(
            {
                "go.mod": "module example.com/proj\n",
                "cmd/main.go": 'package main\n\nimport (\n  "fmt"\n  "example.com/proj/internal/db"\n)\n',
                "internal/db/db.go": "package db\n",
                "src/main/java/com/acme/App.java": "import com.acme.util.Strings;\nimport java.util.List;\n",
                "src/main/java/com/acme/util/Strings.java": "",
                "native/main.c": '#include "util.h"\n#include <stdio.h>\n',
                "native/util.h": "",
                "src/lib.rs": "mod parser;\npub mod lexer;\n",
                "src/parser.rs": "",
                "src/lexer/mod.rs": "",
            }
        )
    )
    assert graph["cmd/main.go"]["imports"] == ["internal/db/db.go"]
    assert graph["src/main/java/com/acme/App.java"]["imports"] == ["src/main/java/com/acme/util/Strings.java"]
    assert graph["native/main.c"]["imports"] == ["native/util.h"]
    assert graph["src/lib.rs"]["imports"] == ["src/parser.rs", "src/lexer/mod.rs"]


def test_non_code_files_have_no_edges():
    graph = build_graph(_files({"README.md": "import foo from './a'\n", "a.js": ""}))
    assert graph["README.md"]["imports"] == []


def test_related_files_and_summary():
    graph = build_graph(_files({"a.py": "import b\n", "b.py": "import c\n", "c.py": ""}))
    assert related_files(["a.py"], graph) == ["b.py"]
    assert related_files(["a.py"], graph, depth=2) == ["b.py", "c.py"]
    summary = graph_summary(graph, ["b.py"])
    assert "b.py imports: c.py" in summary and "b.py is used by: a.py" in summary
