"""A language-independent outline of a source file: its definitions and the calls inside them.

Chunking (:mod:`app.services.chunking`) and the knowledge graph
(:mod:`app.services.knowledge_graph`) both work from this outline, so every language gets
syntax-aware chunks, real symbol spans, class/method nesting and call edges.

* Python uses the standard library's ``ast`` (exact, no extra dependency).
* Other languages use tree-sitter grammars from ``tree-sitter-language-pack`` (300+ languages).
  Grammars are downloaded on first use and cached; ``python -m app.services.syntax --prefetch``
  downloads the common ones ahead of time (the Docker image does this).
* If a grammar can't be loaded (offline, unknown language), :func:`outline` returns ``None``
  and callers fall back to the older line-pattern heuristics.

Rather than per-language query files, one tree walker recognises the node types grammars share
(``function_definition``, ``method_declaration``, ``class_specifier``, ``impl_item``...), which
keeps behaviour uniform and testable across languages.
"""

from __future__ import annotations

import ast
import logging
import threading
from dataclasses import dataclass, field

from app.services.paths import is_secondary_path

log = logging.getLogger(__name__)


@dataclass
class Definition:
    name: str
    qualname: str  # "Class.method" for methods, otherwise the name
    kind: str  # function | class | method | constant
    start_line: int  # 1-based, inclusive; includes leading doc comments, decorators, annotations
    end_line: int  # 1-based, inclusive
    signature: str = ""  # first line(s) of the declaration, e.g. "def sign(self, value: bytes) -> bytes:"
    children: list[Definition] = field(default_factory=list)  # methods of a class
    calls: list[str] = field(default_factory=list)  # names called inside the definition (in order)
    uses: list[str] = field(default_factory=list)  # other names it reads (to link the constants it uses)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


# Languages where tree-sitter adds nothing over the existing markup/data chunkers.
NOT_CODE = {
    "markdown",
    "markdown_inline",
    "json",
    "jsonc",
    "yaml",
    "toml",
    "xml",
    "html",
    "css",
    "scss",
    "ini",
    "csv",
    "dockerfile",
    "make",
    "sql",
    "rst",
    "text",
}

# Grammars downloaded by ``--prefetch`` (the Docker image runs it so indexing works offline).
COMMON_LANGUAGES = [
    "javascript",
    "typescript",
    "tsx",
    "java",
    "kotlin",
    "go",
    "rust",
    "c",
    "cpp",
    "csharp",
    "ruby",
    "php",
    "swift",
    "scala",
    "bash",
    "dart",
    "lua",
    "elixir",
    "haskell",
    "r",
    "julia",
    "zig",
    "solidity",
    "ocaml",
    "perl",
    "groovy",
    "objc",
    "vue",
    "svelte",
]


# ---------------------------------------------------------------------------
# Python (stdlib ast)
# ---------------------------------------------------------------------------

_PY_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _py_span(node: ast.AST) -> tuple[int, int]:
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    return start, node.end_lineno or node.lineno


def _py_calls(node: ast.AST) -> list[str]:
    names = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
    return names


def _py_uses(node: ast.AST) -> list[str]:
    return sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)})


def _py_constant(node: ast.AST) -> str | None:
    """The name of a module-level ``NAME = value`` / ``NAME: T = value`` (not a lambda)."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        target, value = node.targets[0], node.value
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        target, value = node.target, node.value
    else:
        return None
    return None if isinstance(value, ast.Lambda) else target.id


def _py_signature(lines: list[str], node: ast.AST) -> str:
    first = node.lineno - 1
    body_start = node.body[0].lineno - 1 if getattr(node, "body", None) else first + 1
    sig = " ".join(line.strip() for line in lines[first : max(first + 1, body_start)])
    return sig[:240]


def _python_outline(content: str) -> list[Definition] | None:
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return None
    lines = content.splitlines()
    out: list[Definition] = []
    for node in tree.body:
        constant = _py_constant(node)
        if constant:
            first = lines[node.lineno - 1].strip()
            signature = first.split("=", 1)[0].strip() if "=" in first else first
            out.append(
                Definition(
                    constant,
                    constant,
                    "constant",
                    node.lineno,
                    node.end_lineno or node.lineno,
                    signature[:240],
                    calls=_py_calls(node),
                    uses=_py_uses(node.value),
                )
            )
            continue
        if not isinstance(node, _PY_DEFS):
            continue
        start, end = _py_span(node)
        if isinstance(node, ast.ClassDef):
            cls = Definition(node.name, node.name, "class", start, end, _py_signature(lines, node))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    c_start, c_end = _py_span(child)
                    cls.children.append(
                        Definition(
                            child.name,
                            f"{node.name}.{child.name}",
                            "method",
                            c_start,
                            c_end,
                            _py_signature(lines, child),
                            calls=_py_calls(child),
                            uses=_py_uses(child),
                        )
                    )
            cls.calls = [name for child in cls.children for name in child.calls]
            out.append(cls)
        else:
            out.append(
                Definition(
                    node.name,
                    node.name,
                    "function",
                    start,
                    end,
                    _py_signature(lines, node),
                    calls=_py_calls(node),
                    uses=_py_uses(node),
                )
            )
    return out


# ---------------------------------------------------------------------------
# tree-sitter
# ---------------------------------------------------------------------------

# Node types that define a class-like container (its function children become methods).
_CLASS_TYPES = {
    "class_definition",
    "class_declaration",
    "abstract_class_declaration",
    "class_specifier",
    "struct_specifier",
    "union_specifier",
    "class",
    "module",  # ruby
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "union_item",
    "interface_declaration",
    "type_alias_declaration",  # ts `type Options = {...}`
    "enum_declaration",
    "record_declaration",
    "struct_declaration",
    "object_declaration",
    "protocol_declaration",
    "extension_declaration",
    "trait_declaration",
    "trait_definition",
    "object_definition",
    "contract_declaration",
    "library_declaration",
    "mixin_declaration",
    "type_spec",  # go: `type Server struct {...}`
}
# Node types that define a function or method.
_FUNCTION_TYPES = {
    "function_definition",
    "function_declaration",
    "function_item",
    "generator_function_declaration",
    "method_definition",
    "method_declaration",
    "method",
    "singleton_method",
    "constructor_declaration",
    "destructor_declaration",
    "function_signature_item",
    "init_declaration",
    "deinit_declaration",
    "operator_declaration",
    "fun_declaration",
    "function_statement",  # lua
    "local_function_statement",
    "function_definition_statement",
    "modifier_definition",  # solidity
    "constructor_definition",
}
# Anonymous functions that are named by the variable or property they are assigned to.
_LAMBDA_TYPES = {"arrow_function", "function_expression", "function", "generator_function", "lambda_expression"}
# Top-level declarations that can define constants: JS/TS `const`/`let`/`var`, rust `const`/`static`,
# go `const`/`var` blocks. Their specs are the individual `name = value` parts.
_CONSTANT_DECLS = {
    "lexical_declaration",
    "variable_declaration",
    "const_item",
    "static_item",
    "const_declaration",
    "var_declaration",
}
_CONSTANT_SPECS = {"variable_declarator", "const_spec", "var_spec"}
_ASSIGN_TYPES = {"variable_declarator", "pair", "assignment_expression", "public_field_definition", "field_definition"}
# Code blocks that are never containers of top-level definitions (closures, go func literals,
# lambdas, ruby/kotlin blocks passed to calls).
_OPAQUE_TYPES = {"func_literal", "lambda", "closure_expression", "block_argument", "do_block", "annotated_lambda"}
# Call sites.
_CALL_TYPES = {
    "call_expression",
    "call",
    "invocation_expression",
    "method_invocation",
    "function_call",
    "function_call_expression",
    "member_call_expression",
    "scoped_call_expression",
    "method_call",
    "method_call_expression",
    "new_expression",
    "object_creation_expression",
    "constructor_invocation",
    "macro_invocation",
}
_NAME_TYPES = {
    "identifier",
    "property_identifier",
    "field_identifier",
    "type_identifier",
    "simple_identifier",
    "constant",
    "name",
    "word",
    "shorthand_property_identifier",
    "private_property_identifier",
}
# Leading siblings that belong to a definition (doc comments, decorators, annotations).
_LEADING_TYPES = {"comment", "line_comment", "block_comment", "decorator", "attribute_item", "annotation"}
_WRAPPER_TYPES = {"export_statement", "decorated_definition", "template_declaration", "type_declaration"}

_lock = threading.Lock()
_parsers: dict[str, object] = {}
_failed: set[str] = set()


def tree_sitter_language(path: str) -> str | None:
    """The tree-sitter grammar name for ``path``, or None when it isn't parsed with tree-sitter."""
    try:
        import tree_sitter_language_pack as pack
    except ImportError:
        return None
    lang = pack.detect_language_from_path(path)
    if not lang or lang in NOT_CODE or lang == "python":
        return None
    return lang


def _parser(lang: str):
    """A cached parser for ``lang`` (downloads the grammar on first use), or None if unavailable."""
    with _lock:
        if lang in _parsers:
            return _parsers[lang]
        if lang in _failed:
            return None
        try:
            import tree_sitter_language_pack as pack

            parser = pack.get_parser(lang)
        except Exception as exc:  # noqa: BLE001 - offline, unknown grammar, load failure
            log.warning("No tree-sitter grammar for %s (%s); using line-based chunking", lang, exc)
            _failed.add(lang)
            return None
        _parsers[lang] = parser
        return parser


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace") if node.text else ""


def _last_name(node) -> str | None:
    """The rightmost identifier in ``node`` (``a.b.c`` -> ``c``, ``Svc::helper`` -> ``helper``)."""
    leaf = not node.named_children
    if node.type in _NAME_TYPES or (leaf and node.type.endswith("identifier")):
        return _text(node)
    for child in reversed(node.named_children):
        if child.type in {"arguments", "argument_list", "parameters", "parameter_list", "type_arguments"}:
            continue
        name = _last_name(child)
        if name:
            return name
    return None


def _definition_name(node) -> str | None:
    named = node.child_by_field_name("name")
    if named is not None:
        return _last_name(named) or _text(named)
    # C/C++: `int Svc::helper(int x)` -> declarator -> function_declarator -> qualified_identifier
    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        inner = declarator.child_by_field_name("declarator")
        if inner is None:
            return _last_name(declarator)
        declarator = inner
    for field_name in ("type", "trait"):  # rust `impl Thing`, `impl Trait for Thing`
        typed = node.child_by_field_name(field_name)
        if typed is not None:
            return _last_name(typed)
    for child in node.named_children:  # kotlin/swift: first identifier-like child
        if child.type in _NAME_TYPES or child.type.endswith("identifier"):
            return _text(child)
    return None


def _lambda_name(node) -> str | None:
    """The name a lambda is bound to: `const f = () => ...`, `{ f: function () {} }`."""
    parent = node.parent
    if parent is None or parent.type not in _ASSIGN_TYPES:
        return None
    target = (
        parent.child_by_field_name("name") or parent.child_by_field_name("key") or parent.child_by_field_name("left")
    )
    return _last_name(target) if target is not None else None


def _receiver(node) -> str | None:
    """The type a function defined outside its class belongs to.

    Go ``func (s *Server) Run()`` -> ``Server``; C++ ``int Svc::helper()`` -> ``Svc``.
    """
    receiver = node.child_by_field_name("receiver")
    if receiver is not None:
        for child in _descendants(receiver):
            if child.type == "type_identifier":
                return _text(child)
        return None
    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        scope = declarator.child_by_field_name("scope")
        if scope is not None:
            return _last_name(scope)
        declarator = declarator.child_by_field_name("declarator")
    return None


def _body(node):
    """A definition's body: the ``body`` field, or the first block-like child (kotlin, swift...)."""
    body = node.child_by_field_name("body")
    if body is not None:
        return body
    for child in node.named_children:
        if child.type.endswith(("body", "block")) or child.type in {"compound_statement", "declaration_list"}:
            return child
    return None


def _descendants(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def _start_row(node) -> int:
    """Row where a definition starts, pulled up over wrappers, doc comments and decorators."""
    anchor = node
    while anchor.parent is not None and anchor.parent.type in _WRAPPER_TYPES:
        anchor = anchor.parent
    if node.type in _LAMBDA_TYPES and anchor.parent is not None and anchor.parent.type in _ASSIGN_TYPES:
        anchor = anchor.parent  # `const f = () =>` starts at the declaration
        while anchor.parent is not None and anchor.parent.type in {
            "lexical_declaration",
            "variable_declaration",
            "export_statement",
        }:
            anchor = anchor.parent
    row = anchor.start_point[0]
    sibling = anchor.prev_named_sibling
    while sibling is not None and sibling.type in _LEADING_TYPES and sibling.end_point[0] >= row - 1:
        row = sibling.start_point[0]
        sibling = sibling.prev_named_sibling
    return row


# "#" alone is not a comment marker: JS private members (`#retry()`) and Rust attributes start with it.
def _constant_signature(source: bytes, node) -> str:
    """`export const defaultRetryOptions: InternalRetryOptions` (the declaration up to `=`)."""
    text = source[node.start_byte : min(node.end_byte, node.start_byte + 600)].decode("utf-8", errors="replace")
    head = text.split("=", 1)[0] if "=" in text else text.splitlines()[0]
    return " ".join(head.split()).rstrip(":").strip()[:240]


def _uses_in(node, own_name: str) -> list[str]:
    """Plain identifiers read inside ``node`` (to link the top-level constants it uses)."""
    names = {_text(n) for n in _descendants(node) if n.type == "identifier"}
    names.discard(own_name)
    return sorted(names)


_COMMENT_PREFIXES = ("//", "/*", "*", "# ", "#!", "--", ";;")


def _signature(source: bytes, node) -> str:
    """Declaration text up to the body: `export class Greeter extends Base`, `func (s *S) Run() error`."""
    start_node = node
    if node.type in _LAMBDA_TYPES and node.parent is not None and node.parent.type in _ASSIGN_TYPES:
        start_node = node.parent  # `const handler = async (req) =>`
    body = _body(node)
    has_body = body is not None and body.start_byte > start_node.start_byte
    end = body.start_byte if has_body else min(node.end_byte, start_node.start_byte + 1000)
    text = source[start_node.start_byte : end].decode("utf-8", errors="replace")
    # Drop doc comments some grammars include in the node (rust `///`).
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln != "#" and not ln.startswith(_COMMENT_PREFIXES)]
    if not has_body:
        lines = lines[:1]  # no body: the declaration is its first line
    return " ".join(" ".join(lines).split()).rstrip("{:=;").strip()[:240]


def _calls_in(node) -> list[tuple[int, str]]:
    """(row, callee name) for each call inside ``node``."""
    found = []
    for child in _descendants(node):
        if child.type not in _CALL_TYPES:
            continue
        target = (
            child.child_by_field_name("function")
            or child.child_by_field_name("method")
            or child.child_by_field_name("name")
            or child.child_by_field_name("macro")
            or child.child_by_field_name("constructor")
            or child.child_by_field_name("type")
            or (child.named_children[0] if child.named_children else None)
        )
        name = _last_name(target) if target is not None else None
        if name:
            found.append((child.start_point[0], name))
    return found


def _tree_sitter_outline(content: str, lang: str) -> list[Definition] | None:
    parser = _parser(lang)
    if parser is None:
        return None
    source = content.encode("utf-8")
    try:
        tree = parser.parse(source)
    except Exception as exc:  # noqa: BLE001
        log.warning("tree-sitter failed to parse a %s file (%s)", lang, exc)
        return None
    out: list[Definition] = []

    def make(node, name: str, kind: str, owner: str | None) -> Definition:
        start = _start_row(node)
        qual = f"{owner}.{name}" if owner else name
        calls = [n for _, n in _calls_in(node) if n != name]
        signature = _constant_signature(source, node) if kind == "constant" else _signature(source, node)
        return Definition(
            name, qual, kind, start + 1, node.end_point[0] + 1, signature, calls=calls, uses=_uses_in(node, name)
        )

    def constants(node) -> bool:
        """Top-level `const NAME = value` and friends. Returns False if ``node`` isn't one."""
        if node.type not in _CONSTANT_DECLS:
            return False
        if node.type in {"const_item", "static_item"}:  # rust: the item is the definition
            name = _last_name(node.child_by_field_name("name")) if node.child_by_field_name("name") else None
            if name:
                out.append(make(node, name, "constant", None))
            return True
        specs = [c for c in node.named_children if c.type in _CONSTANT_SPECS]
        for spec in specs:
            target = spec.child_by_field_name("name")
            value = spec.child_by_field_name("value")
            if (
                target is None
                or value is None
                or target.type not in _NAME_TYPES
                and not target.type.endswith("identifier")
            ):
                continue  # destructuring, or a declaration without a value
            inner = value.named_children[0] if value.type == "expression_list" and value.named_children else value
            if inner.type in _LAMBDA_TYPES:
                visit(spec, None)  # `const f = () => ...`: a function, found as before
                continue
            span = node if len(specs) == 1 else spec
            if inner.type == "func_literal":  # go: `var handler = func(...) {...}`
                out.append(make(span, _text(target), "function", None))
            else:
                out.append(make(span, _text(target), "constant", None))
        return True

    def visit(node, owner: Definition | None) -> None:
        for child in node.named_children:
            kind = None
            name = None
            if child.type in _CLASS_TYPES and not (owner and owner.kind == "class" and child.type == "type_spec"):
                # A struct/union specifier without a body is just a type reference.
                if child.type in {"struct_specifier", "union_specifier", "class_specifier"} and (
                    child.child_by_field_name("body") is None
                ):
                    visit(child, owner)
                    continue
                name = _definition_name(child)
                kind = "class"
            elif child.type in _FUNCTION_TYPES:
                name = _definition_name(child)
                kind = "method" if owner is not None and owner.kind == "class" else "function"
            elif child.type in _LAMBDA_TYPES:
                name = _lambda_name(child)
                kind = "method" if owner is not None and owner.kind == "class" else "function"

            if kind and name:
                if kind == "class":
                    if owner is not None and owner.kind == "function":
                        continue  # classes inside functions stay part of the function
                    definition = make(child, name, "class", None)
                    body = _body(child) or child
                    if child.type == "type_spec":
                        body = child.child_by_field_name("type") or child
                    definition.calls = []
                    visit(body, definition)
                    definition.calls = [c for m in definition.children for c in m.calls]
                    out.append(definition)
                elif owner is not None and owner.kind == "function":
                    continue  # nested functions are part of their parent
                else:
                    receiver = _receiver(child) if owner is None else None
                    if receiver:  # go `func (s *Server) Run()`, c++ `int Svc::helper()`
                        definition = make(child, name, "method", receiver)
                        out.append(definition)
                    elif owner is not None and owner.kind == "class":
                        definition = make(child, name, "method", owner.name)
                        owner.children.append(definition)
                    else:
                        definition = make(child, name, "function", None)
                        out.append(definition)
                continue
            if owner is None and constants(child):
                continue
            # Not a definition: look inside (export wrappers, namespaces, class bodies, declarations),
            # but never inside an anonymous function: `test('...', () => { const helper = ... })`
            # is test code, and its local helpers are not top-level definitions.
            if child.type in _LAMBDA_TYPES or child.type in _OPAQUE_TYPES:
                continue
            if owner is None or owner.kind == "class":
                visit(child, owner)

    visit(tree.root_node, None)
    out.sort(key=lambda d: (d.start_line, -d.end_line))
    # Drop definitions nested inside another top-level one (e.g. C++ method bodies declared twice).
    result: list[Definition] = []
    for d in out:
        if result and result[-1].start_line <= d.start_line and d.end_line <= result[-1].end_line:
            continue
        result.append(d)
    return result


# ---------------------------------------------------------------------------


def outline(path: str, language: str, content: str) -> list[Definition] | None:
    """Top-level definitions of a file (classes carry their methods), or None if it can't be parsed."""
    if language == "python" or path.endswith((".py", ".pyi")):
        defs = _python_outline(content)
    else:
        lang = tree_sitter_language(path)
        if lang is None:
            return None
        defs = _tree_sitter_outline(content, lang)
    if defs is not None and is_secondary_path(path):
        # Top-level values in tests, docs and examples are fixtures, not definitions anyone looks
        # for; as separate tiny chunks they'd crowd out real code in keyword search.
        defs = [d for d in defs if d.kind != "constant"]
    return defs


def prefetch(languages: list[str] | None = None) -> int:
    """Download grammars ahead of time so indexing works offline. Returns how many are available."""
    import tree_sitter_language_pack as pack

    names = languages or COMMON_LANGUAGES
    pack.download(names)
    return sum(1 for name in names if _parser(name) is not None)


if __name__ == "__main__":
    import sys

    if "--prefetch" in sys.argv:
        extra = [a for a in sys.argv[1:] if not a.startswith("--")]
        count = prefetch(extra or None)
        print(f"{count} tree-sitter grammars ready")
    else:
        print("usage: python -m app.services.syntax --prefetch [language ...]")
