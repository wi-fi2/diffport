"""TransCoder-test C++ evaluation programs: the gold function, its signature and its own test inputs.

Each file in facebookresearch/CodeGen `data/transcoder_evaluation_gfg/cpp` holds one `f_gold`, a
`//TOFILL` slot for a translation, and a `main` that calls both on ten inputs.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .ctypes import CType, Unsupported, parse_ctype
from .toolchain import ast_dump

CODEGEN_REPO = "https://github.com/facebookresearch/CodeGen.git"
CODEGEN_COMMIT = "e3e8855c4abbd7d19c8fec36b49d7e7fe7479dbf"
CPP_DIR = "data/transcoder_evaluation_gfg/cpp"


@dataclass
class Case:
    name: str
    source: str  # the C++ between `using namespace std;` and `//TOFILL`
    params: list[tuple[str, CType]]
    ret: CType | None  # None for void
    tests: list[list] = field(default_factory=list)  # the dataset's inputs: one value per parameter
    context: str = ""  # static facts given to the +context arms, stored so a replay needs no clang

    @property
    def observable(self) -> list[int]:
        return [i for i, (_, t) in enumerate(self.params) if t.observable]

    def output_schema(self) -> list[CType]:
        """What one call produces: the return value, then every argument the caller can observe."""
        head = [self.ret] if self.ret else []
        return head + [self.params[i][1] for i in self.observable]

    def rust_signature(self) -> str:
        args = ", ".join(f"{n}: {t.rust_param()}" for n, t in self.params)
        ret = f" -> {self.ret.rust_return()}" if self.ret else ""
        return f"fn f_gold({args}){ret}"

    def to_json(self) -> dict:
        return {"name": self.name, "source": self.source, "ret": _t(self.ret),
                "params": [[n, _t(t)] for n, t in self.params], "tests": self.tests,
                **({"context": self.context} if self.context else {})}

    @classmethod
    def from_json(cls, d: dict) -> Case:
        return cls(d["name"], d["source"], [(n, CType(*t)) for n, t in d["params"]],
                   CType(*d["ret"]) if d["ret"] else None, d["tests"], d.get("context", ""))


def _t(t: CType | None):
    return [t.kind, t.base, t.ref] if t else None


def fetch(dest: Path) -> Path:
    """Sparse-clone the pinned CodeGen commit; returns the directory of C++ evaluation files."""
    cpp = dest / CPP_DIR
    if cpp.exists():
        return cpp
    dest.parent.mkdir(parents=True, exist_ok=True)
    run = lambda *a, **k: subprocess.run(a, check=True, capture_output=True, **k)
    run("git", "clone", "--filter=blob:none", "--no-checkout", "--sparse", CODEGEN_REPO, str(dest))
    run("git", "-C", str(dest), "sparse-checkout", "set", CPP_DIR)
    run("git", "-C", str(dest), "checkout", CODEGEN_COMMIT)
    return cpp


def source_key(source: str) -> str:
    """The gold source with comments and whitespace removed: equal keys mean the same function.

    TransCoder-test has files whose f_gold is identical (TAIL_RECURSION and C_PROGRAM_FACTORIAL_NUMBER,
    say); a sample counts each such function once.
    """
    no_comments = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    return " ".join(no_comments.split())


def split_file(text: str) -> tuple[str, str]:
    """(gold source, main) from an evaluation file."""
    m = re.search(r"using namespace std;\n(.*?)//TOFILL(.*)", text, re.S)
    if not m:
        raise Unsupported("file layout not recognised")
    return m.group(1).strip() + "\n", m.group(2)


def signature(source: str) -> tuple[list[tuple[str, CType]], CType | None]:
    """Parameter names and types and the return type of f_gold, read from clang's AST."""
    node, _ = ast_dump(source)
    params = [(p.get("name") or f"p{i}", parse_ctype(p["type"]["qualType"]))
              for i, p in enumerate(c for c in node.get("inner", []) if c["kind"] == "ParmVarDecl")]
    ret_q = node["type"]["qualType"].split("(", 1)[0].strip()
    ret = None if ret_q == "void" else parse_ctype(ret_q)
    if ret and ret.kind not in ("scalar", "string"):
        raise Unsupported(f"return type {ret_q}")
    return params, ret


def parse_tests(main: str, n_params: int) -> list[list]:
    """The dataset's own inputs, in f_gold parameter order."""
    decls = {k: parse_init(v) for k, v in _decls(main)}
    args = _split_args(_call_args(main, "f_gold"))
    if len(args) != n_params:
        raise Unsupported("call arity differs from signature")
    sources = []
    for a in args:
        m = re.fullmatch(r"&?\s*param(\d+)\[i\](?:\.front\(\))?", a.strip())
        if not m or int(m.group(1)) not in decls:
            raise Unsupported(f"argument form {a.strip()!r}")
        sources.append(int(m.group(1)))
    n = len(decls[sources[0]])
    if any(len(decls[k]) != n for k in sources):
        raise Unsupported("parameter lists differ in length")
    return [[decls[k][i] for k in sources] for i in range(n)]


def _decls(main: str):
    """(k, initializer text) for each `vector<...> paramK {...};`, initializers may span lines."""
    for m in re.finditer(r"^\s*vector<[^;]*?>\s+param(\d+)\s*(?=\{)", main, re.M):
        depth, i, quote = 0, m.end(), None
        for j in range(m.end(), len(main)):
            ch = main[j]
            if quote:
                if ch == quote and main[j - 1] != "\\":
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield int(m.group(1)), main[i:j + 1]
                    break


def _call_args(text: str, fn: str) -> str:
    start = text.find(fn + "(")
    if start < 0:
        raise Unsupported(f"no {fn} call in main")
    i = start + len(fn)
    depth = 0
    for j in range(i, len(text)):
        depth += {"(": 1, ")": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j]
    raise Unsupported("unbalanced call")


def _split_args(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur] if cur.strip() else out


_TOKEN = re.compile(r"""\s*(?:(?P<brace>[{}])|(?P<comma>,)|(?P<str>"(?:\\.|[^"\\])*")|(?P<chr>'(?:\\.|[^'\\])')
                    |(?P<num>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fFlLuU]*)|(?P<word>true|false))""", re.X)
_ESC = {"n": "\n", "t": "\t", "0": "\0", "\\": "\\", "'": "'", '"': '"', "r": "\r"}


def parse_init(text: str):
    """Parse a C++ brace initializer of numbers, strings and chars into nested Python lists."""
    pos, stack, cur = 0, [], None
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise Unsupported(f"initializer token at {text[pos:pos + 20]!r}")
        pos = m.end()
        if m.group("brace") == "{":
            stack.append([])
        elif m.group("brace") == "}":
            cur = stack.pop()
            if stack:
                stack[-1].append(cur)
        elif m.group("comma"):
            continue
        elif m.group("str"):
            stack[-1].append(_unescape(m.group("str")[1:-1]))
        elif m.group("chr"):
            stack[-1].append(_unescape(m.group("chr")[1:-1]))
        elif m.group("word"):
            stack[-1].append(m.group("word") == "true")
        else:
            num = m.group("num").rstrip("fFlLuU")
            stack[-1].append(float(num) if re.search(r"[.eE]", num) else int(num))
    return cur


def _unescape(s: str) -> str:
    return re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(1)), s)


def load_case(path: Path) -> Case:
    """Parse one evaluation file. Raises Unsupported with the reason when it is out of scope."""
    gold, main = split_file(path.read_text())
    params, ret = signature(gold)
    if ret is None and not any(t.observable for _, t in params):
        raise Unsupported("void function with no observable argument")
    tests = parse_tests(main, len(params))
    if not tests:
        raise Unsupported("no dataset inputs")
    tests = [_coerce(params, row) for row in tests]
    return Case(path.stem, gold, params, ret, tests)


def _coerce(params, row):
    out = []
    for (_, t), v in zip(params, row):
        if t.kind == "scalar":
            if t.value_kind == "float":
                v = float(v)
            elif t.value_kind == "char" and not isinstance(v, str):
                v = chr(int(v))
            elif t.value_kind == "bool":
                v = bool(v)
            elif t.value_kind == "int" and not isinstance(v, int):
                raise Unsupported(f"non-integer test value {v!r}")
        elif t.kind == "string":
            if not isinstance(v, str):
                raise Unsupported("string parameter given a non-string")
        else:
            if isinstance(v, str):
                v = list(v)  # a std::string passed as char*
            if not isinstance(v, list) or any(isinstance(x, list) for x in v):
                raise Unsupported("array parameter given a non-flat value")
            if t.value_kind == "float":
                v = [float(x) for x in v]
            elif t.value_kind == "int" and any(not isinstance(x, int) or isinstance(x, bool) for x in v):
                raise Unsupported("integer array with non-integer values")
        out.append(v)
    return out
