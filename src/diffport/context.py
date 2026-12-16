"""Static context for a translation, read from clang's typed AST of the source function.

TransCoder-test functions are self-contained: none calls a helper or uses a type defined in the
same file. What a translator lacks is therefore not other code but the semantics the C++ text
leaves implicit and Rust makes explicit:

- the width and signedness of every variable (`long` is 64-bit here, `unsigned` wraps);
- implicit conversions (int -> double, char -> int, int * int widened only after the multiply);
- the resolved signature of every library call (`abs(int)`, `pow(double, double)`, `sqrt(int)`
  converting to double), with a hand-written note for common ones (LIB_NOTES below: these are
  curated, not read from the AST, and `strip_library_notes` removes them for the clang_facts arm);
- macro constants with their values (INT_MAX = 2147483647);
- arithmetic on unsigned and size_t values, which wraps in C++ and panics in checked Rust.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ctypes import SCALARS, Unsupported, parse_ctype
from .toolchain import ast_dump

# Hand-written notes on common library calls, appended to the resolved signature clang reports.
LIB_NOTES = {
    "abs": "integer absolute value", "fabs": "float absolute value",
    "pow": "takes and returns double; casting the result back to an integer truncates",
    "sqrt": "returns double (float for a float argument)", "cbrt": "returns double",
    "floor": "returns a floating value", "ceil": "returns a floating value", "round": "rounds half away from zero",
    "log": "natural log, returns double", "log2": "returns double", "log10": "returns double", "exp": "returns double",
    "max": "returns the larger; both arguments have one type", "min": "returns the smaller; both arguments have one type",
    "swap": "swaps in place", "sort": "sorts the range ascending in place (unstable)", "reverse": "reverses in place",
    "__builtin_popcount": "number of set bits of an unsigned int (u32::count_ones)",
    "__builtin_popcountll": "number of set bits of a 64-bit value",
    "strlen": "bytes before the first NUL", "toupper": "ASCII upper case, returns int", "tolower": "ASCII lower case, returns int",
    "isdigit": "ASCII digit test, returns int (non-zero for true)", "isalpha": "ASCII letter test, returns int",
    "isupper": "returns int", "islower": "returns int", "isspace": "returns int",
    "memset": "fills bytes: memset(a, 0, ...) zeroes; memset(a, -1, ...) sets every int to -1",
    "accumulate": "sum with the type of the initial value", "gcd": "greatest common divisor",
    "__gcd": "greatest common divisor; sign follows the C++ implementation for negative arguments",
}

CASTS = {"IntegralCast", "IntegralToFloating", "FloatingToIntegral", "FloatingCast", "IntegralToBoolean",
         "FloatingToBoolean"}


@dataclass
class Facts:
    variables: dict[str, str] = field(default_factory=dict)  # name -> "C++ type -> Rust type"
    conversions: list[str] = field(default_factory=list)
    calls: dict[str, str] = field(default_factory=dict)  # callee -> resolved type
    constants: dict[str, str] = field(default_factory=dict)  # macro -> value
    wrapping: list[tuple[str, str]] = field(default_factory=list)  # (unsigned arithmetic snippet, its type)
    recursive: bool = False

    def render(self, notes: bool = True) -> str:
        out = []
        if self.variables:
            out.append("Variable types (C++ -> Rust, LP64: int 32-bit, long and long long 64-bit):")
            out += [f"- `{n}`: {t}" for n, t in self.variables.items()]
        if self.conversions:
            out.append("Implicit conversions C++ performs here (Rust needs an explicit `as`):")
            out += [f"- {c}" for c in self.conversions]
        if self.calls:
            out.append("Library calls, with the overload clang resolved:")
            for name, typ in self.calls.items():
                note = LIB_NOTES.get(name.split("::")[-1]) if notes else None
                out.append(f"- `{name}`: `{typ}`" + (f" - {note}" if note else ""))
        if self.constants:
            out.append("Macro constants:")
            out += [f"- `{k}` = {v}" for k, v in self.constants.items()]
        if self.wrapping:
            out.append("Unsigned arithmetic (wraps modulo 2^N in C++; use wrapping_* in Rust where it can wrap):")
            out += [f"- `{w}` ({q})" for w, q in self.wrapping]
        if self.recursive:
            out.append("The function is recursive.")
        return "\n".join(out)


def _loc(r: dict, side: str) -> dict:
    p = r.get(side, {})
    return p.get("expansionLoc", p)


def _qt(t: dict) -> str:
    """The type as written, or its desugared form for library typedefs such as value_type."""
    q = t.get("qualType", "?")
    d = t.get("desugaredQualType")
    if d and q.split("::")[-1] in ("value_type", "size_type", "reference", "const_reference"):
        d = d.replace("std::", "").replace("__1::", "")
        return {"unsigned long": "size_t (unsigned long)", "basic_string<char>": "string"}.get(d, d)
    return q


def _snippet(text: str, node: dict, limit: int = 60) -> str:
    r = node.get("range", {})
    b, e = _loc(r, "begin"), _loc(r, "end")
    if "offset" not in b or "offset" not in e:
        return ""
    s = " ".join(text[b["offset"]:e["offset"] + e.get("tokLen", 0)].split())
    return s if len(s) <= limit else s[:limit - 3] + "..."


def _rust_of(qual: str) -> str | None:
    try:
        t = parse_ctype(qual)
    except Unsupported:
        return None
    try:
        return t.rust_param() if t.kind != "scalar" else SCALARS[t.base][0]
    except KeyError:
        return None


def _arith(qual: str) -> str | None:
    q = qual.replace("const ", "").strip()
    try:
        t = parse_ctype(q)
    except Unsupported:
        return "size_t" if q.startswith("size_t") or q in ("size_type",) else None
    return t.base if t.kind == "scalar" else None


def extract(source: str) -> Facts:
    node, text = ast_dump(source)
    facts = Facts()
    seen_conv = set()

    def walk(n: dict):
        k = n.get("kind")
        if k in ("ParmVarDecl", "VarDecl") and n.get("name"):
            q = n["type"]["qualType"]
            r = _rust_of(q)
            if r:
                facts.variables.setdefault(n["name"], f"`{q}` -> `{r}`")
        elif k == "ImplicitCastExpr" and n.get("castKind") in CASTS:
            child = (n.get("inner") or [{}])[0]
            if child.get("kind") not in ("IntegerLiteral", "FloatingLiteral", "CharacterLiteral"):
                src, dst = _qt(child.get("type", {})), _qt(n["type"])
                if _arith(src) != _arith(dst):
                    s = _snippet(text, child)
                    item = f"`{s}`: {src} -> {dst}"
                    if s and item not in seen_conv and len(facts.conversions) < 12:
                        seen_conv.add(item)
                        facts.conversions.append(item)
        elif k == "DeclRefExpr":
            ref = n.get("referencedDecl", {})
            if ref.get("kind") in ("FunctionDecl", "CXXMethodDecl"):
                name = ref.get("name", "")
                if name == "f_gold":
                    facts.recursive = True
                elif not name.startswith("operator") and len(facts.calls) < 12:
                    facts.calls.setdefault(name, ref.get("type", {}).get("qualType", n.get("type", {}).get("qualType", "")))
        elif k == "IntegerLiteral":
            b = n.get("range", {}).get("begin", {})
            if "expansionLoc" in b:
                exp = b["expansionLoc"]
                name = text[exp["offset"]:exp["offset"] + exp.get("tokLen", 0)]
                if name.isidentifier():
                    facts.constants.setdefault(name, n.get("value", "?"))
        elif k in ("BinaryOperator", "CompoundAssignOperator", "UnaryOperator") and n.get("opcode") in (
                "+", "-", "*", "<<", "+=", "-=", "*=", "<<=", "++", "--"):
            q = _qt(n.get("computationResultType") or n.get("type", {}))
            base = _arith(q)
            if base and (base.startswith("unsigned") or base == "size_t") and len(facts.wrapping) < 8:
                s = _snippet(text, n)
                if s and (s, q) not in facts.wrapping:
                    facts.wrapping.append((s, q))
        for c in n.get("inner", []):
            walk(c)

    walk(node)
    return facts


def context_for(source: str) -> str:
    return extract(source).render()


def strip_library_notes(context: str) -> str:
    """The context without the hand-written LIB_NOTES: what clang's AST says, and nothing curated.

    Works on the rendered text, so a replay from committed pools needs neither clang nor the dataset.
    """
    suffixes = tuple(f" - {note}" for note in LIB_NOTES.values())
    out = []
    for line in context.splitlines():
        if line.startswith("- `") and line.endswith(suffixes):
            line = line[:line.rindex(" - ")]
        out.append(line)
    return "\n".join(out)
