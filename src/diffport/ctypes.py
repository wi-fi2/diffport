"""The C++ types diffport supports, their Rust counterparts, and how values travel between them.

Values cross the process boundary as whitespace-separated tokens: a scalar is one token, an array,
vector or string is its length followed by its elements (a string's elements are byte values).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# C++ base type -> (Rust type, kind). Sizes are those of LP64 (macOS arm64, Linux x86-64).
SCALARS: dict[str, tuple[str, str]] = {
    "int": ("i32", "int"),
    "short": ("i16", "int"),
    "long": ("i64", "int"),
    "long long": ("i64", "int"),
    "unsigned int": ("u32", "int"),
    "unsigned short": ("u16", "int"),
    "unsigned long": ("u64", "int"),
    "unsigned long long": ("u64", "int"),
    "char": ("u8", "char"),
    "bool": ("bool", "bool"),
    "float": ("f32", "float"),
    "double": ("f64", "float"),
}

INT_RANGES = {
    "i16": (-(2**15), 2**15 - 1), "i32": (-(2**31), 2**31 - 1), "i64": (-(2**63), 2**63 - 1),
    "u16": (0, 2**16 - 1), "u32": (0, 2**32 - 1), "u64": (0, 2**64 - 1), "u8": (0, 255),
}

_ALIASES = {
    "long int": "long", "long long int": "long long", "short int": "short", "unsigned": "unsigned int",
    "unsigned long int": "unsigned long", "unsigned long long int": "unsigned long long",
    "unsigned short int": "unsigned short", "signed": "int", "signed int": "int", "size_t": "unsigned long",
}


class Unsupported(ValueError):
    """A type outside what diffport translates and tests."""


@dataclass(frozen=True)
class CType:
    kind: str  # scalar | array | vector | string
    base: str  # scalar base name; "char" for string
    ref: str = "value"  # value | ref | cref  (how a vector or string is passed)

    @property
    def rust_base(self) -> str:
        return SCALARS[self.base][0]

    @property
    def value_kind(self) -> str:
        return SCALARS[self.base][1]

    @property
    def observable(self) -> bool:
        """True when the caller can see the callee's writes to this argument."""
        return self.kind == "array" or (self.kind in ("vector", "string") and self.ref == "ref")

    def rust_param(self) -> str:
        t = self.rust_base
        if self.kind == "scalar":
            return t
        if self.kind == "array":
            return f"&mut [{t}]"
        if self.kind == "vector":
            return {"value": f"Vec<{t}>", "ref": f"&mut Vec<{t}>", "cref": f"&[{t}]"}[self.ref]
        return {"value": "String", "ref": "&mut String", "cref": "&str"}[self.ref]

    def rust_return(self) -> str:
        if self.kind == "scalar":
            return self.rust_base
        if self.kind == "string" and self.ref == "value":
            return "String"
        raise Unsupported(f"return type {self}")


def _norm_base(s: str) -> str:
    s = " ".join(s.split())
    s = _ALIASES.get(s, s)
    if s not in SCALARS:
        raise Unsupported(f"type '{s}'")
    return s


def parse_ctype(qual: str) -> CType:
    """Parse a clang qualType such as 'int *', 'const vector<int> &', 'string', 'unsigned int'."""
    q = re.sub(r"\b(std|__1|__cxx11)::", "", qual).strip()
    const = bool(re.search(r"\bconst\b", q))
    q = re.sub(r"\bconst\b", "", q).strip()
    if re.search(r"<[^>]*<", q):
        raise Unsupported(f"nested container '{qual}'")
    ref = "value"
    if q.endswith("&&"):
        raise Unsupported(f"rvalue reference '{qual}'")
    if q.endswith("&"):
        q, ref = q[:-1].strip(), ("cref" if const else "ref")
    if q in ("string", "basic_string<char>", "basic_string<char, char_traits<char>, allocator<char>>"):
        return CType("string", "char", ref)
    m = re.fullmatch(r"vector<\s*([^<>]+?)\s*(?:,\s*allocator<.*>)?>", q)
    if m:
        return CType("vector", _norm_base(m.group(1)), ref)
    m = re.fullmatch(r"(.+?)\s*(\*|\[\d*\])", q)
    if m:
        if ref != "value":
            raise Unsupported(f"reference to pointer '{qual}'")
        return CType("array", _norm_base(m.group(1)))
    if ref != "value":
        raise Unsupported(f"scalar passed by reference '{qual}'")
    return CType("scalar", _norm_base(q))


# ---- values ---------------------------------------------------------------------------------

def encode(t: CType, v) -> list[str]:
    """Tokens for one argument value. Strings and chars are Python str; arrays are lists."""
    if t.kind == "scalar":
        return [_scalar_token(t.value_kind, v)]
    if t.kind == "string":
        data = v.encode("latin-1")
        return [str(len(data)), *map(str, data)]
    return [str(len(v)), *(_scalar_token(t.value_kind, x) for x in v)]


def _scalar_token(kind: str, v) -> str:
    if kind == "char":
        return str(ord(v) if isinstance(v, str) else int(v))
    if kind == "bool":
        return "1" if v else "0"
    if kind == "float":
        return repr(float(v))
    return str(int(v))


def decode(schema: list[CType], tokens: list[str]) -> list:
    """Parse a harness output line back into values, following `schema`. Raises ValueError."""
    out, i = [], 0
    for t in schema:
        if t.kind == "scalar":
            out.append(_parse_scalar(t.value_kind, tokens[i]))
            i += 1
        else:
            n = int(tokens[i])
            items = tokens[i + 1:i + 1 + n]
            if len(items) != n:
                raise ValueError("truncated output")
            kind = "int" if t.kind == "string" else t.value_kind
            out.append([_parse_scalar(kind, x) for x in items])
            i += 1 + n
    if i != len(tokens):
        raise ValueError(f"{len(tokens) - i} unexpected trailing tokens")
    return out


def _parse_scalar(kind: str, tok: str):
    if kind == "float":
        return float(tok)
    if kind == "bool":
        if tok not in ("0", "1"):
            raise ValueError(f"bad bool {tok!r}")
        return tok == "1"
    return int(tok)


def same(a, b, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    """Equality for decoded values: exact for integers, NaN equals NaN, floats within a tolerance."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rel_tol, abs_tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b
