"""Drivers that call f_gold on inputs read from stdin, in C++ (the oracle) and in Rust (the port).

Both read one input per line and print one line per input: `#dp# ok` and the output tokens (the
return value, then each argument the caller can observe), or `#dp# panic` when the Rust port
panicked. The marker lets the runner skip whatever the function itself prints. A C++
input that trips a sanitizer kills the process; the runner notices and restarts after that input.
Both run f_gold on a thread with a 512 MiB stack so that deep but finite recursion is not a crash.
"""

from __future__ import annotations

import re

from .ctypes import CType
from .dataset import Case
from .toolchain import PRELUDE

# ---- C++ --------------------------------------------------------------------------------------

_CPP_HEAD = r"""
// ---- diffport harness ----
static std::string dp_tok() { char b[512]; if (scanf("%511s", b) != 1) exit(0); return b; }
static long long dp_i() { return std::stoll(dp_tok()); }
static unsigned long long dp_u() { return std::stoull(dp_tok()); }
static void dp_pd(double v) { printf(" %.17g", v); }
"""


def _cpp_scalar_read(t: CType) -> str:
    b = t.base
    if t.value_kind == "float":
        return "std::strtof(dp_tok().c_str(), nullptr)" if b == "float" else "std::strtod(dp_tok().c_str(), nullptr)"
    if t.value_kind == "bool":
        return "(dp_i() != 0)"
    if b.startswith("unsigned"):
        return f"({b})dp_u()"
    return f"({b})dp_i()"


def _cpp_print(t: CType, expr: str, count: str | None = None) -> str:
    """Statements printing `expr` (for arrays, its first `count` elements)."""
    def scalar(e: str, base: str) -> str:
        kind = CType("scalar", base).value_kind
        if kind == "float":
            return f"dp_pd((double)({e}));"
        if kind == "bool":
            return f'printf(" %d", ({e}) ? 1 : 0);'
        if kind == "char":
            return f'printf(" %d", (int)(unsigned char)({e}));'
        if base.startswith("unsigned"):
            return f'printf(" %llu", (unsigned long long)({e}));'
        return f'printf(" %lld", (long long)({e}));'

    if t.kind == "scalar":
        return scalar(expr, t.base)
    n = count or f"(long long){expr}.size()"
    return (f'{{ long long dp_n = {n}; printf(" %lld", dp_n); '
            f'for (long long dp_k = 0; dp_k < dp_n; ++dp_k) {{ {scalar(f"{expr}[dp_k]", t.base)} }} }}')


def cpp_program(case: Case) -> str:
    reads, args, prints = [], [], []
    for i, (_, t) in enumerate(case.params):
        v = f"a{i}"
        if t.kind == "scalar":
            reads.append(f"{t.base} {v} = {_cpp_scalar_read(t)};")
            args.append(v)
            continue
        elem = CType("scalar", t.base)
        ctype = "std::string" if t.kind == "string" else f"std::vector<{t.base}>"
        push = f"{v}.push_back(({t.base}){_cpp_scalar_read(elem)});" if t.kind != "string" else f"{v}.push_back((char)dp_i());"
        reads.append(f"{ctype} {v}; {{ long long n = dp_i(); for (long long k = 0; k < n; ++k) {push} }}")
        if t.kind == "array":
            reads.append(f"long long {v}_n = (long long){v}.size();")
            if t.base == "char":  # a char* from the dataset was a std::string's buffer: NUL-terminated
                reads.append(f"{v}.push_back(0);")
            args.append(f"{v}.data()")
        else:
            args.append(v)
        if t.observable:
            prints.append(_cpp_print(t, v, f"{v}_n" if t.kind == "array" else None))
    call = f"f_gold({', '.join(args)})"
    if case.ret:
        body = f"auto dp_r = {call};\n    printf(\"#dp# ok\"); {_cpp_print(case.ret, 'dp_r')}"
    else:
        body = f"{call};\n    printf(\"#dp# ok\");"
    return (PRELUDE + case.source + _CPP_HEAD +
            "static void* dp_loop(void*) {\n  for (;;) {\n    " + "\n    ".join(reads) + "\n    " + body +
            "\n    " + "\n    ".join(prints) + '\n    printf("\\n"); fflush(stdout);\n  }\n  return nullptr;\n}\n'
            "int main() {\n  pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 512u << 20);\n"
            "  pthread_t th; pthread_create(&th, &at, dp_loop, nullptr); pthread_join(th, nullptr);\n  return 0;\n}\n")


# ---- Rust -------------------------------------------------------------------------------------

def _rs_read(t: CType) -> str:
    if t.kind == "scalar":
        if t.value_kind == "bool":
            return 'it.next().unwrap() == "1"'
        return f"it.next().unwrap().parse::<{t.rust_base}>().unwrap()"
    if t.kind == "string":
        return ("String::from_utf8((0..it.next().unwrap().parse::<usize>().unwrap())"
                ".map(|_| it.next().unwrap().parse::<u8>().unwrap()).collect()).unwrap()")
    elem = _rs_read(CType("scalar", t.base))
    return f"(0..it.next().unwrap().parse::<usize>().unwrap()).map(|_| {elem}).collect::<Vec<{t.rust_base}>>()"


def _rs_print(t: CType, expr: str) -> str:
    def scalar(e: str) -> str:
        k = t.value_kind
        if k == "float":
            return f'dp_s.push_str(&format!(" {{:?}}", ({e}) as f64));'
        if k == "bool":
            return f'dp_s.push_str(&format!(" {{}}", ({e}) as u8));'
        return f'dp_s.push_str(&format!(" {{}}", {e}));'

    if t.kind == "scalar":
        return scalar(expr)
    seq = f"{expr}.as_bytes()" if t.kind == "string" else expr
    return f'dp_s.push_str(&format!(" {{}}", {seq}.len())); for dp_x in {seq}.iter() {{ {scalar("*dp_x")} }}'


def rust_program(case: Case, code: str) -> str:
    reads, args, prints = [], [], []
    for i, (_, t) in enumerate(case.params):
        v = f"a{i}"
        reads.append(f"let mut {v} = {_rs_read(t)};")
        if t.kind == "scalar":
            args.append(v)
        elif t.kind == "array":
            args.append(f"&mut {v}[..]")
        elif t.kind == "vector":
            args.append({"value": f"{v}.clone()", "ref": f"&mut {v}", "cref": f"&{v}[..]"}[t.ref])
        else:
            args.append({"value": f"{v}.clone()", "ref": f"&mut {v}", "cref": f"{v}.as_str()"}[t.ref])
        if t.observable:
            prints.append(_rs_print(t, v))
    call = f"super::f_gold({', '.join(args)})"
    ret_print = _rs_print(case.ret, "dp_r") if case.ret else "let _ = dp_r;"
    return (strip_main(code).rstrip() + "\n\n// ---- diffport harness ----\n"
            "#[allow(unused_mut, clippy::all)]\nmod dp_harness {\n"
            "    use std::io::{BufRead, Write};\n"
            "    static DP_MSG: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());\n"
            "    pub fn run() {\n"
            "        std::panic::set_hook(Box::new(|info| *DP_MSG.lock().unwrap() = info.to_string().replace('\\n', \" \")));\n"
            "        let stdin = std::io::stdin();\n        let mut out = std::io::stdout().lock();\n"
            "        for line in stdin.lock().lines() {\n"
            "            let line = line.unwrap();\n            let mut it = line.split_whitespace();\n"
            "            " + "\n            ".join(reads) + "\n"
            f"            let dp_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {call}));\n"
            "            match dp_res {\n"
            "                Ok(dp_r) => {\n                    let mut dp_s = String::from(\"#dp# ok\");\n"
            f"                    {ret_print}\n                    " + "\n                    ".join(prints) + "\n"
            "                    writeln!(out, \"{}\", dp_s).unwrap();\n                }\n"
            "                Err(_) => writeln!(out, \"#dp# panic {}\", DP_MSG.lock().unwrap()).unwrap(),\n            }\n"
            "            out.flush().unwrap();\n        }\n    }\n}\n\n"
            "fn main() {\n    std::thread::Builder::new().stack_size(512 << 20).spawn(dp_harness::run)"
            ".unwrap().join().unwrap();\n}\n")


def strip_main(code: str) -> str:
    """Remove any `fn main` the model wrote; the harness supplies its own."""
    m = re.search(r"^\s*(pub\s+)?fn\s+main\s*\(\s*\)[^{]*\{", code, re.M)
    if not m:
        return code
    depth, i = 0, m.end() - 1
    while i < len(code):
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        i += 1
        if depth == 0:
            return code[:m.start()] + code[i:]
    return code[:m.start()]
