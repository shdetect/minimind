"""Deterministic verifiable rewards (RLVR) for Math and sandboxed Python Code."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import math
import operator
import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence

try:
    import sympy as _sympy
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    _SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
except Exception:  # pragma: no cover
    _sympy = None
    _SYMPY_TRANSFORMS = None


def extract_thinking_and_answer(response: str, prompt: str = "") -> tuple[str, str, bool]:
    """Split optional ``<think>...</think>`` reasoning from final answer and check tag hygiene."""
    text = response or ""
    prompt_opened_think = "<think>" in prompt and "</think>" not in prompt.rsplit("<think>", 1)[-1]
    if prompt_opened_think:
        if "</think>" in text:
            thinking, answer = text.split("</think>", 1)
            answer = answer.strip()
            format_ok = (text.count("</think>") == 1) and ("<think>" not in text) and bool(answer)
            return thinking.strip(), answer, format_ok
        # Never closed </think>: treat whole completion as unclosed thought with no final answer.
        return text.strip(), "", False

    if "</think>" in text:
        thinking, answer = text.split("</think>", 1)
        has_open = "<think>" in thinking
        if has_open:
            thinking = thinking.split("<think>", 1)[1]
        answer = answer.strip()
        format_ok = (
            text.count("</think>") == 1
            and text.count("<think>") <= 1
            and ("<think>" not in answer)
            and bool(answer)
        )
        return thinking.strip(), answer, format_ok

    answer = text.strip()
    format_ok = ("<think>" not in text) and bool(answer)
    return "", answer, format_ok


def extract_boxed(text: str) -> str | None:
    """Return the contents of the last balanced ``\\boxed{...}`` or ``\\fbox{...}`` block."""
    last = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        idx = m.end()
        depth = 1
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth == 0:
            last = text[m.end() : idx - 1].strip()
    return last


def _replace_latex_frac(expr: str) -> str:
    """Convert nested ``\\frac{a}{b}`` / ``\\dfrac{a}{b}`` / ``\\tfrac{a}{b}`` into ``((a)/(b))``."""
    out = expr
    pattern = re.compile(r"\\[dt]?frac\s*\{")
    for _ in range(16):
        m = pattern.search(out)
        if not m:
            break
        def _read_brace(s: str, start: int) -> tuple[str, int] | None:
            depth = 1
            i = start
            while i < len(s) and depth > 0:
                if s[i] == "{":
                    depth += 1
                elif s[i] == "}":
                    depth -= 1
                i += 1
            return (s[start : i - 1], i) if depth == 0 else None

        num = _read_brace(out, m.end())
        if num is None:
            break
        num_s, pos = num
        while pos < len(out) and out[pos].isspace():
            pos += 1
        if pos >= len(out) or out[pos] != "{":
            break
        den = _read_brace(out, pos + 1)
        if den is None:
            break
        den_s, end_pos = den
        out = out[: m.start()] + f"(({num_s})/({den_s}))" + out[end_pos:]
    return out


def _replace_latex_sqrt(expr: str) -> str:
    out = expr
    pattern = re.compile(r"\\sqrt\s*\{")
    for _ in range(16):
        m = pattern.search(out)
        if not m:
            break
        depth = 1
        i = m.end()
        while i < len(out) and depth > 0:
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        inner = out[m.end() : i - 1]
        out = out[: m.start()] + f"sqrt({inner})" + out[i:]
    return out


def normalize_math_expr(expr: str) -> str:
    s = (expr or "").strip()
    if not s:
        return ""
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle)\b", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = _replace_latex_frac(s)
    s = _replace_latex_sqrt(s)
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*")
    s = s.replace("\\div", "/").replace("÷", "/")
    s = s.replace("\\pi", "pi").replace("π", "pi")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("\\%", "%")
    # Remove thousands separators like 1,234,567 while preserving coordinate tuples like (1, 2).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.replace("{", "(").replace("}", ")")
    s = s.strip().rstrip(".,;。，；")
    # Strip leading variable assignment like "x = 42" -> "42"
    if "=" in s and not any(op in s for op in ("==", "!=", "<=", ">=")):
        lhs, rhs = s.rsplit("=", 1)
        if re.fullmatch(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*", lhs):
            s = rhs.strip()
    return re.sub(r"\s+", "", s)


_MATH_CUE_RE = re.compile(
    r"(?:####|(?:final\s+answer|the\s+answer|answer|答案是|答案为|最终答案|结果是|结果为)\s*(?:is|are|=|:|：|为|是)?\s*)"
    r"(\$?[^$\n。；;]+?\$?)(?:\s*(?:[。；;\n]|$))",
    re.IGNORECASE,
)
_LAST_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?")


def extract_math_answer(text: str) -> str | None:
    """Extract the predicted final math answer from the post-thinking answer text."""
    s = (text or "").strip()
    if not s:
        return None
    boxed = extract_boxed(s)
    if boxed:
        return boxed
    cues = list(_MATH_CUE_RE.finditer(s))
    if cues:
        cand = cues[-1].group(1).strip().rstrip(".,;。，；")
        if cand:
            # If the cue contains a trailing numeric expression after prose, prefer the math token.
            nums = _LAST_NUMBER_RE.findall(cand)
            if len(cand) > 40 and nums:
                return nums[-1]
            return cand
    nums = _LAST_NUMBER_RE.findall(s)
    if nums:
        return nums[-1]
    return None


_SAFE_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_numeric(expr: str) -> float | None:
    """Safely evaluate a pure arithmetic expression (no arbitrary code execution)."""
    s = expr.replace("^", "**")
    if s.endswith("%"):
        base = _safe_eval_numeric(s[:-1])
        return None if base is None else base / 100.0
    if len(s) > 120:
        return None
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id == "pi":
            return math.pi
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARY_OPS:
            return float(_SAFE_UNARY_OPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BIN_OPS:
            left, right = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise OverflowError("exponent too large")
            if isinstance(n.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            return float(_SAFE_BIN_OPS[type(n.op)](left, right))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sqrt" and len(n.args) == 1:
            val = _eval(n.args[0])
            if val < 0:
                raise ValueError("negative sqrt")
            return math.sqrt(val)
        raise ValueError("unsupported AST node")

    try:
        val = _eval(node)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _try_fraction(expr: str) -> Fraction | None:
    if len(expr) > 64 or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)", expr):
        return None
    try:
        return Fraction(expr)
    except Exception:
        return None


def math_equal(pred: str | None, truth: str | None, tol: float = 1e-6) -> bool:
    """Compare predicted and ground-truth math answers via normalization, numeric eval, and SymPy."""
    if not pred or not truth:
        return False
    p = normalize_math_expr(pred)
    t = normalize_math_expr(truth)
    if not p or not t:
        return False
    if p.lower() == t.lower():
        return True

    # Exact rational comparison first (e.g. "1/3" == "2/6", "0.5" == "1/2").
    fp, ft = _try_fraction(p), _try_fraction(t)
    if fp is not None and ft is not None:
        return fp == ft

    vp, vt = _safe_eval_numeric(p), _safe_eval_numeric(t)
    if vp is not None and vt is not None:
        if math.isclose(vp, vt, rel_tol=tol, abs_tol=tol):
            return True
        # Match bare percentage against numeric ground truth only when one side has '%' (e.g. 50% == 0.5 handled above).
        return False

    if _sympy is not None and len(p) <= 120 and len(t) <= 120:
        try:
            sp = parse_expr(p.replace("^", "**"), transformations=_SYMPY_TRANSFORMS, evaluate=True)
            st = parse_expr(t.replace("^", "**"), transformations=_SYMPY_TRANSFORMS, evaluate=True)
            diff = _sympy.simplify(sp - st)
            if diff == 0:
                return True
        except Exception:
            pass
    return False


def verify_math_answer(response: str, ground_truth: str, prompt: str = "") -> tuple[float, bool]:
    """Return ``(score in {0.0, 1.0}, format_ok)`` for a math completion."""
    _, answer, format_ok = extract_thinking_and_answer(response, prompt=prompt)
    pred = extract_math_answer(answer)
    # GSM8K ground truth strings sometimes contain full solutions ending in "#### <ans>".
    gt = ground_truth
    if "####" in gt:
        gt = gt.rsplit("####", 1)[-1].strip()
    elif "\\boxed{" in gt:
        gt = extract_boxed(gt) or gt
    correct = math_equal(pred, gt)
    return (1.0 if correct else 0.0), format_ok


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """Extract Python source from the last fenced block, or fall back to raw Python-like text."""
    s = (text or "").strip()
    if not s:
        return ""
    fences = _CODE_FENCE_RE.findall(s)
    if fences:
        return fences[-1].strip()
    if any(tok in s for tok in ("def ", "class ", "import ", "return ", "lambda ", "print(")):
        return s
    return ""


_SANDBOX_RUNNER = r"""
import json, os, sys
try:
    import resource
    cpu = max(1, int(float(os.environ.get("RLVR_CPU_SEC", "3")) + 1))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    # Cap file writes to 1 MB and virtual address space to 1 GB (safe for 64K-page ARM64 Python).
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
code = payload["code"]
tests = payload["tests"]
entry_point = payload.get("entry_point")

ns = {"__name__": "__main__"}
try:
    exec(compile(code, "<candidate>", "exec"), ns, ns)
except BaseException:
    print(json.dumps({"passed": 0, "total": len(tests) if isinstance(tests, list) else 1}))
    sys.exit(0)

if isinstance(tests, list):
    total = max(len(tests), 1)
    passed = 0
    for idx, stmt in enumerate(tests):
        try:
            exec(compile(stmt, f"<test_{idx}>", "exec"), ns, ns)
            passed += 1
        except BaseException:
            pass
    print(json.dumps({"passed": passed, "total": total}))
else:
    passed = 0
    try:
        exec(compile(tests, "<tests>", "exec"), ns, ns)
        if entry_point and callable(ns.get("check")) and entry_point in ns:
            ns["check"](ns[entry_point])
        passed = 1
    except BaseException:
        passed = 0
    print(json.dumps({"passed": passed, "total": 1}))
"""


def verify_code_answer(
    response: str,
    tests: str | Sequence[str],
    entry_point: str | None = None,
    prompt: str = "",
    timeout: float = 3.0,
    partial_credit: bool = False,
) -> tuple[float, bool, bool]:
    """Run candidate Python code against unit tests in an isolated, timeout-guarded subprocess.

    Returns ``(score in [0.0, 1.0], format_ok, timed_out)``.
    """
    _, answer, format_ok = extract_thinking_and_answer(response, prompt=prompt)
    code = extract_python_code(answer)
    if not code:
        return 0.0, format_ok, False
    if isinstance(tests, str):
        test_payload: Any = tests
        if not tests.strip():
            return 0.0, format_ok, False
    else:
        test_payload = [t for t in tests if isinstance(t, str) and t.strip()]
        if not test_payload:
            return 0.0, format_ok, False

    payload = json.dumps({"code": code, "tests": test_payload, "entry_point": entry_point})
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "RLVR_CPU_SEC": str(max(1, int(math.ceil(timeout)))),
    }

    with tempfile.TemporaryDirectory(prefix="rlvr_sandbox_") as tmpdir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _SANDBOX_RUNNER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=tmpdir,
            env=env,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, _ = proc.communicate(payload, timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return 0.0, format_ok, True

    try:
        # Take the last JSON line in case candidate code printed to stdout.
        last_line = [ln for ln in stdout.splitlines() if ln.strip()][-1]
        res = json.loads(last_line)
        passed, total = int(res["passed"]), max(int(res["total"]), 1)
    except Exception:
        return 0.0, format_ok, False

    if partial_credit:
        return passed / total, format_ok, False
    return (1.0 if passed == total else 0.0), format_ok, False


def compute_rlvr_rewards(
    prompts: Sequence[str],
    responses: Sequence[str],
    answers: Sequence[str],
    tests_list: Sequence[Any],
    task_types: Sequence[str],
    num_generations: int,
    entry_points: Sequence[str | None] | None = None,
    *,
    format_reward: float = 0.0,
    code_timeout: float = 3.0,
    code_partial_credit: bool = False,
    max_workers: int = 8,
    rep_penalty_fn: Callable[[str], float] | None = None,
    rep_penalty_coef: float = 0.0,
) -> tuple[list[float], dict[str, float]]:
    """Compute verifiable outcome rewards for ``B * num_generations`` completions in parallel."""
    n_total = len(responses)
    if entry_points is None:
        entry_points = [None] * len(prompts)

    def _eval_one(idx: int) -> tuple[int, str, float, bool, bool]:
        p_idx = idx // num_generations
        prompt = prompts[p_idx]
        resp = responses[idx]
        ttype = (task_types[p_idx] or "math").lower()
        if ttype == "code":
            score, fmt_ok, timed_out = verify_code_answer(
                resp,
                tests_list[p_idx],
                entry_point=entry_points[p_idx],
                prompt=prompt,
                timeout=code_timeout,
                partial_credit=code_partial_credit,
            )
            return idx, "code", score, fmt_ok, timed_out
        score, fmt_ok = verify_math_answer(resp, answers[p_idx], prompt=prompt)
        return idx, "math", score, fmt_ok, False

    has_code = any((t or "").lower() == "code" for t in task_types)
    if has_code and max_workers > 1 and n_total > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, n_total)) as pool:
            results = list(pool.map(_eval_one, range(n_total)))
    else:
        results = [_eval_one(i) for i in range(n_total)]

    rewards = [0.0] * n_total
    math_scores, code_scores, fmt_flags, timeouts = [], [], [], []
    for idx, ttype, score, fmt_ok, timed_out in results:
        r = score + (format_reward if fmt_ok else 0.0)
        if rep_penalty_coef > 0.0 and rep_penalty_fn is not None:
            _, ans_text, _ = extract_thinking_and_answer(responses[idx], prompt=prompts[idx // num_generations])
            r -= rep_penalty_coef * float(rep_penalty_fn(ans_text or responses[idx]))
        rewards[idx] = r
        fmt_flags.append(1.0 if fmt_ok else 0.0)
        if ttype == "code":
            code_scores.append(score)
            timeouts.append(1.0 if timed_out else 0.0)
        else:
            math_scores.append(score)

    all_scores = math_scores + code_scores
    metrics = {
        "acc": sum(all_scores) / max(len(all_scores), 1),
        "math_acc": (sum(math_scores) / len(math_scores)) if math_scores else float("nan"),
        "code_acc": (sum(code_scores) / len(code_scores)) if code_scores else float("nan"),
        "format_ok": sum(fmt_flags) / max(len(fmt_flags), 1),
        "code_timeout_rate": (sum(timeouts) / len(timeouts)) if timeouts else 0.0,
    }
    return rewards, metrics
