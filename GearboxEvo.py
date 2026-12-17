"""
GearboxEvo.py - Gearbox, an evolutionary code synthesizer.

Note: SAFE_BUILTINS keeps the *generated* programs away from input/open/exit, but it
is not a security sandbox. Never feed this code you don't trust (see README).

Requires Python 3.9+ (uses ast.unparse).

Main fixes vs. Cversion.py
  * Token snapping no longer corrupts attribute names / locally bound names.
  * Builtins come from the `builtins` module and execution uses a WHITELIST
    (no input/open/exit/__import__), so snapping can't produce dangerous calls.
  * exec() uses a single namespace, so comprehensions/lambdas see inputs.
  * Blocks keep else/elif/except/finally attached to their `if`/`try`.
  * Candidates are ranked by (all_passed, score) so a solved program is never hidden.
  * Fitness is deterministic (wall-clock time bonus removed), numeric gradient is
    log-scaled, and evaluations are memoized.
  * Windows/multiprocessing fallback no longer times out because of spawn cost.
  * Syntax sanitizer handles comments, unterminated one-line strings, and
    end-of-file indentation repair correctly.
  * Beam is de-duplicated by output signature, fresh random programs are injected
    every generation, a generation cap exists, and results are checked on a held-out set.
  * Setup input parsing no longer mistakes `a == b` for a multi-line block.
  * Reproducible runs via --rng-seed.
  * The model ACTS on the validator hint shown to the user (suggestions[0]): it runs the
    candidate, evaluates its expression grammar on the failing case, and builds a repair
    statement the hint points to (add/subtract/multiply by a matching value, append or
    prepend a missing string piece, trim an extra span, or assign a matching expression).
"""
from __future__ import annotations

import argparse
import ast
import builtins
import copy
import io
import keyword
import math
import multiprocessing
import os
import queue as queue_module
import random
import re
import signal
import string
import textwrap
import threading
import time
import tokenize
from contextlib import redirect_stdout
from difflib import SequenceMatcher, get_close_matches

VALID_CHARS = set(
    string.ascii_letters + string.digits + string.punctuation + " \n\t"
)

# Whitelisted builtins: used both for execution and as the token-snapping vocabulary.
_SAFE_NAMES = (
    "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate",
    "filter", "float", "hex", "int", "isinstance", "len", "list", "map", "max",
    "min", "oct", "ord", "print", "range", "repr", "reversed", "round", "set",
    "sorted", "str", "sum", "tuple", "zip",
)
SAFE_BUILTINS = {name: getattr(builtins, name) for name in _SAFE_NAMES}
VALID_TOKENS = set(keyword.kwlist) | set(SAFE_BUILTINS)

ALLOWED_NUMBER_NEIGHBORS = {
    "+", "-", "*", "/", "//", "%", "**", "@", "&", "|", "^", "~", "<<", ">>",
    "==", "!=", "<", ">", "<=", ">=", "=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", ":=",
    "(", ")", "[", "]", "{", "}", ",", ":", ";",
}

IGNORED_TOKENS = {
    tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT,
}

SPAWN_GRACE = 2.0  # extra seconds allowed for process start-up in the fallback executor
# Generations without a better best before the beam starts over (it's stuck on a hill).
STAGNATION_LIMIT = 40
_COMPOUND_CONTINUATION = re.compile(r"(else|elif|except|finally)\b")


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 + 1e-6 * max(1.0, abs(b))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _try_float(val: str) -> float | None:
    try:
        f = float(val.strip())
    except (ValueError, TypeError, AttributeError):
        return None
    return f if math.isfinite(f) else None


def validate(results: dict, goal: dict, precision: int = 100) -> dict:
    """Score candidate output continuously (deterministic) and generate edit suggestions."""
    raw_res = str(results.get("result", "")).strip()
    raw_goal = str(goal.get("result", "")).strip()

    r_lines = raw_res.split("\n")
    g_lines = raw_goal.split("\n")

    # 1. Granular similarity (character-level + line-level)
    char_matcher = SequenceMatcher(None, raw_res, raw_goal, autojunk=False)
    line_matcher = SequenceMatcher(None, r_lines, g_lines, autojunk=False)
    score = (char_matcher.ratio() * 3.0) + (line_matcher.ratio() * 2.0)

    # 2. Numeric distance gradient (log-scaled so large targets still give signal)
    r_num = _try_float(raw_res)
    g_num = _try_float(raw_goal)
    if r_num is not None and g_num is not None:
        diff = abs(g_num - r_num)
        score += 3.0 / (1.0 + math.log1p(diff))

    # 3. Exact-match bonus (no wall-clock bonus: keeps fitness deterministic)
    opcodes = char_matcher.get_opcodes()
    non_equal_ops = [op for op in opcodes if op[0] != "equal"]

    if raw_res == raw_goal:
        score += 5.0
    elif len(non_equal_ops) <= precision:
        score += 0.5 * (1.0 - (len(non_equal_ops) / max(1, precision)))

    # 4. Actionable edit suggestions
    suggestions = []
    if not raw_res:
        suggestions.append({
            "action": "produce_output",
            "hint": "Output is empty; ensure code prints a value or assigns to `result`.",
        })
    else:
        for tag, i1, i2, j1, j2 in non_equal_ops:
            got_slice = raw_res[i1:i2]
            want_slice = raw_goal[j1:j2]
            if tag == "replace":
                suggestions.append({
                    "action": "replace", "span": (i1, i2),
                    "got": got_slice, "expected": want_slice,
                    "hint": f"Replace {got_slice!r} with {want_slice!r}",
                })
            elif tag == "insert":
                suggestions.append({
                    "action": "insert", "span": (i1, i2),
                    "got": "", "expected": want_slice,
                    "hint": f"Insert {want_slice!r} at index {i1}",
                })
            elif tag == "delete":
                suggestions.append({
                    "action": "delete", "span": (i1, i2),
                    "got": got_slice, "expected": "",
                    "hint": f"Delete {got_slice!r} at index {i1}:{i2}",
                })

    if r_num is not None and g_num is not None and r_num != g_num:
        delta = g_num - r_num
        direction = "increase" if delta > 0 else "decrease"
        suggestions.insert(0, {
            "action": "adjust_number",
            "delta": delta,
            "hint": f"Numeric output is off by {delta:+.4g} ({direction} value).",
        })

    return {
        "score": round(score, 6),
        "exact": raw_res == raw_goal,
        "edits": opcodes,
        "suggestions": suggestions,
    }


# --------------------------------------------------------------------------- #
# Syntax repair
# --------------------------------------------------------------------------- #
def sanitize_syntax_basics(code: str) -> str:
    """Fix tabs, stray backslashes, unclosed quotes, and mismatched (), [], {}."""
    code = code.replace("\t", "    ")

    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    out: list[str] = []
    in_quote = None
    escape = False
    ended_in_comment = False
    i, n = 0, len(code)

    while i < n:
        ch = code[i]

        if in_quote:
            # A plain (non-triple) string cannot span lines: close it at the newline.
            if ch == "\n" and not escape:
                out.append(in_quote)
                in_quote = None
                out.append(ch)
                i += 1
                continue
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch == "#":  # copy comments verbatim; their quotes/brackets don't count
            j = code.find("\n", i)
            j = n if j == -1 else j
            out.append(code[i:j])
            ended_in_comment = j == n
            i = j
            continue

        if ch == "\\":
            if i + 1 < n and code[i + 1] == "\n":
                out.append(ch)
            i += 1
            continue

        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
        elif ch in pairs:
            stack.append(ch)
            out.append(ch)
        elif ch in closers:
            if stack and stack[-1] == closers[ch]:
                stack.pop()
                out.append(ch)
            # else: unmatched closer is dropped
        else:
            out.append(ch)
        i += 1

    if in_quote:
        out.append(in_quote)  # a dangling backslash is simply dropped

    if stack and ended_in_comment:
        out.append("\n")
    while stack:
        out.append(pairs[stack.pop()])

    return "".join(out)


def repair_until_valid(code: str, max_attempts: int = 15) -> str:
    """Iteratively fix indentation or drop broken lines reported by ast.parse()."""
    lines = code.splitlines()

    for _ in range(max_attempts):
        if not lines:
            return ""
        candidate = "\n".join(lines)
        try:
            ast.parse(candidate)
            return candidate
        except (SyntaxError, ValueError) as e:
            raw_idx = ((getattr(e, "lineno", None) or len(lines)) - 1)
            idx = max(0, min(raw_idx, len(lines) - 1))

            if "expected an indented block" in (getattr(e, "msg", "") or ""):
                # The header is the line before the offending line (or the last line at EOF).
                header = max(0, min(raw_idx - 1, len(lines) - 1))
                indent = len(lines[header]) - len(lines[header].lstrip(" "))
                lines.insert(header + 1, " " * (indent + 4) + "pass")
            elif isinstance(e, IndentationError) and idx > 0:
                prev_indent = len(lines[idx - 1]) - len(lines[idx - 1].lstrip(" "))
                stripped = lines[idx].lstrip(" ")
                if stripped:
                    lines[idx] = (" " * prev_indent) + stripped
                else:
                    lines.pop(idx)
            else:
                lines.pop(idx)

    return ""


def is_decimal_token(tok: tokenize.TokenInfo) -> bool:
    return tok.type == tokenize.NUMBER and ("." in tok.string or "e" in tok.string.lower())


def cleanup_to_tokens(
    raw_text: str, extra_vocab: list[str] | None = None, cutoff: float = 0.75
) -> str:
    """Clean a raw string, repair syntax errors line-by-line, and snap unknown names."""
    cleaned = "".join(ch for ch in raw_text if ch in VALID_CHARS)
    cleaned = textwrap.dedent(cleaned).strip()
    cleaned = sanitize_syntax_basics(cleaned)

    cleaned = repair_until_valid(cleaned)
    if not cleaned:
        return ""

    vocab = set(VALID_TOKENS)
    if extra_vocab:
        vocab.update(extra_vocab)
    # Names the program itself defines must never be "corrected" into builtins.
    try:
        vocab.update(
            n.id for n in ast.walk(ast.parse(cleaned))
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
    except (SyntaxError, ValueError):
        return ""
    sorted_vocab = sorted(vocab)  # deterministic tie-breaking

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(cleaned).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return ""

    sig_indices = [i for i, t in enumerate(tokens) if t.type not in IGNORED_TOKENS]
    sig_pos = {orig_idx: pos for pos, orig_idx in enumerate(sig_indices)}

    fixed: list[tuple[int, str]] = []
    prev_string = None
    for i, tok in enumerate(tokens):
        if is_decimal_token(tok):
            pos = sig_pos[i]
            prev_tok = tokens[sig_indices[pos - 1]] if pos > 0 else None
            next_tok = tokens[sig_indices[pos + 1]] if pos + 1 < len(sig_indices) else None

            prev_valid = prev_tok is not None and prev_tok.string in ALLOWED_NUMBER_NEIGHBORS
            next_valid = next_tok is not None and next_tok.string in ALLOWED_NUMBER_NEIGHBORS

            if not (prev_valid or next_valid):
                continue

        text = tok.string
        is_attr = prev_string == "."  # never snap attribute names (.upper -> .super)
        if tok.type == tokenize.NAME and not is_attr and text not in vocab:
            matches = get_close_matches(text, sorted_vocab, n=1, cutoff=cutoff)
            if matches:
                text = matches[0]

        fixed.append((tok.type, text))
        if tok.type not in IGNORED_TOKENS:
            prev_string = tok.string

    try:
        # 2-tuple (compat) mode: positions are ignored, so renamed tokens can't overlap.
        rebuilt = tokenize.untokenize(fixed)
    except Exception:
        return ""
    return repair_until_valid(rebuilt)


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def _exec_code(code: str, context: dict, keep_env: bool = False) -> dict:
    """Run code in ONE namespace (so comprehensions/lambdas see the inputs)."""
    env = {"__builtins__": SAFE_BUILTINS}
    env.update(copy.deepcopy(context))
    stdout_buffer = io.StringIO()
    start = time.perf_counter()
    try:
        with redirect_stdout(stdout_buffer):
            exec(compile(code, "<evolved>", "exec"), env)
        elapsed = time.perf_counter() - start
        printed = stdout_buffer.getvalue().strip()
        output = printed if printed else str(env.get("result", "")).strip()
        res = {"ok": True, "result": output, "time": elapsed}
        if keep_env:
            res["env"] = env
        return res
    except Exception as e:  # includes TimeoutError raised by the alarm handler
        return {"ok": False, "result": "", "time": 999.0, "error": str(e)}


def _run_code_worker(code: str, context: dict, q) -> None:
    q.put(_exec_code(code, context))


def safe_execute(
    code: str, context: dict | None = None, timeout: float = 0.25, keep_env: bool = False
) -> dict:
    ctx = copy.deepcopy(context) if context else {}

    can_alarm = (
        hasattr(signal, "SIGALRM")
        and os.name != "nt"
        and threading.current_thread() is threading.main_thread()
    )
    if can_alarm:
        def _timeout_handler(signum, frame):
            raise TimeoutError("Execution timed out")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            return _exec_code(code, ctx, keep_env)
        except Exception as e:
            return {"ok": False, "result": "", "time": 999.0, "error": str(e)}
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    # Fallback (Windows / non-main thread): run in a subprocess. Process start-up is
    # slow, so the wait includes a grace period and the budget is checked against the
    # execution time measured inside the worker. keep_env is not supported here, so
    # hint-guided repair falls back to the raw inputs in that mode.
    q = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_run_code_worker, args=(code, ctx, q), daemon=True)
    proc.start()
    try:
        res = q.get(timeout=timeout + SPAWN_GRACE)
        if res.get("ok") and res["time"] > timeout:
            res = {"ok": False, "result": "", "time": timeout, "error": "Timeout"}
    except queue_module.Empty:
        res = {"ok": False, "result": "", "time": timeout, "error": "Timeout"}
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join()
    return res


# --------------------------------------------------------------------------- #
# Code simplification and test-case generation
# --------------------------------------------------------------------------- #
def simplify_code(code: str) -> str:
    """Prune redundant self-assignments and dead overwritten lines, then normalize."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return ""

    cleaned_body = []
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
            and stmt.targets[0].id == stmt.value.id
        ):
            continue

        if (
            cleaned_body
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(cleaned_body[-1], ast.Assign)
            and len(cleaned_body[-1].targets) == 1
            and isinstance(cleaned_body[-1].targets[0], ast.Name)
        ):
            target_name = stmt.targets[0].id
            prev_target = cleaned_body[-1].targets[0].id
            used_names = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
            if target_name == prev_target and target_name not in used_names:
                cleaned_body.pop()

        cleaned_body.append(stmt)

    tree.body = cleaned_body
    return ast.unparse(tree) if tree.body else ""


def build_test_cases(
    goal_spec: str, base_inputs: dict, num_cases: int = 3, rng: random.Random | None = None
) -> list[dict]:
    rng = rng or random.Random()
    is_executable_spec = False
    try:
        ast.parse(goal_spec)
        if any(var in goal_spec for var in base_inputs) or any(
            op in goal_spec for op in ("+", "-", "*", "/", "%", "**", "(", "\n", "result", "print")
        ):
            is_executable_spec = True
    except SyntaxError:
        is_executable_spec = False

    if not is_executable_spec:
        return [{"inputs": copy.deepcopy(base_inputs), "expected": str(goal_spec).strip()}]

    spec_code = goal_spec.strip()
    if "\n" not in spec_code and "result" not in spec_code and "print(" not in spec_code:
        spec_code = f"result = {spec_code}"

    cases = []
    for idx in range(num_cases):
        case_inputs = copy.deepcopy(base_inputs)
        if idx > 0:
            for k, v in case_inputs.items():
                if k in ("result", "tmp"):
                    continue
                if isinstance(v, int) and not isinstance(v, bool):
                    case_inputs[k] = v + rng.randint(1, 7)
                elif isinstance(v, float):
                    case_inputs[k] = round(v + rng.uniform(0.5, 5.0), 2)
                elif isinstance(v, list):
                    case_inputs[k] = [
                        (item + rng.randint(1, 5)
                         if isinstance(item, int) and not isinstance(item, bool) else item)
                        for item in v
                    ]
                elif isinstance(v, str):
                    case_inputs[k] = v + rng.choice(["_x", "_1", "2"])

        res = safe_execute(spec_code, case_inputs)
        if res["ok"] and res["result"] != "":
            cases.append({"inputs": case_inputs, "expected": res["result"]})

    if not cases:
        return [{"inputs": copy.deepcopy(base_inputs), "expected": str(goal_spec).strip()}]
    return cases


# --------------------------------------------------------------------------- #
# Evolutionary model
# --------------------------------------------------------------------------- #
class Model:
    AVAILABLE_OPS = ("math", "list", "dict", "string", "loops", "conditionals")
    CACHE_LIMIT = 50_000

    def __init__(
        self,
        test_cases: list[dict],
        allowed_ops: list[str] | None = None,
        frequency: int = 30,
        beam_width: int = 4,
        max_time: float = 0.25,
        seed: str = "",
        as_function: bool = False,
        func_name: str = "evolved_func",
        rng_seed: int | None = None,
        hint_rate: float = 0.7,
    ):
        self.test_cases = copy.deepcopy(test_cases)
        self.allowed_ops = [op for op in (allowed_ops or self.AVAILABLE_OPS) if op in self.AVAILABLE_OPS]
        self.frequency = frequency
        self.beam_width = max(1, beam_width)
        self.max_time = max_time
        self.as_function = as_function
        self.func_name = func_name
        self.rng = random.Random(rng_seed)
        self._cache: dict[str, dict] = {}
        self._env_cache: dict[tuple, dict | None] = {}
        self._compiled: dict[str, object] = {}
        self.hint_rate = hint_rate
        self.generation = 0
        self.hint_tried = 0
        self.hint_kept = 0

        for tc in self.test_cases:
            tc["inputs"].setdefault("result", 0)
            tc["inputs"].setdefault("tmp", 0)

        sample_inputs = self.test_cases[0]["inputs"]
        self.var_names = [k for k in sample_inputs.keys() if k not in ("result", "tmp")]
        self.exprs, self.stmts = self._build_grammar(sample_inputs)

        initial_code = simplify_code(seed) if seed else ""
        initial_eval = self.evaluate(initial_code)

        self._initial = {
            "code": initial_code,
            "score": initial_eval["score"],
            "outputs": initial_eval["outputs"],
            "suggestions": initial_eval["suggestions"],
            "all_passed": initial_eval["all_passed"],
            "origin": "seed",
            "gen": 0,
        }
        self.beam = [self._initial]
        self.best = self._initial
        self.stale_generations = 0
        self.restarts = 0
        self._sync_best()

    def _sync_best(self):
        # Solved programs always outrank unsolved ones; ties broken by score.
        self.beam.sort(key=lambda c: (c["all_passed"], c["score"]), reverse=True)
        unique, seen = [], set()
        for cand in self.beam:
            # De-duplicate by behaviour so the beam keeps diverse candidates.
            sig = tuple(cand["outputs"]) if cand["outputs"] else ("<code>", cand["code"])
            if sig in seen:
                continue
            seen.add(sig)
            unique.append(cand)
            if len(unique) >= self.beam_width:
                break
        self.beam = unique

        # The beam can start over, so the best program ever found is kept apart from it.
        rank = lambda c: (c["all_passed"], c["score"])
        if rank(self.beam[0]) > rank(self.best):
            self.best = self.beam[0]
            self.stale_generations = 0
        else:
            self.stale_generations += 1
        if self.stale_generations >= STAGNATION_LIMIT and not self.best["all_passed"]:
            self.beam = [self._initial]
            self.stale_generations = 0
            self.restarts += 1

        top = self.best
        self.best_code = top["code"]
        self.best_origin = top.get("origin", "seed")
        self.best_score = top["score"]
        self.best_outputs = top["outputs"]
        self.last_suggestions = top["suggestions"]
        self.all_passed = top["all_passed"]

    def _build_grammar(self, sample_inputs: dict) -> tuple[list[str], list[str]]:
        exprs = ["0", "1", "2", "result", "tmp"] + self.var_names
        stmts = ["result = {expr}", "tmp = {expr}"]

        num_vars = [
            k for k, v in sample_inputs.items()
            if k not in ("result", "tmp") and isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        list_vars = [k for k, v in sample_inputs.items() if isinstance(v, list)]
        dict_vars = [k for k, v in sample_inputs.items() if isinstance(v, dict)]
        str_vars = [k for k, v in sample_inputs.items() if isinstance(v, str)]

        if "math" in self.allowed_ops:
            targets = list(dict.fromkeys(num_vars + ["result", "tmp"]))
            for a in targets:
                exprs.extend([f"{a} + 1", f"{a} - 1", f"{a} * 2", f"{a} ** 2", f"abs({a})"])
                for b in targets:
                    if a != b:
                        exprs.extend([
                            f"{a} + {b}",
                            f"{a} - {b}",
                            f"{a} * {b}",
                            f"{a} // max(1, abs({b}))",
                        ])

        if "list" in self.allowed_ops and list_vars:
            for lv in list_vars:
                exprs.extend([
                    lv,
                    f"sorted({lv})",
                    f"{lv}[::-1]",
                    f"len({lv})",
                    f"sum({lv})",
                    f"max({lv})",
                    f"min({lv})",
                ])
                stmts.extend([
                    f"{lv}.append({{num_or_var}})",
                    f"tmp = sorted({lv})",
                ])

        if "dict" in self.allowed_ops and dict_vars:
            for dv in dict_vars:
                exprs.extend([dv, f"list({dv}.keys())", f"list({dv}.values())", f"len({dv})"])
                for sk in sample_inputs[dv].keys():
                    exprs.append(f"{dv}.get({sk!r}, 0)")
                    stmts.append(f"{dv}[{sk!r}] = {{expr}}")

        if "string" in self.allowed_ops and str_vars:
            for sv in str_vars:
                exprs.extend([
                    sv,
                    f"{sv}.upper()",
                    f"{sv}.lower()",
                    f"{sv}[::-1]",
                    f"{sv}.strip()",
                    f"len({sv})",
                ])
                for sv2 in str_vars:
                    if sv != sv2:
                        exprs.append(f"str({sv}) + str({sv2})")
                stmts.append(f"{sv} = {{expr}}")

        if "loops" in self.allowed_ops:
            for lv in list_vars:
                stmts.append(f"for item in {lv}:\n    result = result + item")
            for nv in num_vars:
                stmts.append(f"for i in range(abs({nv})):\n    result = result + i")

        if "conditionals" in self.allowed_ops and num_vars:
            v0 = num_vars[0]
            stmts.append(f"if {v0} > 0:\n    result = {{expr}}")
            if len(num_vars) > 1:
                v1 = num_vars[1]
                stmts.append(f"if {v0} > {v1}:\n    result = {v0}\nelse:\n    result = {v1}")

        return list(dict.fromkeys(exprs)), list(dict.fromkeys(stmts))

    def _split_blocks(self, code: str) -> list[str]:
        """Split into top-level statements; compound statements stay in one block."""
        blocks: list[str] = []
        for line in code.splitlines():
            if not line.strip():
                continue
            continues = line.startswith((" ", "\t")) or _COMPOUND_CONTINUATION.match(line)
            if continues and blocks:
                blocks[-1] += "\n" + line
            else:
                blocks.append(line)
        return blocks

    # ---- evaluation (memoized) ------------------------------------------- #
    def evaluate(self, code: str) -> dict:
        cached = self._cache.get(code)
        if cached is not None:
            return cached
        result = self._evaluate_uncached(code)
        if len(self._cache) >= self.CACHE_LIMIT:
            self._cache.clear()
        self._cache[code] = result
        return result

    def _evaluate_uncached(self, code: str) -> dict:
        failed = {"score": 0.0, "outputs": [], "suggestions": [], "all_passed": False}
        if not code.strip():
            # An empty program still gets the validator's "produce output" hint.
            hint = validate({"result": ""}, {"result": self.test_cases[0]["expected"]})
            return {**failed, "suggestions": [dict(s, case=0) for s in hint["suggestions"]]}

        total_score = 0.0
        outputs = []
        suggestions: list[dict] = []
        passed_count = 0

        for idx, case in enumerate(self.test_cases):
            exec_res = safe_execute(code, case["inputs"], timeout=self.max_time)
            if not exec_res["ok"]:
                return failed

            val = validate(
                {"result": exec_res["result"]},
                {"result": case["expected"]},
            )
            total_score += val["score"]
            outputs.append(exec_res["result"])
            if val["exact"]:
                passed_count += 1
            elif not suggestions:
                # Hints come from ONE failing case so deltas don't conflict across cases.
                # Remember WHICH case the hint refers to so repairs can target it.
                suggestions = [dict(s, case=idx) for s in val["suggestions"]]

        line_count = len(self._split_blocks(code))
        parsimony_penalty = (line_count * 0.02) + (len(code) * 0.0005)
        avg_score = (total_score / len(self.test_cases)) - parsimony_penalty

        return {
            "score": round(avg_score, 6),
            "outputs": outputs,
            "suggestions": suggestions,
            "all_passed": passed_count == len(self.test_cases),
        }

    def check_holdout(self, cases: list[dict]) -> bool:
        """Run the best program on fresh cases it was never scored against."""
        for case in cases:
            inputs = dict(case["inputs"])
            inputs.setdefault("result", 0)
            inputs.setdefault("tmp", 0)
            res = safe_execute(self.best_code, inputs, timeout=self.max_time)
            if not res["ok"] or res["result"] != case["expected"]:
                return False
        return True

    # ---- variation operators --------------------------------------------- #
    def _final_env(self, code: str, case_idx: int) -> dict | None:
        """Variables as they stand after running `code` on a test case."""
        key = (code, case_idx)
        if key in self._env_cache:
            return self._env_cache[key]
        if len(self._env_cache) >= self.CACHE_LIMIT:
            self._env_cache.clear()
        res = safe_execute(
            code, self.test_cases[case_idx]["inputs"], timeout=self.max_time, keep_env=True
        )
        env = res.get("env") if res.get("ok") else None
        self._env_cache[key] = env
        return env

    def _expr_values(self, env: dict) -> dict:
        """Evaluate every grammar expression in `env` (these are cheap, loop-free)."""
        env.setdefault("__builtins__", SAFE_BUILTINS)
        values = {}
        for expr in self.exprs:
            code_obj = self._compiled.get(expr)
            if code_obj is None:
                code_obj = self._compiled[expr] = compile(expr, "<expr>", "eval")
            try:
                values[expr] = eval(code_obj, env)
            except Exception:
                continue
        return values

    @staticmethod
    def _as_number(val) -> float | None:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        try:
            f = float(val)
        except OverflowError:
            return None
        return f if math.isfinite(f) and abs(f) < 1e15 else None

    def _hint_guided_stmt(self, parent: dict) -> tuple[str, str] | None:
        """Turn the validator hint shown to the user (suggestions[0]) into a repair statement.

        The statement is appended to the program, so candidate expressions are evaluated
        on the program's FINAL state for the failing case. Returns (statement, action).
        """
        sugs = parent.get("suggestions") or []
        if not sugs:
            return None
        sug = sugs[0]
        action = sug.get("action", "")
        case = sug.get("case", 0)
        if case >= len(self.test_cases):
            case = 0
        tc = self.test_cases[case]
        want = str(tc["expected"]).strip()
        outs = parent.get("outputs") or []
        got = str(outs[case]).strip() if case < len(outs) else ""

        env = self._final_env(parent["code"], case) or copy.deepcopy(tc["inputs"])
        values = self._expr_values(env)
        gnum, rnum = _try_float(want), _try_float(got)

        cands: list[tuple[float, str]] = []
        for expr, val in values.items():
            try:
                sval = str(val).strip()
            except ValueError:  # ints over 4300 digits refuse to become strings
                continue
            vnum = self._as_number(val)

            if expr != "result" and sval == want:
                cands.append((3.0, f"result = {expr}"))

            if gnum is not None and vnum is not None:
                # "Numeric output is off by +d": look for a value that closes the gap.
                if expr != "result":
                    cands.append((1.0 / (1.0 + math.log1p(abs(gnum - vnum))), f"result = {expr}"))
                if rnum is not None:
                    delta = gnum - rnum
                    if delta != 0 and _close(vnum, delta):
                        cands.append((2.5, f"result = result + {expr}"))
                    if delta != 0 and _close(vnum, -delta):
                        cands.append((2.5, f"result = result - {expr}"))
                    if rnum != 0 and vnum not in (0.0, 1.0) and _close(vnum, gnum / rnum):
                        cands.append((2.0, f"result = result * {expr}"))
            else:
                # Text hints (insert / replace / produce_output): piece together the output.
                if got and got + sval == want:
                    cands.append((3.0, f"result = str(result) + str({expr})"))
                if got and sval + got == want:
                    cands.append((3.0, f"result = str({expr}) + str(result)"))
                if expr != "result":
                    ratio = SequenceMatcher(None, sval, want, autojunk=False).ratio()
                    cands.append((ratio * 2.0, f"result = {expr}"))

        if action == "delete" and "span" in sug:
            i1, i2 = sug["span"]
            cands.append((2.0, f"result = str(result)[:{i1}] + str(result)[{i2}:]"))

        if rnum is not None and gnum is not None and gnum != rnum:
            d = gnum - rnum
            k = int(d) if float(d).is_integer() else round(d, 6)
            cands.append((0.4, f"result = result + {k}" if k >= 0 else f"result = result - {abs(k)}"))

        if not cands:
            return None
        cands.sort(key=lambda c: c[0], reverse=True)
        top: list[str] = []
        for _, stmt in cands:
            if stmt not in top:
                top.append(stmt)
            if len(top) == 8:
                break

        # The hint only describes ONE failing case, so a repair can fit that case by
        # coincidence. Re-rank the hint-derived repairs by their score on ALL cases.
        scored: list[tuple[float, str]] = []
        for stmt in top:
            trial = simplify_code((parent["code"] + "\n" + stmt).strip())
            if not trial or trial == parent["code"]:
                continue
            scored.append((self.evaluate(trial)["score"], stmt))
        if not scored:
            return None
        scored.sort(key=lambda c: c[0], reverse=True)
        best = [stmt for _, stmt in scored[:3]]
        stmt = self.rng.choices(best, weights=[0.7, 0.2, 0.1][: len(best)])[0]
        return stmt, action

    def _crossover(self, parent_a: dict, parent_b: dict) -> str:
        """Combine statements from two beam candidates into a single hybrid program."""
        blocks_a = self._split_blocks(parent_a["code"])
        blocks_b = self._split_blocks(parent_b["code"])
        if not blocks_a:
            return parent_b["code"]
        if not blocks_b:
            return parent_a["code"]

        cut_a = self.rng.randint(1, len(blocks_a))
        cut_b = self.rng.randint(0, len(blocks_b) - 1)
        return "\n".join(blocks_a[:cut_a] + blocks_b[cut_b:])

    def _mutate_with_origin(self, parent: dict) -> tuple[str, str]:
        rng = self.rng
        blocks = self._split_blocks(parent["code"])
        num_or_var = rng.choice(["1", "2"] + self.var_names)

        if parent["suggestions"] and rng.random() < self.hint_rate:
            action = parent["suggestions"][0].get("action", "")
            if action == "delete" and len(blocks) > 1 and rng.random() < 0.3:
                blocks.pop(rng.randrange(len(blocks)))
                return "\n".join(blocks), "hint:delete"

            guided = self._hint_guided_stmt(parent)
            if guided:
                stmt, act = guided
                blocks.append(stmt)
                return "\n".join(blocks), f"hint:{act}"

        action = rng.choice(["add", "replace", "swap_expr", "delete", "scramble"])
        expr = rng.choice(self.exprs)
        new_stmt = rng.choice(self.stmts).format(expr=expr, num_or_var=num_or_var)

        if action == "add" or not blocks:
            blocks.insert(rng.randint(0, len(blocks)), new_stmt)
        elif action == "replace":
            blocks[rng.randrange(len(blocks))] = new_stmt
        elif action == "swap_expr":
            idx = rng.randrange(len(blocks))
            if "=" in blocks[idx] and "\n" not in blocks[idx] and "==" not in blocks[idx]:
                lhs = blocks[idx].split("=", 1)[0].strip()
                blocks[idx] = f"{lhs} = {expr}"
            else:
                blocks[idx] = new_stmt
        elif action == "delete" and len(blocks) > 1:
            blocks.pop(rng.randrange(len(blocks)))
        elif action == "scramble" and len(blocks) > 1:
            rng.shuffle(blocks)

        return "\n".join(blocks), "random"

    def mutate(self, parent: dict) -> str:
        return self._mutate_with_origin(parent)[0]

    def evolve(self):
        self.generation += 1
        self.hint_tried = 0
        extra_vocab = list(self.test_cases[0]["inputs"].keys()) + ["item", "i", "result", "tmp"]
        seen_codes = {item["code"] for item in self.beam}
        new_candidates = list(self.beam)
        n_fresh = max(2, self.frequency // 10)  # fresh random programs fight stagnation

        for k in range(self.frequency):
            if k < n_fresh:
                raw_mut, origin = self._mutate_with_origin(
                    {"code": "", "suggestions": [], "outputs": []}
                )
            elif len(self.beam) >= 2 and self.rng.random() < 0.25:
                p1, p2 = self.rng.sample(self.beam, 2)
                raw_mut, origin = self._crossover(p1, p2), "crossover"
            else:
                parent = self.rng.choice(self.beam)
                raw_mut, origin = self._mutate_with_origin(parent)
            if origin.startswith("hint"):
                self.hint_tried += 1

            cleaned = cleanup_to_tokens(raw_mut, extra_vocab=extra_vocab)
            simplified = simplify_code(cleaned)

            if not simplified or simplified in seen_codes:
                continue
            seen_codes.add(simplified)

            res = self.evaluate(simplified)
            if res["score"] > 0:
                new_candidates.append({
                    "code": simplified,
                    "score": res["score"],
                    "outputs": res["outputs"],
                    "suggestions": res["suggestions"],
                    "all_passed": res["all_passed"],
                    "origin": origin,
                    "gen": self.generation,
                })
                if res["all_passed"]:
                    break

        self.beam = new_candidates
        self._sync_best()
        self.hint_kept = sum(
            1 for c in self.beam
            if c.get("gen") == self.generation and str(c.get("origin", "")).startswith("hint")
        )

    def get_code(self) -> str:
        """Return the best evolved code as a clean script or callable `def` function."""
        if not self.as_function:
            return self.best_code

        param_str = ", ".join(self.var_names)
        default_result = repr(self.test_cases[0]["inputs"].get("result", 0))
        lines = [f"def {self.func_name}({param_str}):", f"    result = {default_result}"]

        if "tmp" in self.best_code:
            lines.append("    tmp = 0")

        body_lines = [f"    {line}" for line in self.best_code.splitlines() if line.strip()]
        lines.extend(body_lines if body_lines else ["    pass"])
        lines.append("    return result")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _is_expression(text: str) -> bool:
    try:
        ast.parse(text, mode="eval")
        return True
    except SyntaxError:
        return False


def _is_statement(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except SyntaxError:
        return False


def prompt_user_setup(rng: random.Random | None = None):
    print("=== Evolutionary Code Synthesizer Setup ===")
    print("1. Enter input variables as a Python dict (e.g. {'a': 3, 'b': 4} or {'nums': [5, 1, 3]}):")
    while True:
        raw_inputs = input("> ").strip()
        if not raw_inputs:
            base_inputs = {"x": 2, "y": 3}
            break
        try:
            base_inputs = ast.literal_eval(raw_inputs)
        except (ValueError, SyntaxError):
            print("   Could not parse that as a Python literal. Try again, e.g. {'x': 2, 'y': 3}")
            continue
        if not isinstance(base_inputs, dict):
            print("   Inputs must be a dictionary, e.g. {'x': 2, 'y': 3}")
            continue
        break
    base_inputs.setdefault("result", 0)

    print("\n2. Enter desired goal:")
    print("   - A literal value (e.g. 25 or hello)")
    print("   - OR a Python expression using your variables (e.g. a ** 2 + b * 2)")
    print("   - OR multi-line operations (type END on a new line when done):")
    first_line = input("> ").strip()
    if _is_expression(first_line) or not (first_line.endswith(":") or _is_statement(first_line)):
        goal_spec = first_line  # single expression or plain literal text
    else:
        lines = [first_line]
        while True:
            nxt = input("... ")
            if nxt.strip() == "END":
                break
            lines.append(nxt)
        goal_spec = "\n".join(lines)

    print(f"\n3. Choose legal operations (comma-separated) from: {', '.join(Model.AVAILABLE_OPS)}")
    print("   (Press Enter for all)")
    raw_ops = input("> ").strip()
    allowed_ops = [op.strip() for op in raw_ops.split(",") if op.strip()] if raw_ops else list(Model.AVAILABLE_OPS)

    raw_freq = input("\n4. Mutations per generation [default 30]: ").strip()
    frequency = int(raw_freq) if raw_freq.isdigit() and int(raw_freq) > 0 else 30

    raw_func = input("\n5. Format output as a callable function? (y/n) [default n]: ").strip().lower()
    as_function = raw_func in ("y", "yes")
    func_name = "evolved_func"
    if as_function:
        custom_name = input("   Function name [default evolved_func]: ").strip()
        if custom_name.isidentifier() and not keyword.iskeyword(custom_name):
            func_name = custom_name

    test_cases = build_test_cases(goal_spec, base_inputs, num_cases=5, rng=rng)
    return test_cases, allowed_ops, frequency, as_function, func_name, goal_spec, base_inputs


def main():
    parser = argparse.ArgumentParser(description="Evolutionary code synthesizer")
    parser.add_argument("--max-generations", type=int, default=500,
                        help="stop after this many generations (default 500)")
    parser.add_argument("--rng-seed", type=int, default=None,
                        help="seed for reproducible runs")
    args = parser.parse_args()

    rng = random.Random(args.rng_seed)
    (test_cases, allowed_ops, frequency, as_function,
     func_name, goal_spec, base_inputs) = prompt_user_setup(rng)

    print("\n--- Generated Verification Test Cases ---")
    for idx, tc in enumerate(test_cases, 1):
        print(f"Case {idx}: inputs={tc['inputs']} -> expected={tc['expected']!r}")

    model = Model(
        test_cases=test_cases,
        allowed_ops=allowed_ops,
        frequency=frequency,
        beam_width=8,
        as_function=as_function,
        func_name=func_name,
        rng_seed=args.rng_seed,
    )

    gen = 0
    try:
        while not model.all_passed and gen < args.max_generations:
            gen += 1
            model.evolve()
            print(f"\nGen {gen:03d} | Score: {model.best_score:.3f} | Outputs: {model.best_outputs}")
            if model.last_suggestions:
                print(f"   Hint: {model.last_suggestions[0]['hint']}")
            print(f"   Best came from: {model.best_origin} | hint-guided candidates: "
                  f"{model.hint_tried} generated, {model.hint_kept} kept in beam"
                  f" | restarts: {model.restarts}")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    print("\n" + "=" * 45)
    if model.all_passed:
        print(f"SOLVED in {gen} generations across all {len(test_cases)} test cases!")
        holdout = build_test_cases(goal_spec, base_inputs, num_cases=6, rng=rng)[1:]
        if holdout:
            ok = model.check_holdout(holdout)
            print(f"Held-out check on {len(holdout)} fresh cases: {'PASSED' if ok else 'FAILED (likely overfit)'}")
    else:
        print(f"Stopped at generation {gen} (best score: {model.best_score:.3f}).")
    print(f"Evolved Output:\n\n{model.get_code()}")


if __name__ == "__main__":
    # Without this, a frozen Windows build (an .exe) re-runs itself in each worker process.
    multiprocessing.freeze_support()
    main()