import ast
from contextlib import redirect_stdout
import copy
import io
import multiprocessing
import os
import random
import signal
import time
import ast
from difflib import SequenceMatcher, get_close_matches
import io
import keyword
import string
import textwrap
import tokenize
 
VALID_CHARS = set(
    string.ascii_letters + string.digits + string.punctuation + " \n\t"
)
VALID_TOKENS = set(keyword.kwlist) | set(dir(__builtins__))
 
ALLOWED_NUMBER_NEIGHBORS = {
    "+", "-", "*", "/", "//", "%", "**", "@", "&", "|", "^", "~", "<<", ">>",
    "==", "!=", "<", ">", "<=", ">=", "=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", ":=",
    "(", ")", "[", "]", "{", "}", ",", ":", ";",
}
 
IGNORED_TOKENS = {
    tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT,
}
 
 
def _try_float(val: str) -> float | None:
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return None
 
 
def validate(results: dict, goal: dict, precision: int = 100) -> dict:
    """Score candidate execution output continuously and generate actionable edit suggestions."""
    raw_res = str(results.get("result", "")).strip()
    raw_goal = str(goal.get("result", "")).strip()
    r_time = float(results.get("time", 999.0))
    g_time = float(goal.get("time", 1.0))
 
    r_lines = raw_res.split("\n")
    g_lines = raw_goal.split("\n")
 
    # 1. Granular similarity (character-level + line-level)
    char_matcher = SequenceMatcher(None, raw_res, raw_goal)
    line_matcher = SequenceMatcher(None, r_lines, g_lines)
    char_ratio = char_matcher.ratio()
    line_ratio = line_matcher.ratio()
 
    score = (char_ratio * 3.0) + (line_ratio * 2.0)
 
    # 2. Numeric distance gradient
    r_num = _try_float(raw_res)
    g_num = _try_float(raw_goal)
    if r_num is not None and g_num is not None:
        diff = abs(g_num - r_num)
        score += 3.0 / (1.0 + diff)
 
    # 3. Time & exact-match bonuses
    if raw_res and r_time <= g_time:
        score += 0.5
 
    opcodes = char_matcher.get_opcodes()
    non_equal_ops = [op for op in opcodes if op[0] != "equal"]
 
    if raw_res == raw_goal:
        score += 5.0
    elif len(non_equal_ops) <= precision:
        score += 0.5 * (1.0 - (len(non_equal_ops) / max(1, precision)))
 
    # 4. Build actionable edit suggestions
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
                    "action": "replace",
                    "span": (i1, i2),
                    "got": got_slice,
                    "expected": want_slice,
                    "hint": f"Replace {got_slice!r} with {want_slice!r}",
                })
            elif tag == "insert":
                suggestions.append({
                    "action": "insert",
                    "span": (i1, i2),
                    "got": "",
                    "expected": want_slice,
                    "hint": f"Insert {want_slice!r} at index {i1}",
                })
            elif tag == "delete":
                suggestions.append({
                    "action": "delete",
                    "span": (i1, i2),
                    "got": got_slice,
                    "expected": "",
                    "hint": f"Delete {got_slice!r} at index {i1}:{i2}",
                })
 
    # Prioritize numeric delta suggestions at index 0 so they aren't masked by string diffs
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
 
 
def sanitize_syntax_basics(code: str) -> str:
    """Fix tabs, stray backslashes, unclosed quotes, and mismatched (), [], {} before tokenizing."""
    code = code.replace("\t", "    ")
 
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}
    stack = []
    out = []
    in_quote = None
    escape = False
 
    for i, ch in enumerate(code):
        if in_quote:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            continue
 
        if ch == "\\":
            if i + 1 < len(code) and code[i + 1] == "\n":
                out.append(ch)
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
        else:
            out.append(ch)
 
    if in_quote:
        if escape:
            out.append("\\")
        out.append(in_quote)
 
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
        except SyntaxError as e:
            idx = (e.lineno - 1) if e.lineno else len(lines) - 1
            idx = max(0, min(idx, len(lines) - 1))
 
            if "expected an indented block" in (e.msg or ""):
                prev_idx = max(0, idx - 1)
                prev_indent = len(lines[prev_idx]) - len(lines[prev_idx].lstrip(" "))
                lines.insert(prev_idx + 1, " " * (prev_indent + 4) + "pass")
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
    """Clean a raw string, repair syntax errors line-by-line, and snap tokens."""
    cleaned = "".join(ch for ch in raw_text if ch in VALID_CHARS)
    cleaned = textwrap.dedent(cleaned).strip()
    cleaned = sanitize_syntax_basics(cleaned)
 
    cleaned = repair_until_valid(cleaned)
    if not cleaned:
        return ""
 
    vocab = set(VALID_TOKENS)
    if extra_vocab:
        vocab.update(extra_vocab)
 
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(cleaned).readline))
    except (tokenize.TokenError, IndentationError):
        return ""
 
    sig_indices = [i for i, t in enumerate(tokens) if t.type not in IGNORED_TOKENS]
    sig_pos = {orig_idx: pos for pos, orig_idx in enumerate(sig_indices)}
 
    fixed_tokens = []
    for i, tok in enumerate(tokens):
        if is_decimal_token(tok):
            pos = sig_pos[i]
            prev_tok = tokens[sig_indices[pos - 1]] if pos > 0 else None
            next_tok = tokens[sig_indices[pos + 1]] if pos + 1 < len(sig_indices) else None
 
            prev_valid = prev_tok is not None and prev_tok.string in ALLOWED_NUMBER_NEIGHBORS
            next_valid = next_tok is not None and next_tok.string in ALLOWED_NUMBER_NEIGHBORS
 
            if not (prev_valid or next_valid):
                continue
 
        if tok.type == tokenize.NAME and tok.string not in vocab:
            matches = get_close_matches(tok.string, vocab, n=1, cutoff=cutoff)
            if matches:
                tok = tok._replace(string=matches[0])
 
        fixed_tokens.append(tok)
 
    return repair_until_valid(tokenize.untokenize(fixed_tokens))
 
def _run_code_worker(code: str, context: dict, queue: multiprocessing.Queue):
    stdout_buffer = io.StringIO()
    local_env = copy.deepcopy(context)
    start = time.perf_counter()
    try:
        with redirect_stdout(stdout_buffer):
            exec(code, {"__builtins__": __builtins__}, local_env)
        elapsed = time.perf_counter() - start
        printed = stdout_buffer.getvalue().strip()
        output = printed if printed else str(local_env.get("result", "")).strip()
        queue.put({"ok": True, "result": output, "time": elapsed})
    except Exception as e:
        queue.put({"ok": False, "result": "", "time": 999.0, "error": str(e)})
 
def safe_execute(code: str, context: dict | None = None, timeout: float = 0.25) -> dict:
    ctx = copy.deepcopy(context) if context else {}
 
    if hasattr(signal, "SIGALRM") and os.name != "nt":
        def _timeout_handler(signum, frame):
            raise TimeoutError("Execution timed out")
 
        stdout_buffer = io.StringIO()
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        start = time.perf_counter()
        try:
            with redirect_stdout(stdout_buffer):
                exec(code, {"__builtins__": __builtins__}, ctx)
            elapsed = time.perf_counter() - start
            printed = stdout_buffer.getvalue().strip()
            output = printed if printed else str(ctx.get("result", "")).strip()
            return {"ok": True, "result": output, "time": elapsed}
        except Exception as e:
            return {"ok": False, "result": "", "time": 999.0, "error": str(e)}
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
 
    queue = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_run_code_worker, args=(code, ctx, queue))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {"ok": False, "result": "", "time": timeout, "error": "Timeout"}
    return queue.get() if not queue.empty() else {"ok": False, "result": "", "time": timeout}
def simplify_code(code: str) -> str:
    """Prune redundant self-assignments and dead overwritten lines, then normalize via ast.unparse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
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
 
def build_test_cases(goal_spec: str, base_inputs: dict, num_cases: int = 3) -> list[dict]:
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
                    case_inputs[k] = v + random.randint(1, 7)
                elif isinstance(v, float):
                    case_inputs[k] = round(v + random.uniform(0.5, 5.0), 2)
                elif isinstance(v, list):
                    case_inputs[k] = [
                        (item + random.randint(1, 5) if isinstance(item, int) else item)
                        for item in v
                    ]
                elif isinstance(v, str):
                    case_inputs[k] = v + random.choice(["_x", "_1", "2"])
 
        res = safe_execute(spec_code, case_inputs)
        if res["ok"] and res["result"] != "":
            cases.append({"inputs": case_inputs, "expected": res["result"]})
 
    if not cases:
        return [{"inputs": copy.deepcopy(base_inputs), "expected": str(goal_spec).strip()}]
    return cases
class Model:
    AVAILABLE_OPS = ("math", "list", "dict", "string", "loops", "conditionals")
 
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
    ):
        self.test_cases = test_cases
        self.allowed_ops = [op for op in (allowed_ops or self.AVAILABLE_OPS) if op in self.AVAILABLE_OPS]
        self.frequency = frequency
        self.beam_width = max(1, beam_width)
        self.max_time = max_time
        self.as_function = as_function
        self.func_name = func_name
 
        for tc in self.test_cases:
            tc["inputs"].setdefault("result", 0)
            tc["inputs"].setdefault("tmp", 0)
 
        sample_inputs = self.test_cases[0]["inputs"]
        self.var_names = [k for k in sample_inputs.keys() if k not in ("result", "tmp")]
        self.exprs, self.stmts = self._build_grammar(sample_inputs)
 
        initial_code = simplify_code(seed) if seed else ""
        initial_eval = self.evaluate(initial_code)
 
        self.beam = [{
            "code": initial_code,
            "score": initial_eval["score"],
            "outputs": initial_eval["outputs"],
            "suggestions": initial_eval["suggestions"],
            "all_passed": initial_eval["all_passed"],
        }]
        self._sync_best()
 
    def _sync_best(self):
        self.beam.sort(key=lambda item: item["score"], reverse=True)
        self.beam = self.beam[: self.beam_width]
        top = self.beam[0]
        self.seed = top["code"]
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
        blocks = []
        for line in code.splitlines():
            if not line.strip():
                continue
            if line.startswith((" ", "\t")) and blocks:
                blocks[-1] += "\n" + line
            else:
                blocks.append(line)
        return blocks
 
    def evaluate(self, code: str) -> dict:
        if not code.strip():
            return {"score": 0.0, "outputs": [], "suggestions": [], "all_passed": False}
 
        total_score = 0.0
        outputs = []
        all_suggestions = []
        passed_count = 0
 
        for case in self.test_cases:
            exec_res = safe_execute(code, case["inputs"], timeout=self.max_time)
            if not exec_res["ok"]:
                return {"score": 0.0, "outputs": [], "suggestions": [], "all_passed": False}
 
            val = validate(
                {"result": exec_res["result"], "time": exec_res["time"]},
                {"result": case["expected"], "time": self.max_time},
            )
            total_score += val["score"]
            outputs.append(exec_res["result"])
            all_suggestions.extend(val["suggestions"])
            if val["exact"]:
                passed_count += 1
 
        line_count = len(self._split_blocks(code))
        parsimony_penalty = (line_count * 0.02) + (len(code) * 0.0005)
        avg_score = (total_score / len(self.test_cases)) - parsimony_penalty
 
        return {
            "score": round(avg_score, 6),
            "outputs": outputs,
            "suggestions": all_suggestions,
            "all_passed": passed_count == len(self.test_cases),
        }
 
    def _pick_hint_guided_stmt(self, suggestions: list[dict], num_or_var: str) -> str | None:
        if not suggestions:
            return None
 
        prioritized = sorted(
            suggestions,
            key=lambda s: 0 if s.get("action") in ("adjust_number", "produce_output") else 1,
        )
        sug = prioritized[0]
        action = sug.get("action")
        preferred_exprs = []
 
        if action == "produce_output":
            return f"result = {random.choice(self.exprs)}"
 
        if action == "adjust_number":
            delta = sug.get("delta", 0)
            if delta > 0:
                preferred_exprs = [
                    e for e in self.exprs
                    if any(op in e for op in ("+", "*", "**", "sum(", "max("))
                ]
            elif delta < 0:
                preferred_exprs = [
                    e for e in self.exprs
                    if any(op in e for op in ("-", "//", "min(", "len("))
                ]
        elif action in ("insert", "replace"):
            expected = str(sug.get("expected", ""))
            got = str(sug.get("got", ""))
            if expected.isupper() and not got.isupper():
                preferred_exprs = [e for e in self.exprs if ".upper()" in e]
            elif expected.islower() and not got.islower():
                preferred_exprs = [e for e in self.exprs if ".lower()" in e]
            elif len(expected) > len(got):
                preferred_exprs = [e for e in self.exprs if "+" in e]
            else:
                preferred_exprs = [
                    e for e in self.exprs
                    if any(tok in e for tok in ("[::-1]", "sorted", "strip", "keys", "values"))
                ]
 
        if not preferred_exprs:
            return None
 
        expr = random.choice(preferred_exprs)
        result_stmts = [s for s in self.stmts if s.startswith("result =")]
        return random.choice(result_stmts or self.stmts).format(expr=expr, num_or_var=num_or_var)
 
    def _crossover(self, parent_a: dict, parent_b: dict) -> str:
        """Combine statements from two top beam candidates into a single hybrid program."""
        blocks_a = self._split_blocks(parent_a["code"])
        blocks_b = self._split_blocks(parent_b["code"])
        if not blocks_a:
            return parent_b["code"]
        if not blocks_b:
            return parent_a["code"]
 
        cut_a = random.randint(1, len(blocks_a))
        cut_b = random.randint(0, len(blocks_b) - 1)
        combined = blocks_a[:cut_a] + blocks_b[cut_b:]
        return "\n".join(combined)
 
    def mutate(self, parent: dict) -> str:
        blocks = self._split_blocks(parent["code"])
        num_or_var = random.choice(["1", "2"] + self.var_names)
 
        if parent["suggestions"] and random.random() < 0.55:
            if parent["suggestions"][0].get("action") == "delete" and len(blocks) > 1:
                blocks.pop(random.randrange(len(blocks)))
                return "\n".join(blocks)
 
            guided = self._pick_hint_guided_stmt(parent["suggestions"], num_or_var)
            if guided:
                if not blocks or random.random() < 0.6:
                    blocks.append(guided)
                else:
                    blocks[random.randrange(len(blocks))] = guided
                return "\n".join(blocks)
 
        action = random.choice(["add", "replace", "swap_expr", "delete", "scramble"])
        expr = random.choice(self.exprs)
        new_stmt = random.choice(self.stmts).format(expr=expr, num_or_var=num_or_var)
 
        if action == "add" or not blocks:
            blocks.insert(random.randint(0, len(blocks)), new_stmt)
        elif action == "replace":
            blocks[random.randrange(len(blocks))] = new_stmt
        elif action == "swap_expr":
            idx = random.randrange(len(blocks))
            if "=" in blocks[idx] and "\n" not in blocks[idx] and "==" not in blocks[idx]:
                lhs = blocks[idx].split("=", 1)[0].strip()
                blocks[idx] = f"{lhs} = {expr}"
            else:
                blocks[idx] = new_stmt
        elif action == "delete" and len(blocks) > 1:
            blocks.pop(random.randrange(len(blocks)))
        elif action == "scramble" and len(blocks) > 1:
            random.shuffle(blocks)
 
        return "\n".join(blocks)
 
    def evolve(self):
        extra_vocab = list(self.test_cases[0]["inputs"].keys())
        seen_codes = {item["code"] for item in self.beam}
        new_candidates = list(self.beam)
 
        for _ in range(self.frequency):
            if len(self.beam) >= 2 and random.random() < 0.25:
                p1, p2 = random.sample(self.beam, 2)
                raw_mut = self._crossover(p1, p2)
            else:
                parent = random.choice(self.beam)
                raw_mut = self.mutate(parent)
 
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
                })
                if res["all_passed"]:
                    break
 
        self.beam = new_candidates
        self._sync_best()
 
    def get_code(self) -> str:
        """Return the best evolved code as a clean script or callable `def` function."""
        if not self.as_function:
            return self.seed
 
        param_str = ", ".join(self.var_names)
        default_result = repr(self.test_cases[0]["inputs"].get("result", 0))
        lines = [f"def {self.func_name}({param_str}):", f"    result = {default_result}"]
 
        if "tmp" in self.seed:
            lines.append("    tmp = 0")
 
        body_lines = [f"    {line}" for line in self.seed.splitlines() if line.strip()]
        lines.extend(body_lines if body_lines else ["    pass"])
        lines.append("    return result")
        return "\n".join(lines)
def prompt_user_setup() -> tuple[list[dict], list[str], int, bool, str]:
    print("=== Evolutionary Code Synthesizer Setup ===")
    print("1. Enter input variables as a Python dict (e.g. {'a': 3, 'b': 4} or {'nums': [5, 1, 3]}):")
    raw_inputs = input("> ").strip()
    base_inputs = ast.literal_eval(raw_inputs) if raw_inputs else {"x": 2, "y": 3}
    if not isinstance(base_inputs, dict):
        raise ValueError("Inputs must be a Python dictionary, e.g. {'x': 2, 'y': 3}")
    base_inputs.setdefault("result", 0)
 
    print("\n2. Enter desired goal:")
    print("   - A literal value (e.g. 25 or hello)")
    print("   - OR a Python expression using your variables (e.g. a ** 2 + b * 2)")
    print("   - OR multi-line operations (type END on a new line when done):")
    first_line = input("> ").strip()
    if first_line.endswith(":") or "=" in first_line:
        lines = [first_line]
        while True:
            nxt = input("... ")
            if nxt.strip() == "END":
                break
            lines.append(nxt)
        goal_spec = "\n".join(lines)
    else:
        goal_spec = first_line
 
    print(f"\n3. Choose legal operations (comma-separated) from: {', '.join(Model.AVAILABLE_OPS)}")
    print("   (Press Enter for all)")
    raw_ops = input("> ").strip()
    allowed_ops = [op.strip() for op in raw_ops.split(",") if op.strip()] if raw_ops else list(Model.AVAILABLE_OPS)
 
    raw_freq = input("\n4. Mutations per generation [default 30]: ").strip()
    frequency = int(raw_freq) if raw_freq.isdigit() else 30
 
    raw_func = input("\n5. Format output as a callable function? (y/n) [default n]: ").strip().lower()
    as_function = raw_func in ("y", "yes")
    func_name = "evolved_func"
    if as_function:
        custom_name = input("   Function name [default evolved_func]: ").strip()
        if custom_name.isidentifier():
            func_name = custom_name
 
    test_cases = build_test_cases(goal_spec, base_inputs, num_cases=3)
    return test_cases, allowed_ops, frequency, as_function, func_name
 
if __name__ == "__main__":
    test_cases, allowed_ops, frequency, as_function, func_name = prompt_user_setup()
 
    print("\n--- Generated Verification Test Cases ---")
    for idx, tc in enumerate(test_cases, 1):
        print(f"Case {idx}: inputs={tc['inputs']} -> expected={tc['expected']!r}")
 
    model = Model(
        test_cases=test_cases,
        allowed_ops=allowed_ops,
        frequency=frequency,
        beam_width=4,
        as_function=as_function,
        func_name=func_name,
    )
 
    gen = 0
    try:
        while not model.all_passed:
            gen += 1
            model.evolve()
            print(f"\nGen {gen:03d} | Score: {model.best_score:.3f} | Outputs: {model.best_outputs}")
            if model.last_suggestions:
                print(f"   Hint: {model.last_suggestions[0]['hint']}")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
 
    print("\n" + "=" * 45)
    if model.all_passed:
        print(f"SOLVED in {gen} generations across all {len(test_cases)} test cases!")
    else:
        print(f"Stopped at generation {gen} (best score: {model.best_score:.3f}).")
    print(f"Evolved Output:\n\n{model.get_code()}")
