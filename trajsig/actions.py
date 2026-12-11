"""Turn one agent trajectory (a list of chat messages) into a list of action tokens."""
import json
import re

TOKENS = [
    "VIEW_DIR", "VIEW_FILE", "EDIT", "INSERT", "UNDO", "CREATE_SCRIPT", "CREATE_FILE",
    "RUN_SCRIPT_OK", "RUN_SCRIPT_ERR", "RUN_TESTS", "SEARCH", "NAV", "INSTALL",
    "OTHER_BASH", "REPEAT", "FINISH",
]

_SCRIPT_NAME = re.compile(r"(reproduc|test|check|verify|debug|example|demo)", re.I)
_TESTS = re.compile(r"\bpytest\b|-m\s+unittest|\bruntests?\b|\btox\b")
_PY_RUN = re.compile(r"\bpython3?\b|/python3?\b")
_SEARCH = re.compile(r"^(grep|find|which|rg|ag)\b|\|\s*grep\b")
_NAV = re.compile(r"^(cd|ls|cat|head|tail|tree|pwd|less|more|wc)\b")
_INSTALL = re.compile(r"\b(pip3?|apt(-get)?|conda)\s+install\b")
_ERROR = re.compile(r"Traceback \(most recent call last\)|\bError\b:|\[Command finished with exit code [1-9]")


def _first_word_chain(cmd):
    """The last command in an `a && b` chain is usually the one that matters."""
    parts = [p.strip() for p in re.split(r"&&|;", cmd) if p.strip()]
    return parts[-1] if parts else ""


def classify_bash(command, observation=""):
    cmd = (command or "").strip()
    if not cmd:
        return "OTHER_BASH"
    last = _first_word_chain(cmd)
    if _TESTS.search(cmd):
        return "RUN_TESTS"
    if _INSTALL.search(cmd):
        return "INSTALL"
    if _PY_RUN.search(last) and ("pytest" not in last):
        return "RUN_SCRIPT_ERR" if _ERROR.search(observation or "") else "RUN_SCRIPT_OK"
    if _SEARCH.search(last):
        return "SEARCH"
    if _NAV.search(last):
        return "NAV"
    return "OTHER_BASH"


def classify_editor(args):
    cmd = args.get("command", "")
    path = args.get("path", "") or ""
    if cmd == "view":
        base = path.rstrip("/").split("/")[-1]
        return "VIEW_FILE" if "." in base else "VIEW_DIR"
    if cmd == "str_replace":
        return "EDIT"
    if cmd == "insert":
        return "INSERT"
    if cmd == "undo_edit":
        return "UNDO"
    if cmd == "create":
        base = path.split("/")[-1]
        return "CREATE_SCRIPT" if _SCRIPT_NAME.search(base) else "CREATE_FILE"
    return "OTHER_BASH"


def tokenize(messages):
    """Return the list of action tokens for one trajectory.

    A call identical to the one just before it (same tool, same arguments) becomes REPEAT.
    """
    messages = list(messages)
    # map tool_call_id -> observation text
    obs = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            obs[m["tool_call_id"]] = str(m.get("content") or "")
    tokens, prev_sig = [], None
    for m in messages:
        calls = m.get("tool_calls")
        if m.get("role") != "assistant" or calls is None:
            continue
        for c in calls:
            name = c["function"]["name"]
            raw = c["function"]["arguments"] or "{}"
            sig = (name, raw)
            if sig == prev_sig:
                tokens.append("REPEAT")
                continue
            prev_sig = sig
            try:
                args = json.loads(raw)
            except json.JSONDecodeError:
                args = {}
            if name == "finish":
                tokens.append("FINISH")
            elif name == "str_replace_editor":
                tokens.append(classify_editor(args))
            elif name == "execute_bash":
                tokens.append(classify_bash(args.get("command", ""), obs.get(c.get("id"), "")))
            else:
                tokens.append("OTHER_BASH")
    return tokens
