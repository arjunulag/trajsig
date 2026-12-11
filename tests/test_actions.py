import json

from trajsig.actions import classify_bash, classify_editor, tokenize


def call(i, name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}]}


def obs(i, text):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": text, "tool_calls": None}


def test_bash_classes():
    assert classify_bash("grep -rn foo /workspace") == "SEARCH"
    assert classify_bash("cd /workspace/x && ls") == "NAV"
    assert classify_bash("cd /workspace/x && python -m pytest tests/") == "RUN_TESTS"
    assert classify_bash("pip install -e .") == "INSTALL"
    assert classify_bash("python reproduce.py", "ok\n[Command finished with exit code 0]") == "RUN_SCRIPT_OK"
    assert classify_bash("python3 reproduce.py", "Traceback (most recent call last):\n  ...") == "RUN_SCRIPT_ERR"
    assert classify_bash("mypy foo.py") == "OTHER_BASH"


def test_editor_classes():
    assert classify_editor({"command": "view", "path": "/workspace/repo"}) == "VIEW_DIR"
    assert classify_editor({"command": "view", "path": "/workspace/repo/a.py"}) == "VIEW_FILE"
    assert classify_editor({"command": "create", "path": "/workspace/reproduce_error.py"}) == "CREATE_SCRIPT"
    assert classify_editor({"command": "create", "path": "/workspace/repo/new_module.py"}) == "CREATE_FILE"
    assert classify_editor({"command": "str_replace", "path": "/a.py"}) == "EDIT"


def test_tokenize_repeat_and_errors():
    msgs = [
        {"role": "system", "content": "x", "tool_calls": None},
        call(1, "str_replace_editor", command="view", path="/workspace/r"), obs(1, "dir"),
        call(2, "str_replace_editor", command="view", path="/workspace/r"), obs(2, "dir"),
        call(3, "execute_bash", command="python r.py"), obs(3, "Traceback (most recent call last):"),
        call(4, "str_replace_editor", command="str_replace", path="/workspace/r/a.py", old_str="a", new_str="b"),
        obs(4, "ok"),
        call(5, "execute_bash", command="python r.py"), obs(5, "fine"),
        call(6, "finish"),
    ]
    assert tokenize(msgs) == ["VIEW_DIR", "REPEAT", "RUN_SCRIPT_ERR", "EDIT", "RUN_SCRIPT_OK", "FINISH"]
