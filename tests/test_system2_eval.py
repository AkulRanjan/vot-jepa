import json

from evals.system2_eval import TASKS, as_task, numbers, passes, plain
from services.agent.worker import TASK


def ok(summary="", **result):
    return {"task_id": "t", "status": "succeeded", "spoken_summary": summary, "result": result}


def test_checks():
    mortgage = {"expect": {"number": 1798.65, "tolerance": 1.0}}
    assert passes(mortgage, ok("About $1,798.65 a month.", answer=1798.65))
    assert not passes(mortgage, ok("About $1,900 a month."))
    assert not passes(mortgage, {**ok(answer=1798.65), "status": "failed"})
    author = {"expect": {"contains": [["garcia marquez"]]}}
    assert passes(author, ok("It was Gabriel García Márquez."))
    weekday = {"expect": {"contains": [["lunes", "monday"]]}}
    assert not passes(weekday, ok("Será martes.", answer="martes", code="names = ['lunes', 'martes']"))
    draft = {"expect": {"contains": [["mark"], ["sink"]], "result_field": "text"}}
    assert passes(draft, ok("I wrote it.", text="Hi Mark, the sink leaks."))
    assert not passes(draft, ok("Hi Mark, the sink leaks.", text="Hi Mark."))  # the draft itself must say it
    assert numbers("1,798.65 and -3 and 56.22") == [1798.65, -3.0, 56.22] and plain("Ñandú Ébano") == "nandu ebano"


def test_every_eval_task_is_a_valid_delegate_task_and_all_types_are_covered():
    items = [json.loads(line) for line in TASKS.read_text("utf-8").splitlines() if line.strip()]
    assert all(TASK.is_valid(as_task(it)) for it in items)
    assert {it["type"] for it in items} == {"compute", "lookup", "draft"}
    assert {it["language"] for it in items} == {"en-US", "es-US"}
