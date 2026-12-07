"""Teacher hook fields must survive the configuration load.

Regression guard: the mapping form of ``teachers.yaml`` (the form the shipped
configuration actually uses) built ``TeacherConfig`` from a fixed argument
list that silently dropped ``start_command``, ``stop_command`` and
``health_url``.  In ``external`` mode those hooks are the only way the panel
can stop a teacher before training, so dropping them turned a configured
stop into a manual step with no warning.
"""

from __future__ import annotations

import json
from pathlib import Path

from cooperative_distillation.config import load_config


YAML = """\
experiment:
  id: hook-test
teachers:
  teacher_a:
    label: External A
    base_url: "http://127.0.0.1:8080/v1"
    port: 8080
    start_command: START_A
    stop_command: STOP_A
    health_url: http://127.0.0.1:8080/health
  teacher_b:
    label: External B
    base_url: "http://127.0.0.1:8081/v1"
    port: 8081
"""


def test_mapping_form_preserves_start_stop_and_health(tmp_path=None):
    root = Path(str(tmp_path)) if tmp_path else None
    import tempfile
    directory = root or Path(tempfile.mkdtemp())
    config_path = directory / "teachers.yaml"
    config_path.write_text(YAML, encoding="utf-8")
    config = load_config(config_path)
    teacher_a = config.teacher("teacher_a")
    assert teacher_a is not None
    assert teacher_a.start_command == "START_A"
    assert teacher_a.stop_command == "STOP_A"
    assert teacher_a.health_url == "http://127.0.0.1:8080/health"


def test_list_form_preserves_the_same_fields(tmp_path=None):
    import tempfile
    directory = Path(str(tmp_path)) if tmp_path else Path(tempfile.mkdtemp())
    payload = {
        "experiment": {"id": "hook-test"},
        "teachers": [
            {"role": "teacher_a", "base_url": "http://127.0.0.1:8080/v1",
             "start_command": "START_A", "stop_command": "STOP_A",
             "health_url": "http://127.0.0.1:8080/health"},
        ],
    }
    config_path = directory / "teachers.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(config_path)
    teacher_a = config.teacher("teacher_a")
    assert teacher_a is not None
    assert teacher_a.start_command == "START_A"
    assert teacher_a.stop_command == "STOP_A"
    assert teacher_a.health_url == "http://127.0.0.1:8080/health"


def test_absent_hooks_default_to_empty(tmp_path=None):
    import tempfile
    directory = Path(str(tmp_path)) if tmp_path else Path(tempfile.mkdtemp())
    config_path = directory / "teachers.yaml"
    config_path.write_text(
        "teachers:\n  teacher_a:\n    base_url: \"http://127.0.0.1:8080/v1\"\n",
        encoding="utf-8")
    teacher_a = load_config(config_path).teacher("teacher_a")
    assert teacher_a is not None
    assert teacher_a.start_command == ""
    assert teacher_a.stop_command == ""
    assert teacher_a.health_url == ""
