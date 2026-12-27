"""Проверка запуска этапов конвейера без привязки к ОС."""

import sys
from types import SimpleNamespace

import run_all


def test_stage_uses_current_python(monkeypatch):
    """Дочерний этап наследует интерпретатор run_all.py в активном venv."""
    вызов = {}

    class ЖурналЗаглушка:
        def писать(self, строка=""):
            pass

    def fake_run(команда, cwd, env):
        вызов["команда"] = команда
        вызов["cwd"] = cwd
        вызов["env"] = env
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_all.subprocess, "run", fake_run)
    этап = {"имя": "Тестовый этап", "скрипт": "clean_data.py"}

    статус, _ = run_all.запустить_этап(этап, ЖурналЗаглушка(), env={"TEST": "1"})

    assert статус == "ok"
    assert вызов["команда"] == [
        sys.executable,
        str(run_all.PROJECT_ROOT / "src" / "clean_data.py"),
    ]
    assert вызов["cwd"] == run_all.PROJECT_ROOT
    assert вызов["env"] == {"TEST": "1"}
