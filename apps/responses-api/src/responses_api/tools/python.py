from __future__ import annotations

import contextlib
import io
import textwrap
from dataclasses import dataclass
from typing import Any, Dict

from responses_api.core.types import (
    CodeInterpreterCallItem,
    CodeInterpreterOutputLogs,
)


@dataclass
class PythonResult:
    code: str
    logs: str


class PythonTool:
    def __init__(self) -> None:
        self._globals: Dict[str, Any] = {}

    def run(self, code: str) -> PythonResult:
        stream = io.StringIO()
        parsed = textwrap.dedent(code)
        local_vars: Dict[str, Any] = {}
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(
            stream
        ):
            exec(parsed, self._globals, local_vars)
        output = stream.getvalue().strip()
        return PythonResult(code=parsed, logs=output)

    def to_response_item(
        self, call_id: str, result: PythonResult
    ) -> CodeInterpreterCallItem:
        return CodeInterpreterCallItem(
            type="code_interpreter_call",
            id=call_id,
            status="completed",
            code=result.code,
            outputs=[
                CodeInterpreterOutputLogs(type="logs", logs=result.logs or "")
            ],
        )
