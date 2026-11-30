# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Copyright (c) 2024 DarbotLabs. (LMTuner modifications)
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import argparse
import io
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest

from olive.cli.copilot import CopilotCommand

# pylint: disable=protected-access


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("_suggest_optimization", ("llama",)),
        ("_show_best_practices", ()),
        ("_show_example", ("optimize",)),
        ("_show_example", ("quantize",)),
    ],
)
def test_copilot_output_is_cp1252_compatible(method, args):
    command = CopilotCommand(argparse.ArgumentParser(), SimpleNamespace())
    output_bytes = io.BytesIO()
    output = io.TextIOWrapper(output_bytes, encoding="cp1252")

    with redirect_stdout(output):
        getattr(command, method)(*args)
    output.flush()

    output_bytes.getvalue().decode("cp1252")


def test_copilot_optimize_example_uses_registered_options(capsys):
    command = CopilotCommand(argparse.ArgumentParser(), SimpleNamespace())

    command._show_example("optimize")

    output = capsys.readouterr().out
    assert "--enable_search" not in output
    assert "CUDAExecutionProvider" in output


def test_copilot_quantize_example_uses_registered_algorithm(capsys):
    command = CopilotCommand(argparse.ArgumentParser(), SimpleNamespace())

    command._show_example("quantize")

    assert "--algorithm quantization" not in capsys.readouterr().out
