#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the original EvalRag hello-world experiment."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parent / "hello_world" / "run.py"), run_name="__main__")
