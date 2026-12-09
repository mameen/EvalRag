#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the LangGraph-backed retrieval experiment."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).parent / "framework_comparison" / "langgraph_rag" / "run.py"),
        run_name="__main__",
    )
