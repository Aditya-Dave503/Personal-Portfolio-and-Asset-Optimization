"""
Static Testing & Code Hygiene Gate.

Performs static inspection without executing application logic:
- Syntax & AST validity of every Python file in backend/ml/
- Zero bare `except:` blocks
- Zero mutable default arguments (`[]`, `{}`, `set()`)
- Zero leftover debugger calls (`breakpoint()`, `pdb.set_trace()`)
- Module docstrings present on all production ML modules
"""

import ast
from pathlib import Path


ML_DIR = Path(__file__).resolve().parent.parent
CORE_MODULES = [
    "crisis_simulator.py",
    "goal_simulator.py",
    "hrp_optimizer.py",
    "indian_market_data.py",
    "inflation_calculator.py",
    "ml_engine.py",
    "optimizer.py",
    "pipeline.py",
    "portfolio_optimizer.py",
    "predict.py",
    "rebalancer.py",
    "regime_model.py",
    "regulatory_backtester.py",
    "risk_profiler.py",
    "tail_risk.py",
    "train_model.py",
    "xai_explainer.py",
]


def test_static_ast_compilation_and_no_bare_except_or_mutable_defaults():
    py_files = sorted(ML_DIR.glob("*.py")) + sorted((ML_DIR / "tests").glob("*.py"))
    assert len(py_files) > 0

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        for node in ast.walk(tree):
            # 1. No bare `except:` handlers
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {py_file.name}:{node.lineno}"

            # 2. No mutable default arguments in functions
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_defaults = list(node.args.defaults) + [
                    d for d in node.args.kw_defaults if d is not None
                ]
                for default in all_defaults:
                    assert not isinstance(default, (ast.List, ast.Dict, ast.Set)), (
                        f"Mutable default arg in {py_file.name}:{node.name} line {node.lineno}"
                    )

            # 3. No leftover debugger breakpoints
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "breakpoint":
                    raise AssertionError(f"Leftover breakpoint() in {py_file.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "set_trace":
                    raise AssertionError(f"Leftover pdb.set_trace() in {py_file.name}:{node.lineno}")


def test_static_core_modules_have_docstrings():
    for module_name in CORE_MODULES:
        path = ML_DIR / module_name
        assert path.exists(), f"Missing core module: {module_name}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=module_name)
        docstring = ast.get_docstring(tree)
        assert docstring and len(docstring.strip()) > 10, f"Missing module docstring in {module_name}"
