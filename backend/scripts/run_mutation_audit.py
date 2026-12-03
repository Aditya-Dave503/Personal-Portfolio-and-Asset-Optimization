"""
Isolated Source-Mutation Testing Audit across OptiWealth Core, Services & ML Modules.
Applies 16 deterministic mutants in temporary copies and runs the corresponding
pytest suites to measure exact Killed vs. Survived mutation scores.

Usage (from backend/):
    python scripts/run_mutation_audit.py
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO_BACKEND = Path(__file__).resolve().parents[1]

MUTATION_SPECS = [
    ("core/risk_math.py", "tests/test_risk_math.py", "if inv_amt <= 0:", "if inv_amt < 0:", "Boundary: inv_amt <= 0 -> < 0"),
    ("core/risk_math.py", "tests/test_risk_math.py", "if loss_amt > inv_amt:", "if loss_amt >= inv_amt:", "Boundary: loss_amt > inv_amt -> >="),
    ("core/risk_math.py", "tests/test_risk_math.py", "pct = (loss_amt / inv_amt) * HUNDRED", "pct = (loss_amt * inv_amt) * HUNDRED", "Arithmetic: / -> * in pct"),
    ("core/risk_math.py", "tests/test_risk_math.py", "amount = inv_amt * (loss_pct / HUNDRED)", "amount = inv_amt + (loss_pct / HUNDRED)", "Arithmetic: * -> + in amount"),
    ("core/security.py", "tests/test_unit_100pct_coverage.py", "return password_hash.verify(password, password_hash_value)", "return True", "Auth bypass: verify_password -> True"),
    ("core/security.py", "tests/test_unit_100pct_coverage.py", "return int(user_id)", "return 0", "Identity tamper: return user_id -> 0"),
    ("ml/inflation_calculator.py", "ml/tests/test_inflation_calculator.py", "return float((1.0 + float(nominal_return)) / (1.0 + float(inflation_rate)) - 1.0)", "return float(nominal_return) - float(inflation_rate)", "Fisher equation -> naive subtraction"),
    ("ml/inflation_calculator.py", "ml/tests/test_inflation_calculator.py", "if starting_capital < 0:", "if starting_capital <= 0:", "Boundary: starting_capital < 0 -> <="),
    ("ml/inflation_calculator.py", "ml/tests/test_inflation_calculator.py", "real_power = nominal_total / discount_factor", "real_power = nominal_total * discount_factor", "Arithmetic: / -> * in real_power"),
    ("ml/rebalancer.py", "ml/tests/test_rebalancer.py", "rebalance_needed = bool(round(max_drift, 6) >= threshold_pct)", "rebalance_needed = bool(round(max_drift, 6) > threshold_pct)", "Boundary: >= threshold -> > threshold"),
    ("ml/rebalancer.py", "ml/tests/test_rebalancer.py", "if trade_amount > 1.0:", "if trade_amount < 1.0:", "Sign: > 1.0 -> < 1.0 for BUY"),
    ("ml/rebalancer.py", "ml/tests/test_rebalancer.py", "drift_pp = (cur_w - tgt_w) * 100.0", "drift_pp = (cur_w + tgt_w) * 100.0", "Arithmetic: - -> + in drift_pp"),
    ("ml/regulatory_backtester.py", "ml/tests/test_full_coverage_and_mutations.py", "if violations <= green_max:", "if violations < green_max:", "Basel boundary: <= green_max -> < green_max"),
    ("ml/regulatory_backtester.py", "ml/tests/test_full_coverage_and_mutations.py", "elif violations <= yellow_max:", "elif violations < yellow_max:", "Basel boundary: <= yellow_max -> < yellow_max"),
    ("ml/tail_risk.py", "ml/tests/test_tail_risk.py", 'mvar = -(moments["mean"] + z_cf * moments["std"])', 'mvar = (moments["mean"] + z_cf * moments["std"])', "Sign flip in Modified VaR"),
    ("ml/tail_risk.py", "ml/tests/test_tail_risk.py", "if len(arr) < 4:", "if len(arr) < 2:", "Sample floor: < 4 -> < 2 in skewness/kurtosis"),
]


def run_audit() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_backend = Path(tmp) / "backend"
        ign = shutil.ignore_patterns("data", "__pycache__", ".pytest_cache", "saved_models")
        for sub in ("core", "ml", "tests", "services", "models", "schemas", "api", "questionnaire"):
            if (REPO_BACKEND / sub).exists():
                shutil.copytree(REPO_BACKEND / sub, tmp_backend / sub, ignore=ign)
        if (REPO_BACKEND / "main.py").exists():
            shutil.copy2(REPO_BACKEND / "main.py", tmp_backend / "main.py")

        env = {
            "DATABASE_URL": "sqlite:///:memory:",
            "JWT_SECRET_KEY": "mutation-audit-secret-key-32bytes!",
            "PATH": os.environ.get("PATH", ""),
        }
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        killed = 0
        survived = 0
        for idx, (mod_rel, test_rel, orig, mut, desc) in enumerate(MUTATION_SPECS, 1):
            mod_path = tmp_backend / mod_rel
            src = mod_path.read_text(encoding="utf-8")
            assert orig in src, f"Target not found in {mod_rel}: {orig}"
            mod_path.write_text(src.replace(orig, mut, 1), encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", test_rel, "-q", "--tb=no"],
                    cwd=str(tmp_backend),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                status = "KILLED" if proc.returncode != 0 else "SURVIVED"
                if status == "KILLED":
                    killed += 1
                else:
                    survived += 1
                print(f"M{idx:02d} [{status}] {mod_rel}: {desc}")
            finally:
                mod_path.write_text(src, encoding="utf-8")

        total = killed + survived
        score = (killed / total) * 100.0 if total else 0.0
        print(f"\nMutation Summary: {killed}/{total} killed ({score:.1f}% mutation score), {survived} survived.")
        return 0 if survived == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_audit())
