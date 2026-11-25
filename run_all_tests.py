"""Unified test runner for Stage 3 independent audit suite."""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_suite():
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(PROJECT_ROOT / "tests"), pattern="test_*.py")
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "="*70)
    print(f"AUDIT TEST SUMMARY: Ran {result.testsRun} tests.")
    print(f"Failures: {len(result.failures)}, Errors: {len(result.errors)}")
    print("="*70)
    
    return result

if __name__ == "__main__":
    res = run_suite()
    sys.exit(0 if res.wasSuccessful() else 1)
