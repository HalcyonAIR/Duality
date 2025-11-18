#!/usr/bin/env python3
"""
Simple test runner that works without pytest.
Runs all DRAI tests and reports results.
"""

import sys
import traceback
from pathlib import Path


def run_module_tests(module_path: str):
    """Import and run all test functions from a module."""
    print(f"\n{'='*70}")
    print(f"Running: {module_path}")
    print('='*70)

    try:
        # Import the module
        spec = __import__('importlib.util').util.spec_from_file_location(
            "test_module", module_path
        )
        module = __import__('importlib.util').util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Find all test classes and functions
        test_functions = []
        test_classes = []

        for name in dir(module):
            obj = getattr(module, name)
            if name.startswith("Test") and isinstance(obj, type):
                test_classes.append((name, obj))
            elif name.startswith("test_") and callable(obj):
                test_functions.append((name, obj))

        # Run test classes
        passed = 0
        failed = 0

        for class_name, test_class in test_classes:
            print(f"\n{class_name}:")
            instance = test_class()

            for method_name in dir(instance):
                if method_name.startswith("test_"):
                    method = getattr(instance, method_name)
                    try:
                        method()
                        print(f"  ✓ {method_name}")
                        passed += 1
                    except AssertionError as e:
                        print(f"  ✗ {method_name}: {e}")
                        failed += 1
                    except Exception as e:
                        print(f"  ✗ {method_name}: {type(e).__name__}: {e}")
                        failed += 1

        # Run standalone test functions
        for func_name, func in test_functions:
            try:
                func()
                print(f"  ✓ {func_name}")
                passed += 1
            except AssertionError as e:
                print(f"  ✗ {func_name}: {e}")
                failed += 1
            except Exception as e:
                print(f"  ✗ {func_name}: {type(e).__name__}: {e}")
                failed += 1

        return passed, failed

    except Exception as e:
        print(f"ERROR loading module: {e}")
        traceback.print_exc()
        return 0, 1


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("DRAI TEST SUITE")
    print("="*70)

    total_passed = 0
    total_failed = 0

    # Unit tests
    unit_tests = [
        "tests/unit/test_attractor.py",
        "tests/unit/test_resonance_layer.py",
    ]

    for test_file in unit_tests:
        if Path(test_file).exists():
            passed, failed = run_module_tests(test_file)
            total_passed += passed
            total_failed += failed
        else:
            print(f"\nWARNING: {test_file} not found")

    # Structured pattern tests
    structured_tests = "tests/test_structured_patterns.py"
    if Path(structured_tests).exists():
        print(f"\n{'='*70}")
        print(f"Running: {structured_tests}")
        print('='*70)

        try:
            with open(structured_tests) as f:
                code = f.read()
                exec(code, {"__name__": "__main__"})
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            total_failed += 1

    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Passed: {total_passed}")
    print(f"Failed: {total_failed}")

    if total_failed == 0:
        print("\n✓ ALL TESTS PASSED!")
        return 0
    else:
        print(f"\n✗ {total_failed} TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
