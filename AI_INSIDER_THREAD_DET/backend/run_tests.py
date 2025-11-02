#!/usr/bin/env python3
"""
Test runner script for the Insider Threat Detection backend.
"""

import subprocess
import sys
import os
import argparse


def run_command(command, description):
    """Run a command and return the result."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print('='*60)
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    if result.stdout:
        print("STDOUT:")
        print(result.stdout)
    
    if result.stderr:
        print("STDERR:")
        print(result.stderr)
    
    if result.returncode != 0:
        print(f"❌ Command failed with return code: {result.returncode}")
        return False
    else:
        print(f"✅ Command completed successfully")
        return True


def main():
    parser = argparse.ArgumentParser(description='Run backend tests')
    parser.add_argument('--unit', action='store_true', help='Run unit tests only')
    parser.add_argument('--integration', action='store_true', help='Run integration tests only')
    parser.add_argument('--coverage', action='store_true', help='Run tests with coverage')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--fast', action='store_true', help='Skip slow tests')
    
    args = parser.parse_args()
    
    # Change to backend directory
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(backend_dir)
    
    print("🧪 Insider Threat Detection - Backend Test Runner")
    print(f"Working directory: {backend_dir}")
    
    # Build test command
    test_command = "python -m pytest"
    
    if args.unit:
        test_command += " -m unit"
    elif args.integration:
        test_command += " -m integration"
    
    if args.coverage:
        test_command += " --cov=src --cov-report=html --cov-report=term"
    
    if args.verbose:
        test_command += " -v -s"
    
    if args.fast:
        test_command += " -m 'not slow'"
    
    # Run tests
    success = run_command(test_command, "Running backend tests")
    
    # Run linting
    lint_success = run_command("python -m flake8 src/ app.py", "Running code linting")
    
    # Run type checking (if mypy is available)
    try:
        type_success = run_command("python -m mypy src/ app.py", "Running type checking")
    except FileNotFoundError:
        print("⚠️  mypy not found, skipping type checking")
        type_success = True
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print('='*60)
    print(f"Tests: {'✅ PASSED' if success else '❌ FAILED'}")
    print(f"Linting: {'✅ PASSED' if lint_success else '❌ FAILED'}")
    print(f"Type Checking: {'✅ PASSED' if type_success else '❌ FAILED'}")
    
    if not all([success, lint_success, type_success]):
        print("\n❌ Some checks failed!")
        sys.exit(1)
    else:
        print("\n✅ All checks passed!")


if __name__ == "__main__":
    main()
