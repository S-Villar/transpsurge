#!/usr/bin/env python
"""
Test script to verify the kernel environment is working.
Run this in a Jupyter notebook cell to test.
"""
import sys
import os

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("\nEnvironment check:")
print("-" * 60)

# Check numpy
try:
    import numpy
    print(f"✓ numpy {numpy.__version__}")
except ImportError as e:
    print(f"✗ numpy: {e}")

# Check pandas
try:
    import pandas
    print(f"✓ pandas {pandas.__version__}")
except ImportError as e:
    print(f"✗ pandas: {e}")

# Check matplotlib
try:
    import matplotlib
    print(f"✓ matplotlib {matplotlib.__version__}")
except ImportError as e:
    print(f"✗ matplotlib: {e}")

# Check MDSplus (requires module to be loaded)
try:
    import MDSplus
    print("✓ MDSplus available")
except ImportError as e:
    print(f"✗ MDSplus: {e}")
    print("  Note: Load module with: module load mdsplus/7.142.81")

# Check toksearch
try:
    from toksearch.signal.mds import MdsTreePath, MdsSignal
    print("✓ toksearch available")
except ImportError as e:
    print(f"✗ toksearch: {e}")

print("\n" + "=" * 60)
print("If MDSplus shows an error, make sure to:")
print("  1. Load module: module load mdsplus/7.142.81")
print("  2. Restart the kernel")
print("=" * 60)
