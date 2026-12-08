import os
import sys

# Make ``src`` importable when pytest is invoked from the backend directory.
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)
