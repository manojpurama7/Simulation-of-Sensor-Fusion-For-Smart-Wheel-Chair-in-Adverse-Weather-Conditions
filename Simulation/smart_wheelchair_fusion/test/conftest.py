"""Lets pytest find the package when it is run from any folder of the source tree."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
