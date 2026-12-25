"""
run_gui.py
===========
Uygulamayı başlatır.

    python run_gui.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from gui.app import main

if __name__ == "__main__":
    main()