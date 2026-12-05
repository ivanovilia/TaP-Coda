#!/usr/bin/env python3
"""
Быстрый запуск проверки стартового слова "Koda" с микрофона ПК.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "koda_wakeword"))
from koda_wakeword.test_wakeword import main

if __name__ == "__main__":
    main()
