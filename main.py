"""
Smart Rockets: start here.

    python main.py                         window (F = fast mode, ESC = save and quit)
    python main.py --resume                continue from checkpoints/latest.npz
    python main.py --headless --gens 200   no window, one line per generation
    python main.py --world empty           empty world (no gravity, drag, obstacle)
    python main.py --help                  all options

The code lives in the smart_rockets/ package (see smart_rockets/__init__.py).
"""
from smart_rockets.cli import main

if __name__ == "__main__":
    main()
