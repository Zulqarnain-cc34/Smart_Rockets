import sys
from pathlib import Path

GAME = Path(__file__).resolve().parents[1]          # Smart_Rockets/
sys.path.insert(0, str(GAME))
