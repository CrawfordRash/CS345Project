import sys
from pathlib import Path

# Make `import preprocess` work when pytest runs from the workspace root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
