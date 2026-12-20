import sys
from pathlib import Path

# Make the repo root importable (e.g. `import env.smoke_test`) regardless of pytest invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
