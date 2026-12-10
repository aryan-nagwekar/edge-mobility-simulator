"""Run the Tier A plain-assert checks without pytest."""
from pathlib import Path
from runpy import run_path
import sys


def main():
    """Execute and count every plain-assert Tier A test."""
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    count = 0
    for path in sorted((root / "tests" / "tier_a").glob("test_*.py")):
        for name, test in sorted(run_path(str(path)).items()):
            if name.startswith("test_") and callable(test):
                test()
                count += 1
    if not count:
        raise RuntimeError("no Tier A tests found")
    print("{} Tier A smoke tests passed".format(count))


if __name__ == "__main__":
    main()
