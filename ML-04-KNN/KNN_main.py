"""Project entry point matching the ML-04-KNN reference folder convention."""

from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent / "_code"
sys.path.insert(0, str(CODE_DIR))

from main import main


if __name__ == "__main__":
    main()
