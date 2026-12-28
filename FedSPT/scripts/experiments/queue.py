#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root
from fedspt.orchestration.queue import main
if __name__ == "__main__":
    sys.exit(main(argv_with_root()))
