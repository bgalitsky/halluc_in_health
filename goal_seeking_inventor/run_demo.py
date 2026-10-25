"""Run all examples from any working directory with one Python command."""
import os
from pathlib import Path

from goal_inventor.__main__ import main


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    os.chdir(root)
    main(["run","--cases","all","--source-manifest","data/source_cases.json","--out","results"])
    main(["datasets","--cases","all","--rows","1000","--out","datasets"])
