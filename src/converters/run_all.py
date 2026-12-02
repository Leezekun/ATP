"""Run all dataset converters and emit unified JSONL files.

Output:
  unified/{af,apb,ww}.{train,val,test}.jsonl
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import convert_aftraj
import convert_apb
import convert_whoandwhen


def main():
    print("\n" + "="*60)
    print("Running 3 converters → unified/")
    print("="*60)

    print("\n[1/3] AFTraj")
    af = convert_aftraj.run()

    print("\n[2/3] APB")
    apb = convert_apb.run()

    print("\n[3/3] Who&When")
    ww = convert_whoandwhen.run()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for tag, cnt in [("af", af), ("apb", apb), ("ww", ww)]:
        total = sum(cnt.values())
        print(f"  {tag}: {dict(cnt)} (total={total})")


if __name__ == "__main__":
    main()
