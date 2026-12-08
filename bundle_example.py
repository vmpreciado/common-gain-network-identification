"""Bundle the eight-day example for offline extraction from the technical companion."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent / "evidence" / "witness"
TAG = "n20_regular_b0.40_k1_g4_r0"
README = """Eight-day, 20-node recording. Python 3 and NumPy are required.
After extracting this archive, run
  python3 verify_witness.py --cache recordings --graphs alternatives --output replay.csv
  python3 margin_check.py --cache recordings --graphs alternatives --output capped-replay.csv

recordings/ stores sufficient statistics computed only from the output samples,
gain schedule, and discovery omissions. alternatives/ stores the complete
nonnegative candidate matrix and two fitted forcing roots. Column j, row i of
the matrix represents j -> i. The reported node indices start at one.
verified.csv and capped-example.csv are the expected results. The cap analysis
constructs the second complete matrix from the first, retaining the designated edge. The residual tests accept below one.
The raw generator uses seed [310794,4,0] and the regular topology instance 4.
"""


def main():
    files = [
        "verify_witness.py",
        "margin_check.py",
        "verified.csv",
        "capped-example.csv",
        f"recordings/{TAG}.npz",
        f"alternatives/{TAG}.npz",
    ]
    with ZipFile(ROOT / "eight-day-witness.zip", "w") as target:
        for name in ["README.txt", *files]:
            info = ZipInfo(name, date_time=(2026, 12, 8, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            data = (
                README.encode() if name == "README.txt" else (ROOT / name).read_bytes()
            )
            target.writestr(info, data)


if __name__ == "__main__":
    main()
