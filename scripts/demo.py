"""Run the offline signal peptide demo."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from signal_peptide_prediction.demo import main

    main()
