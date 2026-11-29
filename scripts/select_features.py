"""Rank features and tune the feature count on the inner validation folds."""

import sys
from pathlib import Path


if __name__ == "__main__":
    # Make the package importable from a checkout without an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from signal_peptide_prediction.select_features import main

    main()
