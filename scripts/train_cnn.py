"""Train the optional 1D CNN and evaluate the independent benchmark."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from signal_peptide_prediction.train_cnn import main
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise SystemExit("Install the CNN dependency with python -m pip install -e '.[cnn]'.") from None

    main()
