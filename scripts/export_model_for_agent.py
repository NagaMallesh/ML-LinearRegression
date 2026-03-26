import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.rent_prediction_model import RentPredictionModel


def export_model(csv_path: Path, output_path: Path) -> None:
    model = RentPredictionModel()
    model.load_data(str(csv_path))

    if not model.use_multi_features:
        raise ValueError("Expected multi-feature CSV data (6 columns including rent)")

    model.train_model(use_split=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.model.save_model(str(output_path), format="pickle")

    print("\nExport complete")
    print(f"Model file: {output_path.resolve()}")


def main() -> None:
    project_root = PROJECT_ROOT
    default_csv = project_root / "data" / "sample_data.csv"
    default_output = project_root.parent / "AI-RentePredictionAgent" / "models" / "rent_model.pkl"

    parser = argparse.ArgumentParser(description="Export trained rent model for AI-RentePredictionAgent")
    parser.add_argument("--csv", type=Path, default=default_csv, help="Training CSV path")
    parser.add_argument("--output", type=Path, default=default_output, help="Output pickle path")
    args = parser.parse_args()

    export_model(csv_path=args.csv, output_path=args.output)


if __name__ == "__main__":
    main()
