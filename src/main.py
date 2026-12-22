"""Interactive menu for the churn-platform workflow."""

import subprocess
import sys

from .config import PREDICTION_CSV, PROJECT_ROOT
from .data import load_customer_csv
from .generate_report import generate_report
from .model_codes import MODELS
from .predict import predict_batch
from .prepare_preprocessor import prepare_preprocessor
from .train import train_models

def choose_model() -> str | None:
    """Choose all models, a single model, or return to the main menu."""
    names = ["all", *MODELS]
    print("\nModels to train")
    for number, name in enumerate(names, start=1):
        print(f"{number}. {'All models' if name == 'all' else name}")
    print("0. Back")
    choices = {str(number): name for number, name in enumerate(names, start=1)}
    while True:
        choice = input("Choose a model: ").strip()
        if choice == "0":
            return None
        if choice in choices:
            return choices[choice]
        print("Choose one of the listed numbers.")


def open_streamlit() -> None:
    """Launch Streamlit using the same Python environment as the CLI."""
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/churn_app.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def predict_customers() -> None:
    """Score the customers in the project's prediction CSV."""
    customers = load_customer_csv(PREDICTION_CSV)
    print(predict_batch(customers).to_string(index=False))


def main() -> None:
    """Let the user choose tasks without command-line arguments."""
    while True:
        print(
            "\nChurn Platform\n"
            "1. Split data and prepare the preprocessor\n"
            "2. Train models\n"
            "3. Generate comparison report\n"
            "4. Predict customers from prediction.csv\n"
            "5. Open Streamlit\n"
            "0. Exit"
        )
        try:
            choice = input("Choose an option: ").strip()
            if choice == "0":
                return
            if choice == "1":
                prepare_preprocessor()
            elif choice == "2":
                model = choose_model()
                if model is not None:
                    train_models(model)
            elif choice == "3":
                generate_report()
            elif choice == "4":
                predict_customers()
            elif choice == "5":
                open_streamlit()
            else:
                print("Choose one of the listed numbers.")
        except EOFError:
            return
        except KeyboardInterrupt:
            print()
            return
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
