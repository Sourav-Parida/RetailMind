"""Interactive menu for the Phase 2 vision workflow."""

from collections import Counter
import subprocess
import sys

from .config import PROJECT_ROOT
from .data import prepare_manifest
from .model_codes import MODELS
from .train import train_models
from .generate_report import generate_report
from .model_codes.d8_gradcam_run import save_examples

def choose_model() -> str | None:
    """Choose all models, one model, or return to the main menu."""
    names = ("all", *MODELS)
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
    """Launch Streamlit using the same Python environment as the menu."""
    command = [sys.executable, "-m", "streamlit", "run", "app/vision_app.py"]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    """Let the user choose Phase 2 tasks without command-line arguments."""
    while True:
        print(
            "\nProduct Vision\n"
            "1. Prepare catalog split\n"
            "2. Train models\n"
            "3. Export individual model reports\n"
            "4. Generate Grad-CAM examples\n"
            "5. Open Streamlit\n"
            "0. Exit"
        )
        try:
            choice = input("Choose an option: ").strip()
            if choice == "0":
                return
            if choice == "1":
                print("Catalog split:", dict(Counter(row.split for row in prepare_manifest())))
            elif choice == "2":
                model = choose_model()
                if model is not None:
                    train_models(model)
            elif choice == "3":
                generate_report()
            elif choice == "4":
                save_examples()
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
            print(f"Error: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
