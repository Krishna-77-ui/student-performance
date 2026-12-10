"""ONE-CLICK LAUNCHER.  Just run this file:   python run.py   (or press the Run button in VS Code)

It installs any missing package automatically and then opens the web app in your browser.
Nothing to download, nothing to train - the dataset and trained models are included.
"""
import importlib.util
import subprocess
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# module name -> (pip requirement, minimum version or None)
REQUIRED = {
    "streamlit": ("streamlit>=1.35", (1, 35)),
    "pandas": ("pandas>=1.5", (1, 5)),
    "numpy": ("numpy>=1.23", None),
    "sklearn": ("scikit-learn>=1.2", (1, 2)),
    "matplotlib": ("matplotlib>=3.5", None),
    "joblib": ("joblib>=1.2", None),
}
DIST_NAME = {"sklearn": "scikit-learn"}


def _version(mod):
    try:
        raw = metadata.version(DIST_NAME.get(mod, mod))
        return tuple(int(p) for p in raw.split(".")[:2] if p.isdigit())
    except Exception:
        return None


def packages_to_install():
    need = []
    for mod, (spec, minimum) in REQUIRED.items():
        if importlib.util.find_spec(mod) is None:
            need.append(spec)
        elif minimum:
            v = _version(mod)
            if v is not None and v < minimum:
                need.append(spec)
    return need


def main():
    need = packages_to_install()
    if need:
        print("Installing missing packages (one time only):", ", ".join(need))
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *need])
        except subprocess.CalledProcessError:
            print("\nCould not install automatically. Run this in the terminal and try again:\n"
                  f"    {sys.executable} -m pip install -r requirements.txt")
            sys.exit(1)

    # Streamlit asks for an e-mail on its very first start and waits for input; skip that.
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('[general]\nemail = ""\n')

    print("\nStarting the app - your browser will open automatically.")
    print("(If the models were trained with a different scikit-learn version, the first start "
          "re-trains them, about 1-2 minutes. After that it starts instantly.)")
    print("Press Ctrl+C in this window to stop.\n")
    try:
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(HERE / "app.py")], cwd=HERE)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
