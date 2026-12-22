"""Stage XGBoost 3.1.2 for a Flet iOS Simulator build (the iOS twin of package_android_xgboost.py).

Android ships XGBoost 3.1.2. Without it the engine falls back to scikit-learn's
GradientBoosting, and the driver weights behind the Decision Tree tab differ from
Android. tools/build_ios.sh builds libxgboost.dylib for the iOS Simulator and runs
this script, which copies the Python package and the library into src/xgboost
(git-ignored, removed again after the build).
"""

import argparse
from pathlib import Path
import shutil

VERSION = "3.1.2"


def patch(path, old, new):
    code = path.read_text(encoding="utf-8")
    if code.count(old) != 1:
        raise SystemExit(f"XGBoost {VERSION} changed: review the iOS patch for {path.name}.")
    path.write_text(code.replace(old, new), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="XGBoost checkout with an iOS lib/libxgboost.dylib")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    package = args.checkout / "python-package" / "xgboost"
    library = args.checkout / "lib" / "libxgboost.dylib"
    if (package / "VERSION").read_text().strip() != VERSION or not library.is_file():
        parser.error(f"Build XGBoost {VERSION} for the iOS Simulator before staging it.")

    target = root / "src" / "xgboost"
    if target.exists():
        raise SystemExit(f"{target} already exists (an Android staging?). Remove it first.")
    shutil.copytree(package, target, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(args.checkout / "LICENSE", target / "LICENSE")
    (target / "lib").mkdir()
    shutil.copyfile(library, target / "lib" / library.name)

    # On iOS sys.platform is "ios" (or "darwin" on older Pythons): load the .dylib.
    patch(
        target / "libpath.py",
        '    elif sys.platform == "darwin":',
        '    elif sys.platform in ("darwin", "ios"):',
    )
    # If the library cannot load, raise ImportError so the engine falls back to
    # GradientBoosting (as it does without XGBoost) instead of failing the analysis.
    patch(
        target / "core.py",
        "        raise XGBoostError(\n            f\"\"\"\nXGBoost Library ({libname}) could not be loaded.",
        "        raise ImportError(\n            f\"\"\"\nXGBoost Library ({libname}) could not be loaded.",
    )
    patch(
        target / "libpath.py",
        "        raise XGBoostLibraryNotFound(msg)",
        "        raise ImportError(msg)",
    )
    print(f"Staged XGBoost {VERSION} in {target}")


if __name__ == "__main__":
    main()
