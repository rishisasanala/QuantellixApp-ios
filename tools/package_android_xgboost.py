"""Stage desktop XGBoost 3.1.2 for a Flet Android arm64 build."""

import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="XGBoost checkout with an Android arm64 lib/libxgboost.so")
    parser.add_argument("strip", type=Path, help="Android NDK llvm-strip")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    package = args.checkout / "python-package" / "xgboost"
    library = args.checkout / "lib" / "libxgboost.so"
    if (package / "VERSION").read_text().strip() != "3.1.2" or not library.is_file():
        parser.error("Build XGBoost 3.1.2 for Android arm64 before staging it.")

    target = root / "src" / "xgboost"
    shutil.copytree(package, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(args.checkout / "LICENSE", target / "LICENSE")
    libpath = target / "libpath.py"
    upstream = (package / "libpath.py").read_text()
    libpath.write_text(upstream.replace(
        "    if not lib_path and not is_sphinx_build():",
        '    if sys.platform == "android":\n'
        '        lib_path.append("libxgboost.so")\n\n'
        "    if not lib_path and not is_sphinx_build():",
    ))

    jni = root / "build/flutter/android/app/src/main/jniLibs/arm64-v8a"
    jni.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.strip, "--strip-unneeded", "-o", jni / library.name, library], check=True)


if __name__ == "__main__":
    main()
