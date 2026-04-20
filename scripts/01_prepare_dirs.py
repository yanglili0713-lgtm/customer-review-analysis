from pathlib import Path


PROJECT_DIRS = [
    "data/raw",
    "data/processed",
    "data/splits",
    "data/eval",
    "outputs/figures",
    "outputs/reports",
    "outputs/predictions",
    "outputs/models",
    "notebooks",
    "scripts",
    "src/data",
    "src/features",
    "src/models",
    "src/analysis",
    "src/utils",
    "tests",
]


def main() -> None:
    root = Path(".")
    for rel_dir in PROJECT_DIRS:
        path = root / rel_dir
        path.mkdir(parents=True, exist_ok=True)
        print(f"[OK] ensured: {path}")

    init_files = [
        "src/__init__.py",
        "src/data/__init__.py",
        "src/features/__init__.py",
        "src/models/__init__.py",
        "src/analysis/__init__.py",
        "src/utils/__init__.py",
    ]

    for rel_file in init_files:
        file_path = root / rel_file
        if not file_path.exists():
            file_path.write_text("", encoding="utf-8")
            print(f"[OK] created: {file_path}")
        else:
            print(f"[SKIP] exists: {file_path}")


if __name__ == "__main__":
    main()