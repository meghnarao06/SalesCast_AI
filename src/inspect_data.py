import pandas as pd
from pathlib import Path

# Build the exact path to SalesCast_AI/data/raw automatically
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw"

# Find all files ending in .csv inside data/raw (sorted alphabetically)
files = sorted(DATA_PATH.glob("*.csv"))

print("LOOKING IN FOLDER:", DATA_PATH)
print("CSV FILES FOUND:", len(files))

for file in files:
    df = pd.read_csv(file, nrows=5)
    print("\n------------------------------")
    print("FILE:", file.name)
    print("COLUMNS:", list(df.columns))
    print("SAMPLE DATA:")
    print(df.head(3))