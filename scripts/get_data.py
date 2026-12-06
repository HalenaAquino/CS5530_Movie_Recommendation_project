# Downloads the MovieLens small dataset into data_raw/ and records its source.
# Run from anywhere:
#   python scripts/get_data.py
#   python scripts/get_data.py --force
import io
import json
import os
import sys
import urllib.request
import zipfile
from datetime import date

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_raw"))
CSV_FILES = ["movies.csv", "ratings.csv", "tags.csv", "links.csv"]

# Expected row counts from the MovieLens ml-latest-small README.
EXPECTED = {"movies.csv": 9742, "ratings.csv": 100836, "tags.csv": 3683}


def download():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Downloading", URL)
    request = urllib.request.Request(
        URL, headers={"User-Agent": "CS5530-Movie-Recommender/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for name in CSV_FILES:
            archive_name = "ml-latest-small/" + name
            with open(os.path.join(OUT_DIR, name), "wb") as output:
                output.write(archive.read(archive_name))
            print("Saved", name)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    force = "--force" in sys.argv
    have_files = all(
        os.path.exists(os.path.join(OUT_DIR, filename))
        for filename in CSV_FILES
    )

    source_path = os.path.join(OUT_DIR, "DATA_SOURCE.json")
    old = {}
    if os.path.exists(source_path):
        with open(source_path, encoding="utf-8") as source_file:
            old = json.load(source_file)

    access_date = old.get("access_date", "unknown (run with --force)")
    if force or not have_files:
        download()
        access_date = str(date.today())
    else:
        print("Files already exist in data_raw/; not downloading.")

    rows = {}
    for filename in CSV_FILES:
        file_path = os.path.join(OUT_DIR, filename)
        rows[filename] = len(pd.read_csv(file_path))
        expected = EXPECTED.get(filename)
        if expected is not None and rows[filename] != expected:
            print(
                "WARNING:",
                filename,
                "has",
                rows[filename],
                "rows; expected",
                expected,
            )

    print("Row counts:", rows)
    info = {"url": URL, "access_date": access_date, "rows": rows}
    with open(source_path, "w", encoding="utf-8") as source_file:
        json.dump(info, source_file, indent=2)


if __name__ == "__main__":
    main()
