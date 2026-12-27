from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def average_overlap_dir(subdir: str, out_csv: str) -> None:
    folder = BASE_DIR / subdir
    data_all_values = np.zeros((12, 12), dtype=float)
    df = None
    for i in range(1, 10):
        df = pd.read_csv(folder / f"{i}.csv").set_index("Unnamed: 0")
        data_all_values += df.values
    data_all_values /= 9.0
    out_df = pd.DataFrame(data_all_values, index=df.index, columns=df.columns)
    out_df.to_csv(BASE_DIR / out_csv)


if __name__ == "__main__":
    average_overlap_dir("marker_overlap", "full_result_marker_overlap.csv")
    average_overlap_dir("deg_overlap", "full_result_deg_overlap.csv")
