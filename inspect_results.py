
import os
import pandas as pd

results_dir = "artifacts/results"

for root, dirs, files in os.walk(results_dir):
    for file in files:
        if file.endswith(".csv"):
            path = os.path.join(root, file)

            print("\n" + "=" * 60)
            print("FILE:", path)

            try:
                df = pd.read_csv(path)
                print("Columns:", df.columns.tolist())
                print("Shape:", df.shape)
                print(df.head(3).to_string(index=False))
            except Exception as e:
                print("Error:", e)
