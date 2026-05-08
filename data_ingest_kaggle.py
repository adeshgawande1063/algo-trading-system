import pandas as pd

# Path to your Kaggle file
input_file = "Data/NIFTY50_all.csv"

# Load CSV
df = pd.read_csv(input_file)

# Ensure Date is datetime
df["Date"] = pd.to_datetime(df["Date"])

# Select required columns
df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]

# Group by date and create synthetic index
index_df = df.groupby("Date").agg({
    "Open": "mean",
    "High": "mean",
    "Low": "mean",
    "Close": "mean",
    "Volume": "sum"
}).reset_index()

# Sort by ascending date
index_df = index_df.sort_values("Date")

# Save final index dataset
output_file = "data/nifty50_train.csv"
index_df.to_csv(output_file, index=False)

print(f"Saved -> {output_file}")
print(index_df.head())
print(index_df.tail())
