import pandas as pd

# Load dataset
df = pd.read_csv("Train.csv")

print("First 5 rows:\n")
print(df.head())

print("\nColumns:\n")
print(df.columns)

print("\nLabel Counts:\n")
print(df['label'].value_counts())