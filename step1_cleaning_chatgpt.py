
import pandas as pd
import numpy as np
import re

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

input_file = "MLNN_assignment_data_2026A.xlsx"
output_file = "diabetes_cleaned.xlsx"

# Read without assuming the first row contains clean headers
df = pd.read_excel(input_file, header=None, dtype=object)

# Extract and clean column names
df.columns = (
    df.iloc[0]
    .astype(str)
    .str.strip()
)

df = df.iloc[1:].reset_index(drop=True)

# Standardise column names
df.columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

original_rows = len(df)

# Store original values for reporting
original = df.copy()

# --------------------------------------------------
# 2. DEFINE MISSING VALUE REPRESENTATIONS
# --------------------------------------------------

missing_values = {
    "", "?", "missing", "na", "n/a",
    "null", "none", "nan", "unknown"
}

# --------------------------------------------------
# 3. CLEAN NUMERICAL FEATURES
# --------------------------------------------------

numeric_columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

def clean_numeric(value):

    if pd.isna(value):
        return np.nan

    # Convert input to string and remove whitespace
    value = str(value).strip()

    # Handle missing representations
    if value.lower() in missing_values:
        return np.nan

    # Remove surrounding quotation marks
    value = value.strip('"').strip("'").strip()

    if value.lower() in missing_values:
        return np.nan

    # Handle words representing numerical zero
    if value.lower() == "zero":
        return 0.0

    # Convert decimal commas into decimal points
    # Example: 0,351 becomes 0.351
    if "," in value and "." not in value:
        value = value.replace(",", ".")

    # Extract the first valid numerical value.
    # This preserves numbers containing units.
    # Example: "116 mg/dL" becomes 116
    match = re.search(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
        value
    )

    if match:
        try:
            return float(match.group())
        except ValueError:
            return np.nan

    return np.nan


# Apply numerical cleaning
for column in numeric_columns:
    df[column] = df[column].apply(clean_numeric)

# --------------------------------------------------
# 4. HANDLE IMPOSSIBLE CLINICAL ZEROS
# --------------------------------------------------

# Zero is not a valid measurement for these features
zero_is_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

zero_replacements = {}

for column in zero_is_missing:

    zero_replacements[column] = int(
        (df[column] == 0).sum()
    )

    df.loc[df[column] == 0, column] = np.nan

# Note:
# Pregnancies = 0 is valid.
# DiabetesPedigreeFunction = 0 is not
# automatically removed.
# Age = 0 is not automatically removed here.

# --------------------------------------------------
# 5. NORMALISE OUTCOME COLUMN
# --------------------------------------------------

def clean_outcome(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    # Positive diabetes outcome
    positive_values = {
        "positive", "pos", "yes", "y",
        "true", "1", "1.0"
    }

    # Negative diabetes outcome
    negative_values = {
        "negative", "neg", "no", "n",
        "false", "0", "0.0"
    }

    # Unknown outcomes
    if value in missing_values:
        return np.nan

    if value in positive_values:
        return 1

    if value in negative_values:
        return 0

    # Attempt numerical conversion for other formats
    try:
        number = float(value.replace(",", "."))

        if number == 1:
            return 1

        if number == 0:
            return 0

    except ValueError:
        pass

    return np.nan


df["Outcome"] = df["Outcome"].apply(clean_outcome)

# --------------------------------------------------
# 6. REMOVE DUPLICATE RECORDS
# --------------------------------------------------

rows_before_duplicates = len(df)

df = df.drop_duplicates().reset_index(drop=True)

duplicates_removed = (
    rows_before_duplicates - len(df)
)

# --------------------------------------------------
# 7. GENERATE CLEANING SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("          DIABETES DATA CLEANING REPORT")
print("=" * 55)

print(f"\nOriginal records: {original_rows}")
print(f"Final records: {len(df)}")
print(f"Duplicate records removed: {duplicates_removed}")

print("\n--- Numerical Cleaning Summary ---")

for column in numeric_columns:

    before = original[column]
    after = df[column]

    # Count original non-empty values that are now missing
    missing_count = after.isna().sum()

    zero_count = zero_replacements.get(column, 0)

    print(f"\n{column}")
    print(f"  Missing after cleaning: {missing_count}")
    print(f"  Impossible zeros replaced: {zero_count}")
    print(f"  Numeric values available: {after.notna().sum()}")

print("\n--- Outcome Summary ---")

print(df["Outcome"].value_counts(dropna=False))

print("\n--- Remaining Missing Values ---")

print(df.isnull().sum())

# --------------------------------------------------
# 8. SAVE CLEANED DATASET
# --------------------------------------------------

df.to_excel(output_file, index=False)

print("\n" + "=" * 55)
print("Cleaning completed successfully!")
print(f"Cleaned dataset saved as: {output_file}")
print("=" * 55)
