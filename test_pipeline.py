
from src.data_loader import load_csv
from src.data_validator import validate_and_prepare_data
from src.preprocessing import preprocess_data


# STEP 1: Load dataset

file_path = "data/raw/Chhattisgarh_electricity demand.csv"

print("\nSTEP 1: LOADING DATASET")

df = load_csv(file_path)

print("Original dataset shape:", df.shape)
print(df.head())


# STEP 2: Validate dataset

print("\nSTEP 2: VALIDATING DATASET")

date_column = "date"
target_column = "2m_temperature_mean"

cleaned_data, validation_report = validate_and_prepare_data(
    df=df,
    date_column=date_column,
    target_column=target_column,
    frequency="D",
    duplicate_method="mean"
)

print("\nVALIDATION REPORT")

for key, value in validation_report.items():
    print(f"{key}: {value}")


# STEP 3: Preprocess dataset

print("\nSTEP 3: PREPROCESSING DATASET")

processed_data, preprocessing_report = preprocess_data(
    data=cleaned_data,
    target_column=target_column,
    missing_method="time"
)

print("\nPREPROCESSING REPORT")

for key, value in preprocessing_report.items():
    print(f"{key}: {value}")


# STEP 4: Save processed dataset

output_path = "data/processed/preprocessed_data.csv"

processed_data.to_csv(output_path)

print("\nSTEP 4: SAVING DATA")

print("Processed dataset saved at:", output_path)

print("\nFinal dataset shape:", processed_data.shape)

print("\nDATA VALIDATION AND PREPROCESSING COMPLETED!")
