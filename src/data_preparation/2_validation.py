import pandas as pd
import pandera as pa  # Fix 1: Import pandera core directly to resolve exception attributes
from src.config.paths import INGESTION_PATH, VALIDATION_PATH

loan_schema = pa.DataFrameSchema(
    {
        "loan_id": pa.Column(int, pa.Check.ge(1), unique=True, nullable=False),
        # Fix 2: Changed from ge(1) to ge(0) because applicants with 0 dependents are common and valid!
        "no_of_dependents": pa.Column(int, pa.Check.ge(0), nullable=False),
        "education": pa.Column(str, pa.Check.isin(['Graduate', 'Not Graduate']), nullable=False),
        "self_employed": pa.Column(str, pa.Check.isin(["Yes", "No"]), nullable=False),
        "income_annum": pa.Column(int, pa.Check.ge(0), nullable=False),
        "loan_amount": pa.Column(int, pa.Check.ge(0), nullable=False),
        "loan_term": pa.Column(int, pa.Check.ge(0), nullable=False),
        "residential_assets_value": pa.Column(int, pa.Check.ge(0), nullable=False),
        "commercial_assets_value": pa.Column(int, pa.Check.ge(0), nullable=False),
        "luxury_assets_value": pa.Column(int, pa.Check.ge(0), nullable=False),
        "bank_asset_value": pa.Column(int, pa.Check.ge(0), nullable=False),
        "loan_status": pa.Column(str, pa.Check.isin(["Approved", "Rejected"]), nullable=False)
    },
    strict=False,
    coerce=True
)

def validate(df):
    try:
        string_cols = df.select_dtypes(include=['object']).columns
        df[string_cols] = df[string_cols].apply(lambda x: x.str.strip() if hasattr(x, 'str') else x)
        validate_df = loan_schema(df, lazy=True)
        print("Data Validation Successful")
        return validate_df
    except pa.errors.SchemaErrors as e:
        print("\nData validations errors found:")
        print(e.failure_cases)
        return df

if __name__ == "__main__":
    df = pd.read_csv(INGESTION_PATH)
    validated_df = validate(df)
    
    validated_df.to_csv(VALIDATION_PATH, index=False)
       