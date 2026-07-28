from pathlib import Path
import os

# Root of the project
BASE_DIR = Path(__file__).resolve().parents[2]

# Dataset directories
DATASET_DIR = BASE_DIR / "datasets"
RAW_DATA_PATH = DATASET_DIR / "loan_approval_dataset.csv"

# Data preparation
DATA_PREP_DIR = DATASET_DIR / "processed"
INGESTION_PATH = DATA_PREP_DIR / "raw_ingested.csv"
VALIDATION_PATH = DATA_PREP_DIR / "validated.csv"
EDA_PATH = DATA_PREP_DIR / "eda.csv"
CLEANING_PATH = DATA_PREP_DIR / "cleaned.csv"
FEATURED_PATH = DATA_PREP_DIR / "featured.csv"
PREPROCESSED_TRAIN_PATH = DATA_PREP_DIR / "train.csv"
PREPROCESSED_TEST_PATH = DATA_PREP_DIR / "test.csv"