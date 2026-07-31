import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from  sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from src.config.paths  import PREPROCESSED_TRAIN_PATH,MODEL_PATH

# Columns that need scaling - must use integer indices for KServe compatibility
# (KServe sends raw numpy arrays, not DataFrames)
NUMERIC_COLS=['income_annum','loan_amount','loan_term','cibil_score']

def train_data(df):
    X_train = df.drop(columns=['loan_status'])
    y_train =df['loan_status']

    # Get integer indices for numeric columns (required for KServe numpy input)
    numeric_indices = [X_train.columns.get_loc(col) for col in NUMERIC_COLS]

    processor = ColumnTransformer(
        transformers=[('scaler' ,StandardScaler(),numeric_indices)],
        remainder='passthrough'
    )
    pipeline =Pipeline([
        ('preprocessor' ,processor),
        ('classifier' ,DecisionTreeClassifier(max_depth=10,random_state=42))
    ])

    print("Training the model...")
    pipeline.fit(X_train,y_train)
    print("Training Completed")

    joblib.dump(pipeline , MODEL_PATH)

    return True

if __name__ =='__main__':
    df_train = pd.read_csv(PREPROCESSED_TRAIN_PATH)
    train_data(df_train)