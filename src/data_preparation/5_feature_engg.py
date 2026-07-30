import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from src.config.paths import CLEANING_PATH,FEATURED_PATH

def feature_Data(df):
    df_fe = df.copy()

    binary_cols = ["self_employed"]
    for col in binary_cols:
        df_fe[col] = df_fe[col].map({"Yes": 1, "No": 0}).astype("Int64")

    df_fe['education'] = df_fe['education'].map({'Graduate': 1, 'Not Graduate': 0}).astype('int')
    df_fe['loan_status']=df_fe['loan_status'].map({'Approved' :1,'Rejected' : 0}).astype('int')

    df_fe['Total_Asset']=(df_fe['residential_assets_value'] + df_fe['commercial_assets_value'] +df_fe['luxury_assets_value'] + df_fe['bank_asset_value']).astype("Int64")

    df_fe = df_fe.drop(columns=['loan_id','residential_assets_value','commercial_assets_value','luxury_assets_value','bank_asset_value'])

    print(df_fe.head(10))
    print(df_fe.info())

    df_fe.to_csv(FEATURED_PATH,index=False)

    return df_fe

if __name__=='__main__':
    df=pd.read_csv(CLEANING_PATH)
    feature_Data(df)