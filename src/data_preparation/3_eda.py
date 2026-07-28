import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src.config.paths import VALIDATION_PATH,EDA_PATH

def eda(df):
    #Basic Info
    print("Basic Descriptions: ")
    print(df.describe(include='all'))

    plt.figure(figsize=(8, 6))
    sns.histplot(df[' no_of_dependents'],bins=30,kde=True)
    plt.title('No of Dependents')
    plt.xlabel('Dependent')
    plt.ylabel('Frequency')
    plt.show()

    plt.figure(figsize=(6, 4))
    sns.countplot(x=' self_employed', data=df)
    plt.title('Employment')
    plt.xlabel('Employment')
    plt.ylabel('Count')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.boxplot(x=' loan_amount', y=' income_annum', data=df)
    plt.title('Loan Amount by income annum')
    plt.xlabel('Loan Amount')
    plt.ylabel('Income per Annum')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=' income_annum',y=' loan_term',data=df)
    plt.title('Income Per Annum by Loan Duration')
    plt.xlabel('Income Per Annum')
    plt.ylabel('Loan Duration')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=' self_employed',y=' cibil_score',data=df)
    plt.title('Employabliy vs Cibil Score')
    plt.xlabel('Employ Type')
    plt.ylabel('Cibil Score')
    plt.show()

    plt.figure(figsize=(12, 10))
    corr = df.select_dtypes(include=['int64', 'float64']).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.show()

    df.to_csv(EDA_PATH, index=False)
    return df
if __name__=='__main__':
    df=pd.read_csv(VALIDATION_PATH)
    eda(df)