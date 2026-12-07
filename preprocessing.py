import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


def clean_dataset(df):
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Handle missing values
    for column in df.columns:

        if df[column].dtype in ["int64", "float64"]:
            df[column] = df[column].fillna(df[column].median())

        else:
            df[column] = df[column].fillna(
                df[column].mode()[0] if not df[column].mode().empty else "Unknown"
            )

    return df


def encode_categorical_data(df):
    df = df.copy()

    for column in df.select_dtypes(include=["object", "category"]).columns:
        df[column] = LabelEncoder().fit_transform(df[column].astype(str))

    return df


def scale_numeric_data(df):
    df = df.copy()

    numeric_columns = df.select_dtypes(include="number").columns

    scaler = StandardScaler()

    if len(numeric_columns) > 0:
        df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

    return df