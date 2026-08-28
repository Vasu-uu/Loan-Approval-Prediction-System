import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(filepath):
    """Loads dataset from a CSV file."""
    try:
        return pd.read_csv(filepath)
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_data(df):
    """Removes duplicates and drops unnecessary columns."""
    df = df.drop_duplicates()
    if 'Loan_ID' in df.columns:
        df = df.drop(columns=['Loan_ID'])
    return df

def impute_missing_values(df, num_cols, cat_cols, impute_values=None):
    """
    Imputes missing values.
    If impute_values is None, calculates median for numerical and mode for categorical.
    Returns the imputed dataframe and the impute_values dictionary.
    """
    df = df.copy()
    if impute_values is None:
        impute_values = {}

        for col in num_cols:
            if col in df.columns:
                median_val = df[col].median()
                impute_values[col] = median_val
                df[col] = df[col].fillna(median_val)

        for col in cat_cols:
            if col in df.columns:
                mode_val = df[col].mode()[0]
                impute_values[col] = mode_val
                df[col] = df[col].fillna(mode_val)
    else:

        for col, val in impute_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)

    return df, impute_values

def encode_features(df, cat_cols, encoders=None):
    """
    Encodes categorical features.
    If encoders is None, creates and fits LabelEncoders.
    Returns encoded dataframe and encoders dictionary.
    """
    df = df.copy()
    if encoders is None:
        encoders = {}
        for col in cat_cols:
            if col in df.columns:
                le = LabelEncoder()

                df[col] = df[col].astype(str)
                df[col] = le.fit_transform(df[col])
                encoders[col] = le
    else:
        for col, le in encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str)

                classes = list(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in classes else classes[0])
                df[col] = le.transform(df[col])

    return df, encoders

def scale_features(df, num_cols, scaler=None):
    """
    Scales numerical features.
    If scaler is None, creates and fits StandardScaler.
    Returns scaled dataframe and scaler object.
    """
    df = df.copy()
    if len(num_cols) == 0:
        return df, scaler

    if scaler is None:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
    else:
        df[num_cols] = scaler.transform(df[num_cols])

    return df, scaler

def save_artifact(obj, filepath):
    """Saves a python object as a pickle file."""
    joblib.dump(obj, filepath)

def load_artifact(filepath):
    """Loads a python object from a pickle file."""
    return joblib.load(filepath)
