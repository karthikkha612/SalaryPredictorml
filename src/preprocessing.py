
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import sklearn

TARGET_COLUMN = "Expected_CTC"
SENSITIVE_FEATURES = ["Department", "Gender"]  
TEST_SIZE = 0.2
RANDOM_STATE = 42

def preprocess_data(df, target=TARGET_COLUMN, sensitive_features=SENSITIVE_FEATURES):

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe")
    y = df[target]


    X = df.drop(columns=[target] + sensitive_features, errors='ignore')

    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()


    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

   
    if int(sklearn.__version__.split('.')[1]) >= 2:  
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", ohe)
    ])

   
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

 
    stratify_col = df[sensitive_features[0]] if sensitive_features[0] in df.columns else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify_col
    )


    sensitive_train = df.loc[X_train.index, sensitive_features]
    sensitive_test = df.loc[X_test.index, sensitive_features]

    return X_train, X_test, y_train, y_test, sensitive_train, sensitive_test, preprocessor
