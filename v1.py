import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def infer_target_column(df: pd.DataFrame) -> str:
    candidate_columns = ['deposit', 'y', 'subscribed', 'target', 'Deposit']
    for col in candidate_columns:
        if col in df.columns:
            return col
    # Fallback: choose last column
    return df.columns[-1]


def encode_target_to_binary(y: pd.Series) -> np.ndarray:
    if y.dtype == 'O':
        # String labels like 'yes'/'no'
        encoder = LabelEncoder()
        y_enc = encoder.fit_transform(y)
        # Ensure positive class is 'yes' if present
        if 'yes' in list(encoder.classes_):
            # Remap so that 'yes' -> 1
            yes_index = list(encoder.classes_).index('yes')
            y_enc = (y_enc == yes_index).astype(int)
        return y_enc
    # Already numeric: try to coerce to 0/1
    y_numeric = pd.to_numeric(y, errors='coerce')
    # If values are not 0/1, map max to 1, min to 0
    unique_vals = np.sort(pd.unique(y_numeric))
    if set(unique_vals).issubset({0, 1}):
        return y_numeric.astype(int).values
    # Map highest value to 1, rest 0
    return (y_numeric == y_numeric.max()).astype(int).values


def main():
    # Load dataset
    df = load_dataset('bank.csv')
    print('Dataset shape:', df.shape)

    target_col = infer_target_column(df)
    print('Using target column:', target_col)

    X_df = df.drop(columns=[target_col])
    y = encode_target_to_binary(df[target_col])

    # Identify column types
    categorical_cols = X_df.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = [c for c in X_df.columns if c not in categorical_cols]

    # Preprocess: one-hot encode categoricals, scale numeric
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
            ('num', StandardScaler(), numeric_cols)
        ],
        remainder='drop'
    )

    # MLP classifier
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                        max_iter=300, random_state=42, early_stopping=True)

    # Build pipeline
    model = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', mlp)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)

    print('=== V1: Full dataset (no feature selection) ===')
    print('Accuracy:', round(acc, 4))
    print('Precision:', round(prec, 4))
    print('Recall:', round(rec, 4))


if __name__ == '__main__':
    main()
