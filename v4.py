import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def infer_target_column(df: pd.DataFrame) -> str:
    candidate_columns = ['deposit', 'y', 'subscribed', 'target', 'Deposit']
    for col in candidate_columns:
        if col in df.columns:
            return col
    return df.columns[-1]


def encode_target_to_binary(y: pd.Series) -> np.ndarray:
    if y.dtype == 'O':
        encoder = LabelEncoder()
        y_enc = encoder.fit_transform(y)
        if 'yes' in list(encoder.classes_):
            yes_index = list(encoder.classes_).index('yes')
            y_enc = (y_enc == yes_index).astype(int)
        return y_enc
    y_numeric = pd.to_numeric(y, errors='coerce')
    unique_vals = np.sort(pd.unique(y_numeric))
    if set(unique_vals).issubset({0, 1}):
        return y_numeric.astype(int).values
    return (y_numeric == y_numeric.max()).astype(int).values


def main():
    df = load_dataset('bank.csv')
    print('Dataset shape:', df.shape)

    target_col = infer_target_column(df)
    print('Using target column:', target_col)

    X_df = df.drop(columns=[target_col])
    y = encode_target_to_binary(df[target_col])

    categorical_cols = X_df.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = [c for c in X_df.columns if c not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
            ('num', StandardScaler(), numeric_cols)
        ],
        remainder='drop'
    )

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                        max_iter=300, random_state=42, early_stopping=True)

    model = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', mlp)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    # Confusion matrix
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix - MLP (Bank)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    tick_labels = ['No', 'Yes']
    plt.xticks([0, 1], tick_labels)
    plt.yticks([0, 1], tick_labels)
    # Annotate counts in cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha='center', va='center',
                     color='white' if cm[i, j] > thresh else 'black')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.close()

    # ROC curve
    if hasattr(model.named_steps['classifier'], 'predict_proba'):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - MLP (Bank)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.close()

    print('Saved plots: confusion_matrix.png, roc_curve.png')


if __name__ == '__main__':
    main()


