import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

def preprocess_breast_cancer_data(file_path):
    """
    Preprocess breast cancer dataset: clean, label encode, and split data
    """
    # Load data
    df = pd.read_csv("Users\Xscylvar\Desktop\training_set\benign.csv")
    
    print("Original data shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    
    # 1. DATA CLEANING
    print("\n=== DATA CLEANING ===")
    
    # Remove duplicate rows
    initial_count = len(df)
    df = df.drop_duplicates()
    print(f"Removed {initial_count - len(df)} duplicate rows")
    
    # Handling missing values
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())
    
    # Removing columns with too many missing values (>50%)
    threshold = len(df) * 0.5
    df = df.dropna(axis=1, thresh=threshold)
    
    # For remaining columns, impute missing values
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    # Imputing numeric columns with median
    if len(numeric_columns) > 0:
        numeric_imputer = SimpleImputer(strategy='median')
        df[numeric_columns] = numeric_imputer.fit_transform(df[numeric_columns])
    
    # Imputing categorical columns with most frequent value
    if len(categorical_columns) > 0:
        categorical_imputer = SimpleImputer(strategy='most_frequent')
        df[categorical_columns] = categorical_imputer.fit_transform(df[categorical_columns])
    
    print("Missing values after cleaning:")
    print(df.isnull().sum())
    
    # 2. FEATURE ENGINEERING & LABEL ENCODING
    print("\n=== LABEL ENCODING ===")
    
    # Identify target column (common names in breast cancer datasets)
    target_candidates = ['diagnosis', 'target', 'class', 'outcome']
    target_column = None
    
    for col in target_candidates:
        if col in df.columns:
            target_column = col
            break
    
    if target_column is None:
        # Use last column as target if no common name found
        target_column = df.columns[-1]
        print(f"Target column not found, using: {target_column}")
    
    print(f"Target column: {target_column}")
    print(f"Target distribution:\n{df[target_column].value_counts()}")
    
    # Encode target variable (M/B, malignant/benign, etc.)
    le = LabelEncoder()
    df[target_column] = le.fit_transform(df[target_column])
    
    # Print encoding mapping
    if hasattr(le, 'classes_'):
        print("Target encoding:", dict(zip(le.classes_, range(len(le.classes_)))))
    
    # Encode categorical features
    for col in df.select_dtypes(include=['object']).columns:
        if col != target_column:  # Don't re-encode target
            df[col] = LabelEncoder().fit_transform(df[col])
    
    # 3. DATA SPLITTING
    print("\n=== DATA SPLITTING ===")
    
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Split data: 80% train, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Split temp into train and validation: 70% train, 10% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp  # 0.125 * 0.8 = 0.1
    )
    
    # 4. FEATURE SCALING
    print("\n=== FEATURE SCALING ===")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames for better readability
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_val_scaled = pd.DataFrame(X_val_scaled, columns=X.columns, index=X_val.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
    
    # 5. FINAL SUMMARY
    print("\n=== PREPROCESSING SUMMARY ===")
    print(f"Original data shape: {df.shape}")
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Validation set: {X_val_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    print(f"Features used: {len(X.columns)}")
    print(f"Target distribution in training set:\n{y_train.value_counts()}")
    
    return {
        'X_train': X_train_scaled,
        'X_val': X_val_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'feature_names': X.columns.tolist(),
        'scaler': scaler
    }

# Usage example:
if __name__ == "__main__":
    # Replace with your actual file path
    file_path = "Users\Xscylvar\Desktop\training_set\benign.csv"
    
    try:
        processed_data = preprocess_breast_cancer_data("Users\Xscylvar\Desktop\training_set\benign.csv")
        print("\nPreprocessing completed successfully!")
        
    except FileNotFoundError:
        print(f"File {file_path} not found. Please check the path.")
    except Exception as e:
        print(f"Error during preprocessing: {str(e)}")