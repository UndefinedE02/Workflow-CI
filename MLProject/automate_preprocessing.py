# automate_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_diabetes_data(csv_path, test_size=0.2, random_state=42):
    """
    Melakukan preprocessing otomatis pada dataset diabetes.
    
    Args:
        csv_path (str): Path ke file CSV dataset diabetes.
        test_size (float): Rasio pembagian data uji.
        random_state (int): Seed untuk reproducibility.
        
    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    # 1. Load dataset
    df = pd.read_csv(csv_path)

    # 2. Validasi apakah ada kolom target
    if 'Outcome' not in df.columns:
        raise ValueError("Dataset harus memiliki kolom 'Outcome' sebagai target.")

    # 3. Pisahkan fitur dan target
    X = df.drop(columns=['Outcome']).copy()
    y = df['Outcome'].copy()

    # 4. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 5. Scaling fitur (fit hanya di train, transform train & test)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
