"""
Data Preprocessing Module
=========================
Handles data loading, cleaning, normalization, and train-test split.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


class DataProcessor:
    """Preprocess sprint data for model training."""
    
    def __init__(self, data_path='data/raw/sprint_data.csv'):
        """
        Initialize data processor.
        """
        self.data_path = data_path
        self.scaler = StandardScaler()

        # ✅ Expected feature names (internal dataset format)
        self.feature_columns = ['StoryPoints', 'Velocity', 'SprintIndex', 'Complexity']

        # ✅ Target column
        self.target_column = 'Effort'
        
    # -------------------------------------------------------
    # Load Data
    # -------------------------------------------------------
    def load_data(self):

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        df = pd.read_csv(self.data_path)

        # ✅ Remove unwanted spaces from column names
        df.columns = df.columns.str.strip()

        print(f"✅ Loaded {len(df)} sprint records")
        return df
    
    # -------------------------------------------------------
    # Clean Data
    # -------------------------------------------------------
    def clean_data(self, df):

        # Remove null values
        df_clean = df.dropna()

        # Ensure required columns exist
        required_cols = self.feature_columns + [self.target_column]

        for col in required_cols:
            if col not in df_clean.columns:
                raise ValueError(f"❌ Missing column in dataset: {col}")

        # Remove outliers
        for col in required_cols:
            mean = df_clean[col].mean()
            std = df_clean[col].std()

            df_clean = df_clean[
                (df_clean[col] >= mean - 3 * std) &
                (df_clean[col] <= mean + 3 * std)
            ]

        print(f"✅ Cleaned data: {len(df_clean)} records remaining")
        return df_clean
    
    # -------------------------------------------------------
    # Prepare Features
    # -------------------------------------------------------
    def prepare_features(self, df, normalize=True):

        X = df[self.feature_columns].values
        y = df[self.target_column].values

        if normalize:
            X = self.scaler.fit_transform(X)
            print("✅ Features normalized")

        return X, y
    
    # -------------------------------------------------------
    # Split Data
    # -------------------------------------------------------
    def split_data(self, X, y, test_size=0.2, random_state=42):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )

        print(f"✅ Train set: {len(X_train)} samples")
        print(f"✅ Test set: {len(X_test)} samples")

        return X_train, X_test, y_train, y_test
    
    # -------------------------------------------------------
    # Complete Pipeline
    # -------------------------------------------------------
    def process(self, test_size=0.2, normalize=True):

        print("=" * 60)
        print("🔧 Data Preprocessing Pipeline")
        print("=" * 60)

        # Load
        df = self.load_data()

        # Clean
        df_clean = self.clean_data(df)

        # Prepare features
        X, y = self.prepare_features(df_clean, normalize=normalize)

        # Split
        X_train, X_test, y_train, y_test = self.split_data(
            X, y, test_size=test_size
        )

        print("=" * 60)
        print("✅ Preprocessing complete!")
        print("=" * 60)

        return X_train, X_test, y_train, y_test, df_clean


# -------------------------------------------------------
# Test
# -------------------------------------------------------
def main():

    processor = DataProcessor()
    X_train, X_test, y_train, y_test, df = processor.process()

    print(f"\n📊 Feature shape: {X_train.shape}")
    print(f"📊 Target shape: {y_train.shape}")
    print("\n✅ Preprocessing test successful!")


if __name__ == "__main__":
    main()