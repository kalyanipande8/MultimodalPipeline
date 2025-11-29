import pandas as pd
import numpy as np

class DataQualityChecker:
    def __init__(self):
        pass

    def check_missing_values(self, df, threshold=0.2):
        """Checks for columns with missing values exceeding threshold."""
        missing_frac = df.isnull().mean()
        high_missing_cols = missing_frac[missing_frac > threshold].index.tolist()
        if high_missing_cols:
            print(f"WARNING: Columns with >{threshold*100}% missing values: {high_missing_cols}")
        return high_missing_cols

    def check_class_balance(self, df, target_col):
        """Checks balance of the target class."""
        if target_col not in df.columns:
            raise ValueError(f"Target column {target_col} not found in dataframe.")
        
        counts = df[target_col].value_counts(normalize=True)
        print("Class distribution:")
        print(counts)
        
        if counts.min() < 0.1:
            print("WARNING: Class imbalance detected (minority class < 10%).")

    def run_checks(self, df, target_col):
        print("Running data quality checks...")
        self.check_missing_values(df)
        self.check_class_balance(df, target_col)
        print("Checks complete.")
