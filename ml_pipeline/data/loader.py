import pandas as pd
import os

class DataLoader:
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def load_data(self):
        """Loads clinical, omics, imaging, and target data from CSVs."""
        try:
            clinical = pd.read_csv(os.path.join(self.data_dir, 'clinical.csv'))
            omics = pd.read_csv(os.path.join(self.data_dir, 'omics.csv'))
            imaging = pd.read_csv(os.path.join(self.data_dir, 'imaging.csv'))
            target = pd.read_csv(os.path.join(self.data_dir, 'target.csv'))
            return clinical, omics, imaging, target
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Data files not found in {self.data_dir}. Run generator first.") from e

    def merge_data(self, clinical, omics, imaging, target):
        """Merges all dataframes on Patient_ID."""
        # Start with clinical
        merged = clinical.merge(omics, on='Patient_ID', how='inner')
        merged = merged.merge(imaging, on='Patient_ID', how='inner')
        merged = merged.merge(target, on='Patient_ID', how='inner')
        return merged
