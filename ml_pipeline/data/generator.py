import pandas as pd
import numpy as np
import os

class SyntheticDataGenerator:
    def __init__(self, n_samples=1000, n_omics_features=500, n_imaging_features=50, random_state=42):
        self.n_samples = n_samples
        self.n_omics_features = n_omics_features
        self.n_imaging_features = n_imaging_features
        self.random_state = random_state
        np.random.seed(self.random_state)

    def generate_clinical_data(self):
        ids = [f"P{str(i).zfill(4)}" for i in range(self.n_samples)]
        
        # Demographics
        age = np.random.normal(60, 10, self.n_samples).astype(int)
        sex = np.random.choice(['Male', 'Female'], self.n_samples)
        bmi = np.random.normal(25, 4, self.n_samples)
        
        # Labs (with some missingness)
        lab_1 = np.random.normal(100, 15, self.n_samples) # e.g., Glucose
        lab_2 = np.random.normal(0.8, 0.2, self.n_samples) # e.g., Creatinine
        
        # Introduce missing values
        mask_1 = np.random.choice([True, False], self.n_samples, p=[0.05, 0.95])
        lab_1[mask_1] = np.nan
        
        df = pd.DataFrame({
            'Patient_ID': ids,
            'Age': age,
            'Sex': sex,
            'BMI': bmi,
            'Lab_Glucose': lab_1,
            'Lab_Creatinine': lab_2
        })
        return df

    def generate_omics_data(self, patient_ids):
        # Generate high-dimensional data
        data = np.random.randn(self.n_samples, self.n_omics_features)
        cols = [f"Gene_{i}" for i in range(self.n_omics_features)]
        df = pd.DataFrame(data, columns=cols)
        df.insert(0, 'Patient_ID', patient_ids)
        return df

    def generate_imaging_data(self, patient_ids):
        # Generate imaging features
        data = np.random.rand(self.n_samples, self.n_imaging_features)
        cols = [f"Texture_{i}" for i in range(self.n_imaging_features)]
        df = pd.DataFrame(data, columns=cols)
        df.insert(0, 'Patient_ID', patient_ids)
        return df

    def generate_target(self, clinical_df, omics_df):
        # Create a complex target variable depending on multiple modalities
        # Target = 1 if (Age > 60 AND Gene_1 > 0.5) OR (BMI > 30) else 0 (with noise)
        
        y_prob = np.zeros(self.n_samples)
        
        # Clinical contribution
        y_prob += (clinical_df['Age'] > 60).astype(int) * 0.3
        y_prob += (clinical_df['BMI'] > 30).astype(int) * 0.2
        
        # Omics contribution (using first 5 genes)
        y_prob += (omics_df['Gene_0'] > 0).astype(int) * 0.2
        y_prob += (omics_df['Gene_1'] > 0).astype(int) * 0.2
        
        # Noise
        y_prob += np.random.normal(0, 0.1, self.n_samples)
        
        # Sigmoid-ish to probability
        y_prob = 1 / (1 + np.exp(-5 * (y_prob - 0.5)))
        
        # Binary target
        y = (y_prob > 0.5).astype(int)
        
        return pd.DataFrame({'Patient_ID': clinical_df['Patient_ID'], 'Target_Class': y})

    def generate_all(self, output_dir=None):
        clinical_df = self.generate_clinical_data()
        ids = clinical_df['Patient_ID'].values
        omics_df = self.generate_omics_data(ids)
        imaging_df = self.generate_imaging_data(ids)
        target_df = self.generate_target(clinical_df, omics_df)
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            clinical_df.to_csv(os.path.join(output_dir, 'clinical.csv'), index=False)
            omics_df.to_csv(os.path.join(output_dir, 'omics.csv'), index=False)
            imaging_df.to_csv(os.path.join(output_dir, 'imaging.csv'), index=False)
            target_df.to_csv(os.path.join(output_dir, 'target.csv'), index=False)
            print(f"Data saved to {output_dir}")
            
        return clinical_df, omics_df, imaging_df, target_df

if __name__ == "__main__":
    gen = SyntheticDataGenerator()
    gen.generate_all("data_output")
