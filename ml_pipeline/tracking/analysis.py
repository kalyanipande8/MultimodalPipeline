import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class ExperimentAnalyzer:
    def __init__(self, experiment_dir):
        self.experiment_dir = experiment_dir

    def load_all_experiments(self):
        runs = []
        for run_id in os.listdir(self.experiment_dir):
            run_path = os.path.join(self.experiment_dir, run_id)
            if os.path.isdir(run_path):
                metrics_path = os.path.join(run_path, 'metrics.json')
                if os.path.exists(metrics_path):
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)
                    metrics['run_id'] = run_id
                    # Extract model name from run_id (assuming format model_timestamp)
                    metrics['model'] = "_".join(run_id.split('_')[:-2]) 
                    runs.append(metrics)
        return pd.DataFrame(runs)

    def compare_models(self, output_path=None):
        df = self.load_all_experiments()
        if df.empty:
            print("No experiments found.")
            return

        print("\nModel Comparison:")
        print(df.groupby('model').mean(numeric_only=True))

        if output_path:
            plt.figure(figsize=(10, 6))
            if 'mean_roc_auc' in df.columns:
                sns.barplot(x='model', y='mean_roc_auc', data=df)
                plt.title("Model Comparison - ROC AUC")
                plt.savefig(output_path)
                print(f"Comparison plot saved to {output_path}")
            else:
                print("ROC AUC metric not found for plotting.")
