import json
import os
import yaml
from datetime import datetime

class ExperimentLogger:
    def __init__(self, experiment_dir):
        self.experiment_dir = experiment_dir
        os.makedirs(self.experiment_dir, exist_ok=True)

    def log_experiment(self, config, results, model_name):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{model_name}_{timestamp}"
        run_dir = os.path.join(self.experiment_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        # Save config
        with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
            yaml.dump(config, f)

        # Save metrics
        # Convert numpy types to python types for json serialization
        serializable_results = {k: float(v) for k, v in results.items()}
        with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
            json.dump(serializable_results, f, indent=4)

        print(f"Experiment logged to {run_dir}")
        return run_id
