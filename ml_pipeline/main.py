import argparse
import yaml
import os
import pandas as pd
from data.generator import SyntheticDataGenerator
from data.loader import DataLoader
from data.quality import DataQualityChecker
from pipeline.preprocessing import get_preprocessor
from pipeline.models import ModelFactory
from pipeline.evaluation import Evaluator
from tracking.logger import ExperimentLogger
from tracking.analysis import ExperimentAnalyzer

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description="ML Evaluation Pipeline")
    parser.add_argument('--config', type=str, default='config/default_config.yaml', help='Path to config file')
    parser.add_argument('--generate_data', action='store_true', help='Generate synthetic data')
    parser.add_argument('--analyze', action='store_true', help='Run analysis on experiments')
    args = parser.parse_args()

    config = load_config(args.config)

    # 1. Data Generation (Optional)
    if args.generate_data:
        print("Generating synthetic data...")
        gen = SyntheticDataGenerator(
            n_samples=config['data']['n_samples'],
            n_omics_features=config['data']['synthetic']['n_omics_features'],
            n_imaging_features=config['data']['synthetic']['n_imaging_features'],
            random_state=config['data']['random_state']
        )
        gen.generate_all("data_output")

    # 2. Data Loading & Quality
    loader = DataLoader("data_output")
    try:
        clinical, omics, imaging, target = loader.load_data()
    except FileNotFoundError:
        print("Data not found. Please run with --generate_data first.")
        return

    merged_df = loader.merge_data(clinical, omics, imaging, target)
    
    quality = DataQualityChecker()
    quality.run_checks(merged_df, config['pipeline']['target_column'])

    # 3. Preprocessing
    X = merged_df.drop(columns=['Patient_ID', config['pipeline']['target_column']])
    y = merged_df[config['pipeline']['target_column']]
    
    numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    preprocessor = get_preprocessor(numerical_cols, categorical_cols, config)

    # 4. Model Training & Evaluation
    evaluator = Evaluator(config)
    logger = ExperimentLogger(config['tracking']['experiment_dir'])

    for model_config in config['models']:
        print(f"\nTraining and evaluating {model_config['name']}...")
        model = ModelFactory.get_model(model_config)
        
        # Create full pipeline
        from sklearn.pipeline import Pipeline
        full_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                        ('model', model)])
        
        results = evaluator.evaluate(full_pipeline, X, y)
        print(f"Results: {results}")
        
        logger.log_experiment(config, results, model_config['name'])

    # 5. Analysis
    if args.analyze:
        analyzer = ExperimentAnalyzer(config['tracking']['experiment_dir'])
        analyzer.compare_models("comparison_plot.png")

if __name__ == "__main__":
    main()
