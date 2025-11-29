# Machine Learning Evaluation Pipeline

A modular Python pipeline to evaluate classification and regression models on heterogeneous biological datasets (omics, clinical, imaging-derived features).

## Features
- **Multi-Modal Data Support**: Handles Clinical, Omics, and Imaging data.
- **Synthetic Data Generation**: Built-in generator for realistic R&D datasets.
- **Configurable Pipeline**: YAML-based configuration for models and preprocessing.
- **Experiment Tracking**: Logs metrics and configs for every run.
- **Automated Reporting**: Compares models and generates plots.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. **Generate Data and Run Pipeline**:
```bash
python main.py --generate_data --analyze
```

2. **Run with existing data**:
```bash
python main.py --analyze
```

## Configuration
Edit `config/default_config.yaml` to change:
- Number of samples/features
- Models (Random Forest, XGBoost, MLP)
- Evaluation metrics
