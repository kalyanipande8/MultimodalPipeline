from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

class ModelFactory:
    @staticmethod
    def get_model(model_config):
        name = model_config['name']
        params = model_config.get('params', {})

        if name == 'random_forest':
            return RandomForestClassifier(**params)
        elif name == 'xgboost':
            return xgb.XGBClassifier(**params, use_label_encoder=False, eval_metric='logloss')
        elif name == 'mlp':
            return MLPClassifier(**params)
        else:
            raise ValueError(f"Unknown model: {name}")
