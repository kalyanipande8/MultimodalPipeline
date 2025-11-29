from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import make_scorer, accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
import numpy as np

class Evaluator:
    def __init__(self, config):
        self.config = config
        self.cv_folds = config['evaluation']['cv_folds']
        self.metrics = config['evaluation']['metrics']

    def get_scoring_dict(self):
        scoring = {}
        if 'accuracy' in self.metrics:
            scoring['accuracy'] = make_scorer(accuracy_score)
        if 'f1' in self.metrics:
            scoring['f1'] = make_scorer(f1_score)
        if 'roc_auc' in self.metrics:
            scoring['roc_auc'] = make_scorer(roc_auc_score)
        if 'precision' in self.metrics:
            scoring['precision'] = make_scorer(precision_score)
        if 'recall' in self.metrics:
            scoring['recall'] = make_scorer(recall_score)
        return scoring

    def evaluate(self, pipeline, X, y):
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.config['data']['random_state'])
        scoring = self.get_scoring_dict()
        
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, return_train_score=False)
        
        # Aggregate scores
        results = {}
        for metric in scoring.keys():
            key = f"test_{metric}"
            results[f"mean_{metric}"] = np.mean(scores[key])
            results[f"std_{metric}"] = np.std(scores[key])
            
        return results
