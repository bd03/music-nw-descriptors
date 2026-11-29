import math

from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier


def is_set(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


class XgbClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, cls_params):
        valid_args = ['eta', 'gamma', 'max_depth', 'min_child_weight', 'subsample',
                      'colsample_bytree', 'colsample_bylevel', 'colsample_bynode',
                      'reg_alpha', 'reg_lambda', 'objective', 'eval_metric', 'seed',
                      'n_estimators', 'early_stopping_rounds', 'enable_categorical', 'n_jobs']
        # All parameters are passed on to XGBoost. The refit passes get_params() of the first fit, which
        # lists every XGBoost argument, most of them unset; only set ones outside the list are reported.
        unknown = [key for key, value in cls_params.items() if key not in valid_args and is_set(value)]
        if unknown:
            print('XgbClassifier: parameters outside the paper\'s set, passed to XGBoost: {}'.format(unknown))
        self.classifier =  XGBClassifier(**cls_params)

    def fit(self, X, y=None, eval_set=None, sample_weight=None, sample_weight_eval_set=None):
        self.classifier.fit(X,y, eval_set=eval_set, sample_weight=sample_weight,
                    sample_weight_eval_set=sample_weight_eval_set,verbose=False)

    def predict(self, X):
        return self.classifier.predict(X)

    def predict_proba(self, X):
        """
        Optional: Returns probabilities of subclass predictions.
        Only meaningful if child classifiers support predict_proba.
        """
        return self.classifier.predict_proba(X)

    @property
    def booster_(self):
        """
        Expose underlying booster for SHAP TreeExplainer
        """
        return self.classifier.get_booster()