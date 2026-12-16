"""hybridgbrf: gradient boosting with a small random forest as the base learner."""

from .gbrf import GBRF, GRFClassifier, GRFRegressor

__version__ = "1.1.0"
__all__ = ["GBRF", "GRFClassifier", "GRFRegressor", "__version__"]
