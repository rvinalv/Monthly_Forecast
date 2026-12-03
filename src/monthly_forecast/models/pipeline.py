
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from monthly_forecast.models.factory import get_model


def build_pipeline(
    cfg: dict,
    model_name: str,
    user_params: dict | None = None,
) -> Pipeline:
    """
    Build a complete preprocessing and modeling pipeline.

    Scaling is applied only to models that benefit from it.
    Missing values are imputed before scaling/model fitting.

    Parameters
    ----------
    cfg : dict
        Application configuration.
    model_name : str
        Name of the selected model.
    user_params : dict, optional
        Custom model hyperparameters.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted preprocessing and modeling pipeline.
    """

    model = get_model(
        cfg=cfg,
        model_name=model_name,
        user_params=user_params,
    )

    steps = []

    preprocessing_cfg = cfg.get("preprocessing", {})

    # Missing value handling
    missing_cfg = preprocessing_cfg.get("missing_values", {})

    if missing_cfg.get("enabled", True):
        strategy = missing_cfg.get("strategy", "mean")

        steps.append(
            (
                "imputer",
                SimpleImputer(strategy=strategy)
            )
        )

    # Scaling
    scaling_cfg = preprocessing_cfg.get("scaling", {})

    if model_name == "svr" and scaling_cfg.get("enabled", True):

        scaling_method = scaling_cfg.get("method", "standard")

        if scaling_method == "standard":
            scaler = StandardScaler()
        else:
            raise ValueError(
                f"Unsupported scaling method: {scaling_method}"
            )

        steps.append(("scaler", scaler))

    # Model
    steps.append(("model", model))

    return Pipeline(steps)
