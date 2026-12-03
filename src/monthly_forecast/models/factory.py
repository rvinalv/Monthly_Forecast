from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

MODEL_REGISTRY = {
    "random_forest": RandomForestRegressor,
    "xgboost": XGBRegressor,
    "svr": SVR,
}


def get_model(cfg, model_name, user_params=None):

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    model_config = cfg["models"][model_name]

    if not model_config["enabled"]:
        raise ValueError(f"{model_name} is disabled")

    params = {
        name: parameter["default"]
        for name, parameter in model_config["parameters"].items()
    }

    if user_params:
        unknown_params = set(user_params) - set(params)

        if unknown_params:
            raise ValueError(
                f"Unknown parameters: {unknown_params}"
            )

        params.update(user_params)

    return MODEL_REGISTRY[model_name](**params)
