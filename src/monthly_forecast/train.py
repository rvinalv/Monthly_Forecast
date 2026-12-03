import pandas as pd
from monthly_forecast.models.pipeline import build_pipeline

def train(df: pd.DataFrame, cfg: dict, model_name: str, user_params: dict | None = None):

    train_df = df.copy()
    id_columns = ["brand_id", "ProvinceId", "SKUID"]

    id = '-'.join(train_df[id_columns].iloc[0].astype(str))

    target = cfg["data"]["target"]

    y_train = train_df.pop(target)
    X_train = train_df.drop(columns=id_columns)

    feature_columns = X_train.columns.tolist()
    pipeline = build_pipeline(
        cfg=cfg,
        model_name=model_name,
        user_params=user_params,
    )

    pipeline.fit(X_train, y_train)

    return {
        "id": id,
        "pipeline": pipeline,
        "model_name": model_name,
        "features": feature_columns,
        "target": target,
    }
        
