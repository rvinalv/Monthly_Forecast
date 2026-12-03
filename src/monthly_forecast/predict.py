
import pandas as pd


def predict(
    future_df: pd.DataFrame,
    trained_model: dict,
) -> pd.DataFrame:
    """
    Generate predictions using a previously trained pipeline.

    Parameters
    ----------
    future_df : pd.DataFrame
        Future observations containing model features and
        series identifiers.
    trained_model : dict
        Dictionary returned by train(), containing the fitted
        pipeline, feature names, target, and series ID.

    Returns
    -------
    pd.DataFrame
        Original future data with a prediction column.
    """

    df = future_df.copy()

    pipeline = trained_model["pipeline"]
    feature_columns = trained_model["features"]
    target = trained_model["target"]
    series_id = trained_model["id"]

    # Validate required features
    missing_features = set(feature_columns) - set(df.columns)

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Select features in exactly the training order
    X_future = df[feature_columns].copy()

    # Generate predictions
    predictions = pipeline.predict(X_future)

    # Attach predictions
    df["prediction"] = predictions

    # Add metadata
    df["series_id"] = series_id

    return df
