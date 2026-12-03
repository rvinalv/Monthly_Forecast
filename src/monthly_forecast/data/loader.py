import pandas as pd

from monthly_forecast.data.connection import get_ch_client
from monthly_forecast.data.query import (
    BRAND_RAYVARZ,
    FUTURE_QUERY,
    MAIN_QUERY,
    PROVINCES,
)


def execute_query(query):

    client = get_ch_client()

    result = client.query(query)

    return pd.DataFrame(
        result.result_rows,
        columns=result.column_names
    )

def load_data():
    province_df = execute_query(PROVINCES)
    province_df = province_df.sort_values(
        "ProvinceId",
        ascending=False
    )

    brand_df = execute_query(BRAND_RAYVARZ)

    main_df = execute_query(MAIN_QUERY)

    future_df = execute_query(FUTURE_QUERY)

    return (
        province_df,
        brand_df,
        main_df,
        future_df
    )
