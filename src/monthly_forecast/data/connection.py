import clickhouse_connect

from monthly_forecast.config import ch_config

config = ch_config()

def get_ch_client():

    return clickhouse_connect.get_client(
        host=config.host,
        port=config.port,
        username=config.user,
        password=config.password,
        database=config.db,
    )
