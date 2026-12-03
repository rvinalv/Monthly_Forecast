import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def cronos_preparation(df: pd.DataFrame, is_future: bool =False) -> pd.DataFrame:

    df=df.copy()

    if not is_future:
        
        df['MarketSize'] = pd.to_numeric(df['MarketSize'], errors='coerce')

        df['MarketSize'] = (
            df.groupby(['brand_id', 'ProvinceId'])['MarketSize']
            .transform(lambda x: x.fillna(x.mean()))
        )

        df['provShare'] = pd.to_numeric(df['provShare'], errors='coerce')
        df['provShare'] = (
            df.groupby(['brand_id', 'ProvinceId'])['provShare']
            .transform(lambda x: x.fillna(x.mean())).round(4))

        df['CNT_ABDDSID'] = df['CNT_ABDDSID'].fillna(0)
        df = df.rename(columns={'MonthlySale':'target'})
        
    df["timestamp"] = pd.to_datetime(df["MiladiDate"])

    df["id"] = ( df["brand_id"].astype(str) + "_" + df["ProvinceId"].astype(str)+ "_" + df["SKUID"].astype(str))

    df = df.drop(columns=[
        'ShMonth',
        'MiladiDate',
        'brand_id',
        'ProvinceId',
        'SKUID'
    ])

    df = df.sort_values(["id", "timestamp"]).reset_index(drop=True)
    
    return df

def data_preparation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset="provShare").reset_index(drop=True)

    df["MiladiDate"] = pd.to_datetime(df["MiladiDate"])
    df["year"] = df["MiladiDate"].dt.year
    df["month"] = df["MiladiDate"].dt.month




    df = df.drop(
        ["MiladiDate", "ShMonth", "StrategicRank"], axis = 1
        ).reset_index(drop = True)


    return df