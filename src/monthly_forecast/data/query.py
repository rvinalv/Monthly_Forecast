MAIN_QUERY = """
    SELECT * FROM "default"."MonthlyForcastMain"
"""


FUTURE_QUERY = """
    SELECT * FROM "default"."MonthlyForcastFututre"
"""

PROVINCES ="""
    SELECT DISTINCT ProvinceID as ProvinceId ,ProvinceName FROM "default"."DimProvinceCity" 
    union all
select 1000, 'All'
""" 

BRAND_RAYVARZ ="""
    SELECT DISTINCT SKUID as rayvarz_id, brand_id, brandname as brand_name FROM "default"."ProductInfo"
union all
select 0, 0, 'All'
""" 