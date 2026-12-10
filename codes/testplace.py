import pandas as pd
df = pd.read_csv(
    r"datas\UserBehavior.csv",
    header=None,
    names=["user_id", "item_id", "category_id", "behavior", "timestamp"],
    dtype={"user_id": "int64", "item_id": "int64",
           "category_id": "int64", "behavior": "category",
           "timestamp": "int64"},
)
# 淘宝数据合理范围：2017-11-25 ~ 2017-12-03，放宽一点
LO = 1511000000
HI = 1513000000

bad = df[(df["timestamp"] < LO) | (df["timestamp"] > HI)]
print("异常行数:", len(bad))
print(bad.head(30).to_string())
