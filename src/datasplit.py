import pandas as pd
from datetime import datetime, timezone, timedelta

TZ = timezone(timedelta(hours=8))
day = lambda s: int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=TZ).timestamp())

START     = day("2017-11-25")   # 数据起点
TRAIN_END = day("2017-12-02")   # 第8天开始
VAL_END   = day("2017-12-03")   # 第9天开始
END       = day("2017-12-04")   # 数据终点（不含）

cols = ["user_id", "item_id", "category_id", "behavior", "timestamp"]
df = pd.read_csv(r"datas\UserBehavior.csv", header=None, names=cols)

# 只保留合法时间窗
df = df[(df["timestamp"] >= START) & (df["timestamp"] < END)]

train = df[df["timestamp"] <  TRAIN_END]
val   = df[(df["timestamp"] >= TRAIN_END) & (df["timestamp"] < VAL_END)]
test  = df[df["timestamp"] >= VAL_END]

print("train:", len(train), " val:", len(val), " test:", len(test))

train.to_parquet(r"datas\train.parquet", index=False)
val.to_parquet(r"datas\val.parquet",     index=False)
test.to_parquet(r"datas\test.parquet",   index=False)