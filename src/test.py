import pandas as pd

df=pd.read_csv(r"datas\Train.csv")
print(df["behavior"].value_counts())