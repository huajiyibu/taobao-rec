"""ItemCF 第 1 步：构建 item-item 相似度矩阵并落盘。

与 implicit.nearest_neighbours.ItemItemRecommender(K=100).fit() 等价
（内部就是 all_pairs_knn），区别只在于内存管理：

  * 先 del 掉 pandas 的 pos / factorize 中间结果，再调用 all_pairs_knn；
  * 结果 COO 立刻降为 float32 / int32 再转 CSR，避免 float64 的 COO+CSR 双份峰值。

实测（989k 用户 x 3707k 物品，K=100）：耗时 ~50s，峰值 RSS 10.7GB。
直接跑 ItemItemRecommender(k=100).fit() 会因 COO->CSR 的额外拷贝顶到 16GB 被 OOM kill。

用法: python3 src/itemCF_sim.py [K] [threads] [MIN_ITEM_COUNT]
  MIN_ITEM_COUNT=0 表示不做过滤（默认）。

输出 datas/S_k{K}[_f{MIN}].npz（float32 CSR）
     datas/item_uniques[_f{MIN}].npy / user_uniques[_f{MIN}].npy
     （factorize 的编码顺序，评测时必须复用同一份）
"""
import gc
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.nearest_neighbours import all_pairs_knn
from pathlib import Path

DATA = Path("datas")
K = int(sys.argv[1]) if len(sys.argv) > 1 else 100
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
MIN_ITEM_COUNT = int(sys.argv[3]) if len(sys.argv) > 3 else 0
TAG = "" if MIN_ITEM_COUNT <= 0 else f"_f{MIN_ITEM_COUNT}"
OUT = DATA / f"S_k{K}{TAG}.npz"


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  (rss={rss_gb():.2f}GB)", flush=True)


log(f"=== 构建相似度矩阵 K={K} threads={THREADS} MIN_ITEM_COUNT={MIN_ITEM_COUNT} ===")

pos = pd.read_parquet(DATA / "pos_feedback.parquet", columns=["user_id", "item_id", "score"])
log(f"pos 对数={len(pos):,}  item={pos['item_id'].nunique():,}")

# ---- 低频 item 过滤 ----
if MIN_ITEM_COUNT > 0:
    item_count = pos.groupby("item_id").size()
    active = item_count[item_count >= MIN_ITEM_COUNT].index
    pos = pos[pos["item_id"].isin(active)].copy()
    print(f"过滤后 item: {pos['item_id'].nunique():,}  对: {len(pos):,}", flush=True)

item_codes, item_uniques = pd.factorize(pos["item_id"])
pos["item_idx"] = item_codes
del item_codes
user_codes, user_uniques = pd.factorize(pos["user_id"])
pos["user_idx"] = user_codes
del user_codes
gc.collect()
n_user, n_item = len(user_uniques), len(item_uniques)
log(f"n_user={n_user:,} n_item={n_item:,}")

R = sp.csr_matrix(
    (pos["score"].astype(np.float64).values,
     (pos["user_idx"].values, pos["item_idx"].values)),
    shape=(n_user, n_item),
)
nnz = R.nnz
del pos
gc.collect()
log(f"R (user x item) nnz={nnz:,}")

np.save(DATA / f"item_uniques{TAG}.npy", np.asarray(item_uniques))
np.save(DATA / f"user_uniques{TAG}.npy", np.asarray(user_uniques))

t0 = time.time()
coo = all_pairs_knn(R, K, show_progress=True, num_threads=THREADS)
log(f"all_pairs_knn 完成 {time.time()-t0:.0f}s  nnz={coo.nnz:,}")

del R
gc.collect()

coo.data = coo.data.astype(np.float32)
for name in ("row", "col"):
    arr = getattr(coo, name, None)
    if arr is not None and arr.dtype != np.int32:
        setattr(coo, name, arr.astype(np.int32))
gc.collect()
log("COO 降精度 float32/int32")

S = coo.tocsr()
del coo
gc.collect()
log(f"S csr {S.shape} nnz={S.nnz:,} data={S.data.nbytes/2**30:.2f}GB")

sp.save_npz(OUT, S, compressed=False)
log(f"已保存 {OUT}")
print(f"n_user={n_user} n_item={n_item} K={K} MIN_ITEM_COUNT={MIN_ITEM_COUNT} nnz={S.nnz}")
