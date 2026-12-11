"""ItemCF 第 2 步：批量召回 + 评测（内存受控版）。

与 src/itemCF.py 的模型和指标完全一致，只改内存/时间相关的实现方式：

  1. 相似度矩阵由 itemCF_sim.py 预算好并落盘，这里只 load；
  2. 打分走稀疏：原脚本 `(U_block @ S).toarray()` 把每批用户展开成
     (B, 3.7e6) 的稠密矩阵（B=100 时就要 3GB/批），但后面紧接着就是
     `valid = vals[i] > 0` —— 分数为 0 的 item 永远不可能进 top-50。
     因此只保留非零候选（每用户几千个）得到的是**完全相同的预测**；
  3. 逐批评测、立即累计指标，不在内存里留 509k 用户的 preds。

低频 item 过滤：文件名带 `_f20` 这种后缀时，会自动按 MIN_ITEM_COUNT=20
对 pos 做同样的过滤（与 itemCF_sim.py 保持一致，item_uniques 也取同一份）。

实测：509,271 评测用户 / 1,378,936 gt 对，约 2 分钟，峰值 RSS 5.1GB。

用法: python3 src/itemCF_eval.py [datas/S_k100[_f20].npz]
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA = os.environ.get("DATA_DIR", "datas")
TOP_N = 50
BATCH_USERS = 4000

S_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "S_k100.npz")

# 从 S_k{K}[_f{MIN}].npz 里取回标签
_base = os.path.basename(S_PATH)
_m = re.match(r"S_k(\d+)(?:_f(\d+))?\.npz$", _base)
if _m:
    MIN_ITEM_COUNT = int(_m.group(2)) if _m.group(2) else 0
else:
    MIN_ITEM_COUNT = 0
TAG = "" if MIN_ITEM_COUNT <= 0 else f"_f{MIN_ITEM_COUNT}"


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 0.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  (rss={rss_gb():.2f}GB)", flush=True)


log(f"=== ItemCF 评测开始 (MIN_ITEM_COUNT={MIN_ITEM_COUNT}) ===")

# ---------------- 1. item x item 相似度 ----------------
S = sp.csr_matrix(sp.load_npz(S_PATH))
n_item = S.shape[1]
log(f"S: {S.shape}  nnz={S.nnz:,}  dtype={S.dtype}")

# ---------------- 2. user x item 矩阵 ----------------
pos = pd.read_parquet(os.path.join(DATA, "pos_feedback.parquet"),
                      columns=["user_id", "item_id", "score"])
log(f"pos 对数={len(pos):,}  item={pos['item_id'].nunique():,}")

if MIN_ITEM_COUNT > 0:
    item_count = pos.groupby("item_id").size()
    active = item_count[item_count >= MIN_ITEM_COUNT].index
    pos = pos[pos["item_id"].isin(active)].copy()
    print(f"过滤后 item: {pos['item_id'].nunique():,}  对: {len(pos):,}", flush=True)

item_uniques = np.load(os.path.join(DATA, f"item_uniques{TAG}.npy"))
user_uniques = np.load(os.path.join(DATA, f"user_uniques{TAG}.npy"))
n_user = len(user_uniques)
assert n_item == len(item_uniques), (n_item, len(item_uniques))
log(f"n_user={n_user:,}  n_item={n_item:,}")

i_idx = pd.Index(item_uniques).get_indexer(pos["item_id"].values)
u_idx = pd.Index(user_uniques).get_indexer(pos["user_id"].values)
keep = (i_idx >= 0) & (u_idx >= 0)
if not keep.all():
    print(f"丢弃不在相似度矩阵里的记录: {(~keep).sum():,}", flush=True)
    i_idx, u_idx = i_idx[keep], u_idx[keep]
    pos = pos[keep]

R = sp.csr_matrix(
    (pos["score"].astype(np.float32).values, (u_idx, i_idx)),
    shape=(n_user, n_item),
)
R.sum_duplicates()
del pos, i_idx, u_idx, keep
log(f"R (user x item) nnz={R.nnz:,}")

# ---------------- 3. test ground truth ----------------
test = pd.read_parquet(os.path.join(DATA, "test.parquet"),
                       columns=["user_id", "item_id", "behavior"])
gt = (
    test[test["behavior"].isin(["buy", "cart", "fav"])][["user_id", "item_id"]]
    .drop_duplicates()
)
user2idx = pd.Series(np.arange(n_user, dtype=np.int64), index=user_uniques)
gt["user_idx"] = gt["user_id"].map(user2idx)
gt = gt.dropna(subset=["user_idx"])
gt["user_idx"] = gt["user_idx"].astype(np.int64)
eval_users = gt["user_idx"].unique()
gt_group = {int(u): set(v) for u, v in gt.groupby("user_idx")["item_id"].agg(set).items()}
n_gt = len(gt)
del test, gt
log(f"评测用户数: {len(eval_users):,}   gt 对数: {n_gt:,}")

# ---------------- 4. 批量稀疏打分 + 累计评测 ----------------
covered = np.zeros(n_item, dtype=bool)
recall_sum = 0.0
hit_sum = 0.0
n_eval = 0
t_start = time.time()
n_batch = 0

for start in range(0, len(eval_users), BATCH_USERS):
    users_block = eval_users[start:start + BATCH_USERS]
    U_block = R[users_block]
    P = (U_block @ S).tocsr()          # 稀疏：只含非零候选

    indptr = P.indptr
    for i in range(len(users_block)):
        a, b = indptr[i], indptr[i + 1]
        hist = U_block.indices[U_block.indptr[i]:U_block.indptr[i + 1]]
        hist_set = set(hist.tolist())
        preds = []

        if b > a:
            cand_idx = P.indices[a:b]
            cand_val = P.data[a:b]
            if not (cand_val > 0).all():
                m = cand_val > 0
                cand_idx, cand_val = cand_idx[m], cand_val[m]

            if cand_idx.size:
                # 历史 item 至多 len(hist) 个 => 取 TOP_N+len(hist) 个最高分候选，
                # 去掉历史后至少还剩 TOP_N 个，所以这些候选里必定包含真正的 top-50。
                # 注意 argpartition 只保证"选出最大的 k 个"、不保证有序，
                # 必须再按分数降序排一次，否则取前 50 会漏掉分数更高的非历史 item。
                k = min(cand_idx.size, TOP_N + len(hist_set))
                if cand_idx.size > k:
                    sel = np.argpartition(cand_val, -k)[-k:]
                    cand_idx, cand_val = cand_idx[sel], cand_val[sel]
                order = np.argsort(-cand_val, kind="stable")
                for j in cand_idx[order].tolist():
                    if j in hist_set:
                        continue
                    preds.append(j)
                    if len(preds) == TOP_N:
                        break

        if preds:
            covered[np.asarray(preds, dtype=np.int64)] = True

        truth = gt_group.get(int(users_block[i]))
        if not truth:
            continue
        # 与原脚本一致：没有召回的评测用户也计入（recall=0）
        n_eval += 1
        hit = 0
        for j in preds:
            if int(item_uniques[j]) in truth:
                hit += 1
        recall_sum += hit / len(truth)
        hit_sum += 1.0 if hit > 0 else 0.0

    n_batch += 1
    done = min(start + BATCH_USERS, len(eval_users))
    if n_batch % 10 == 0 or done == len(eval_users):
        el = time.time() - t_start
        rate = done / el if el else 0
        eta = (len(eval_users) - done) / rate / 60 if rate else 0
        print(
            f"召回进度: {done:,}/{len(eval_users):,} ({100*done/len(eval_users):.1f}%)  "
            f"{rate:,.0f} users/s  ETA {eta:.1f} min  rss={rss_gb():.2f}GB",
            flush=True,
        )

n_cov = int(covered.sum())
print("\n========== ItemCF 结果 ==========", flush=True)
print(f"Recall@{TOP_N}:  {recall_sum / n_eval:.4f}")
print(f"HitRate@{TOP_N}: {hit_sum / n_eval:.4f}")
print(f"Coverage@{TOP_N}: {n_cov / n_item:.6f}  ({n_cov:,}/{n_item:,})")
print(f"评测用户数: {n_eval:,}   gt 对数: {n_gt:,}   MIN_ITEM_COUNT={MIN_ITEM_COUNT}")
print("对比 Popularity: Recall=0.0055  HitRate=0.0140  Coverage≈0.000013")
log("=== 评测结束 ===")
