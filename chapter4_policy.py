"""
Chuong 4 - Phan tich cum va de xuat chinh sach marketing.
Chay sau chapter3_modeling.py (can bankchurners_scored.csv).
Xuat: retention_targets.csv, fig4_1_targeting.png, fig4_2_cluster_heatmap.png
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 42
rng = np.random.default_rng(SEED)
df = pd.read_csv("bankchurners_scored.csv")
D, T, P_FLOOR = 0.10, 5, 0.05
NAMES = df.groupby("cluster").cluster_name.first().to_dict()
print("Cum:", NAMES)


def annuity(r, d=D, h=T):  # he so quy doi: CLV = m * annuity(r)
    q = r / (1 + d)
    return (1 - q**h) / (1 - q) / (1 + d)


# ================================================================= 4.1 HO SO CHI TIET
g = df.groupby("cluster")


def pct(col, val):
    return (df[col] == val).groupby(df.cluster).mean() * 100


prof = pd.DataFrame(
    {
        "n": g.size(),
        "age": g.Customer_Age.mean(),
        "female_%": pct("Gender", "F"),
        "married_%": pct("Marital_Status", "Married"),
        "dependents": g.Dependent_count.mean(),
        "util": g.Avg_Utilization_Ratio.mean(),
        "revolver_%": g.is_revolver.mean() * 100,
        "contacts": g.Contacts_Count_12_mon.mean(),
        "drop_%": g.engagement_drop.mean() * 100,
        "profit": g.annual_profit.mean(),
        "neg_profit_%": (df.annual_profit < 0).groupby(df.cluster).mean() * 100,
        "Blue_%": pct("Card_Category", "Blue"),
        "nonBlue_%": (df.Card_Category != "Blue").groupby(df.cluster).mean() * 100,
    }
)
print("HO SO:\n", prof.round(1).to_string())
print(
    "TOAN DANH MUC:",
    {
        "age": round(df.Customer_Age.mean(), 1),
        "female_%": round((df.Gender == "F").mean() * 100, 1),
        "married_%": round((df.Marital_Status == "Married").mean() * 100, 1),
        "util": round(df.Avg_Utilization_Ratio.mean(), 3),
        "contacts": round(df.Contacts_Count_12_mon.mean(), 2),
        "drop_%": round(df.engagement_drop.mean() * 100, 1),
        "nonBlue_%": round((df.Card_Category != "Blue").mean() * 100, 1),
    },
)
for col in ["Income_Category", "Education_Level", "Marital_Status"]:
    print(
        f"\n{col} theo cum (% hang):\n",
        (pd.crosstab(df.cluster, df[col], normalize="index") * 100)
        .round(1)
        .to_string(),
    )
print(
    "\nSo san pham theo cum (% hang):\n",
    (pd.crosstab(df.cluster, df.Total_Relationship_Count, normalize="index") * 100)
    .round(1)
    .to_string(),
)

# chi so lech (index) so voi toan danh muc cho heatmap
raw_cols = [
    "Months_Inactive_12_mon",
    "Total_Trans_Ct",
    "avg_tx_value",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Relationship_Count",
    "tenure_years",
    "Total_Ct_Chng_Q4_Q1",
    "Contacts_Count_12_mon",
    "Avg_Utilization_Ratio",
]
z = ((g[raw_cols].mean() - df[raw_cols].mean()) / df[raw_cols].std()).round(2)
print("\nZ (lech so voi TB toan danh muc, don vi do lech chuan):\n", z.to_string())
fig, ax = plt.subplots(figsize=(10, 3.8))
im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.3, vmax=1.3, aspect="auto")
ax.set_xticks(range(len(raw_cols)))
ax.set_xticklabels(
    [
        "Tháng không HĐ",
        "Số GD",
        "Giá trị/GD",
        "Hạn mức",
        "Dư nợ",
        "Số SP",
        "Năm gắn bó",
        "Thay đổi GD Q4/Q1",
        "Số lần liên hệ",
        "Tỉ lệ sử dụng",
    ],
    rotation=35,
    ha="right",
)
ax.set_yticks(range(len(z)))
ax.set_yticklabels([f"Cum {c}: {NAMES[c]}" for c in z.index])
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f"{z.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
plt.savefig("fig4_2_cluster_heatmap.png", dpi=150)
plt.close()

# ================================================================= 4.2 GIA TRI & RUI RO
ex = df[df.churn == 0].copy()
ex["avoidable"] = (ex.p_churn - P_FLOOR).clip(lower=0)
val = df.groupby("cluster").agg(
    n=("clv", "size"), clv_sum=("clv", "sum"), profit_sum=("annual_profit", "sum")
)
val["clv_share_%"] = val.clv_sum / val.clv_sum.sum() * 100
val["n_share_%"] = val.n / val.n.sum() * 100
val["n_exist"] = ex.groupby("cluster").size()
val["clv_exist"] = ex.groupby("cluster").clv.sum()
val["clv_at_risk"] = ex.groupby("cluster").apply(lambda x: (x.clv * x.p_churn).sum())
val["lost_clv_attrited"] = df[df.churn == 1].groupby("cluster").clv.sum()
print("\nGIA TRI & RUI RO:\n", val.round(0).to_string())
print(
    "Tong CLV khach da roi:",
    round(df[df.churn == 1].clv.sum()),
    "| tong CLV khach con lai:",
    round(ex.clv.sum()),
)
print(
    "p_churn khach con lai: phan vi",
    ex.p_churn.quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(3).to_dict(),
    "| >=.2:",
    int((ex.p_churn >= 0.2).sum()),
    "| >=.3:",
    int((ex.p_churn >= 0.3).sum()),
    "| >=.5:",
    int((ex.p_churn >= 0.5).sum()),
)
print(
    "so KH con lai p>=0.2 theo cum:",
    ex[ex.p_churn >= 0.2].groupby("cluster").size().to_dict(),
)


# ================================================================= 4.3 CHON KHACH MUC TIEU GIU CHAN (gia tri ky vong)
def expected_gain(frame, rho):
    r0 = 1 - frame.p_churn.values
    p1 = P_FLOOR + (frame.p_churn.values - P_FLOOR).clip(min=0) * (1 - rho)
    m = frame.annual_profit.values
    return m * (annuity(1 - p1) - annuity(r0))


COST, RHO = 30.0, 0.25
ex["gain"] = expected_gain(ex, RHO)
N_BUDGET = 1000
print(
    f"\nGIA DINH co so: chi phi {COST}$/khach, giam {RHO:.0%} phan rui ro co the tranh, ngan sach = {N_BUDGET} khach ({N_BUDGET * COST:,.0f}$)"
)


def eval_set(idx, label):
    s = ex.loc[idx]
    gain = s.gain.sum()
    cost = COST * len(s)
    return (
        label,
        len(s),
        round(gain),
        round(cost),
        round(gain - cost),
        round((gain - cost) / cost * 100, 1),
        round(s.p_churn.mean(), 3),
        round(s.clv.mean()),
    )


rows = [
    eval_set(ex.sample(N_BUDGET, random_state=SEED).index, "Ngau nhien"),
    eval_set(ex.nlargest(N_BUDGET, "clv").index, "Chi theo CLV cao nhat"),
    eval_set(
        ex.nlargest(N_BUDGET, "p_churn").index, "Chi theo xac suat roi bo cao nhat"
    ),
    eval_set(ex[ex.cluster == 3].index, "Ca cum 3 (con lai)"),
    eval_set(
        ex.nlargest(N_BUDGET, "gain").index, "Theo gia tri ky vong (CLV x rui ro)"
    ),
]
cmp = pd.DataFrame(
    rows,
    columns=[
        "cach_chon",
        "n",
        "loi_ich",
        "chi_phi",
        "loi_nhuan_rong",
        "ROI_%",
        "p_churn_TB",
        "CLV_TB",
    ],
)
print("SO SANH CACH CHON KHACH MUC TIEU:\n", cmp.to_string(index=False))

# so khach toi uu theo gia tri ky vong
sg = ex.sort_values("gain", ascending=False)
cum_net = (sg.gain.cumsum() - COST * np.arange(1, len(sg) + 1)).values
n_opt = int(np.argmax(cum_net)) + 1
print(
    "Toi uu: n* =",
    n_opt,
    "| loi nhuan rong =",
    round(cum_net.max()),
    "| so khach co gain > cost:",
    int((sg.gain > COST).sum()),
    "| ROI tai n* =",
    round(cum_net.max() / (COST * n_opt) * 100, 1),
    "%",
)
print(
    "Cum trong nhom toi uu:",
    sg.head(n_opt).cluster.value_counts().to_dict(),
    "| p_churn TB:",
    round(sg.head(n_opt).p_churn.mean(), 3),
    "| CLV TB:",
    round(sg.head(n_opt).clv.mean()),
)

# ve duong cong
fig, ax = plt.subplots(figsize=(8, 4.2))
for label, key in [
    ("Theo gia trị kỳ vọng", sg),
    ("Theo xác suất rời bỏ", ex.sort_values("p_churn", ascending=False)),
    ("Chỉ theo CLV", ex.sort_values("clv", ascending=False)),
    ("Ngẫu nhiên", ex.sample(len(ex), random_state=SEED)),
]:
    gains = key.gain.values if label != "Theo gia tri ky vong" else sg.gain.values
    net = gains.cumsum() - COST * np.arange(1, len(gains) + 1)
    ax.plot(np.arange(1, len(net) + 1), net, label=label)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlim(0, 1500)
ax.set_ylim(-30000, 8000)
ax.set_xlabel("Số khách được tiếp cận (xếp theo thứ tự ưu tiên)")
ax.set_ylabel("Lợi nhuận ròng lũy kế (USD)")
ax.set_title(
    "Hiệu quả của các cách chọn khách giữ chân (chi phí 30$/khách, giảm 25% rủi ro)"
)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig4_1_targeting.png", dpi=150)
plt.close()

# do nhay
print("\nDO NHAY (rho x chi phi): n*, loi nhuan rong toi da, ROI tai n*")
for rho in [0.10, 0.25, 0.50]:
    for cost in [10, 30, 60]:
        gg = np.sort(expected_gain(ex, rho))[::-1]
        net = gg.cumsum() - cost * np.arange(1, len(gg) + 1)
        k = int(np.argmax(net)) + 1
        k = k if net.max() > 0 else 0
        print(
            f"  rho={rho:.2f} cost={cost:>2}: n*={k:>4} net={max(net.max(), 0):>8.0f} ROI={(net.max() / (cost * k) * 100 if k else 0):>6.1f}%"
        )

# ================================================================= 4.4 BAN CHEO CUM 0 (diem hoa von)
c0 = ex[ex.cluster == 0]
print(
    "\nCUM 0 CON LAI:",
    len(c0),
    "| so SP<=2:",
    int((c0.Total_Relationship_Count <= 2).sum()),
    "| churn theo so SP (toan cum 0):",
    df[df.cluster == 0]
    .groupby(df.Total_Relationship_Count.clip(upper=4))
    .churn.agg(["size", "mean"])
    .round(3)
    .to_dict(),
)
print(
    "Churn theo so SP toan danh muc:",
    df.groupby(df.Total_Relationship_Count.clip(upper=4))
    .churn.mean()
    .round(3)
    .to_dict(),
)
ben_per_take = 40.0  # gia dinh: loi nhuan them / nam / khach nhan them 1 san pham
for label, frame, cost in [
    ("Cum 0 (ban cheo)", c0, 15.0),
    ("Cum 2 (nang han muc/san pham)", ex[ex.cluster == 2], 15.0),
    ("Cum 1 (ban cheo)", ex[ex.cluster == 1], 15.0),
]:
    af = annuity(1 - frame.p_churn.values).mean()
    print(
        f"  {label}: n={len(frame)}, he so quy doi TB={af:.2f}, hoa von khi ty le chap nhan >= {cost / (ben_per_take * af) * 100:.1f}%"
    )
# khach cum 2 hoat dong cao nhung han muc thap
c2 = ex[ex.cluster == 2]
cand = c2[
    (c2.Credit_Limit < 3000)
    & (c2.Total_Trans_Ct >= 70)
    & (c2.Avg_Utilization_Ratio >= 0.3)
]
print(
    "Cum 2: han muc<3000, >=70 GD, utilization>=0.3 ->",
    len(cand),
    "khach (",
    round(len(cand) / len(c2) * 100, 1),
    "% cum 2 con lai ) | CLV TB",
    round(cand.clv.mean()),
)
print(
    "Cum 2 hạn mức<3000 & >=70 GD (khong rang buoc utilization):",
    int(((c2.Credit_Limit < 3000) & (c2.Total_Trans_Ct >= 70)).sum()),
)

# ================================================================= 4.5 CUM 3: KHACH DA ROI (win-back) & CLV AM
c3a = df[(df.cluster == 3) & (df.churn == 1)]
v_react = (c3a.annual_profit.clip(lower=0) * annuity(np.full(len(c3a), 0.7))).mean()
print(
    "\nCUM 3 DA ROI:",
    len(c3a),
    "| loi nhuan nam TB",
    round(c3a.annual_profit.mean(), 1),
    "| ti le profit<0:",
    round((c3a.annual_profit < 0).mean() * 100, 1),
    "| gia tri neu kich hoat lai (r=0.7, chi phan duong) TB:",
    round(v_react, 1),
)
for cost in [2, 5, 15]:
    print(
        f"   chi phi {cost}$/lien he -> ty le kich hoat lai hoa von {cost / v_react * 100:.1f}%"
    )
neg = df[df.annual_profit < 0]
print(
    "KH LOI NHUAN AM:",
    len(neg),
    "| con lai:",
    int((neg.churn == 0).sum()),
    "| theo cum:",
    neg.cluster.value_counts().sort_index().to_dict(),
    "| lo TB/nam:",
    round(neg.annual_profit.mean(), 1),
    "| tong lo/nam (con lai):",
    round(neg[neg.churn == 0].annual_profit.sum()),
)
print(
    "Neg profit con lai: Trans_Ct TB",
    round(neg[neg.churn == 0].Total_Trans_Ct.mean(), 1),
    "| Revolving=0 %:",
    round((neg[neg.churn == 0].Total_Revolving_Bal == 0).mean() * 100, 1),
)


# ================================================================= 4.6 THIET KE A/B
def n_per_arm(p0, p1, alpha=0.05, power=0.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pb = (p0 + p1) / 2
    return int(
        np.ceil(
            (
                (
                    za * np.sqrt(2 * pb * (1 - pb))
                    + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
                )
                ** 2
            )
            / (p0 - p1) ** 2
        )
    )


print(
    "\nA/B: so khach moi nhom:",
    {
        f"{a:.0%}->{b:.0%}": n_per_arm(a, b)
        for a, b in [(0.20, 0.15), (0.15, 0.10), (0.10, 0.07), (0.30, 0.22)]
    },
)

# ================================================================= xuat danh sach muc tieu
ACTION = {
    0: "Ban cheo / tang gan ket (RM, uu dai san pham)",
    1: "Duy tri, chuong trinh than thiet",
    2: "Kenh so, xem xet nang han muc co chon loc",
    3: "Giu chan ca nhan hoa theo gia tri ky vong",
}
out = ex.assign(
    cluster_action=ex.cluster.map(ACTION),
    priority_rank=ex.gain.rank(ascending=False, method="first").astype(int),
    target_retention=(ex.gain > COST).astype(int),
)
out = out.sort_values("priority_rank")[
    [
        "CLIENTNUM",
        "cluster",
        "cluster_name",
        "p_churn",
        "annual_profit",
        "clv",
        "gain",
        "priority_rank",
        "target_retention",
        "cluster_action",
    ]
].round(3)
out.to_csv("retention_targets.csv", index=False, encoding="utf-8-sig")
print(
    "\nDanh sach muc tieu:",
    len(out),
    "| target_retention=1:",
    int(out.target_retention.sum()),
)
