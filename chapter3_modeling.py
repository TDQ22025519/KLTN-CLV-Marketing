"""
Chuong 3 - Xay dung mo hinh: du bao giu chan -> CLV -> K-Means -> danh gia -> so sanh thuat toan.
Chay sau chapter2_preprocessing.py (can bankchurners_clean.csv, bankchurners_model.csv, bank_clv.db).
Xuat: bankchurners_scored.csv, cap nhat bang customer_segment trong bank_clv.db, 3 hinh PNG.
"""

import sqlite3, json, warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
SEED = 42
df = pd.read_csv("bankchurners_clean.csv")
mdl = pd.read_csv("bankchurners_model.csv")
assert (df.CLIENTNUM.values == mdl.CLIENTNUM.values).all()
Z = mdl.drop(columns="CLIENTNUM")
y = df.churn.values
OUT = {}

# =============================================================== 3.1 DU BAO GIU CHAN
num_x = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]
cat_x = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]
X = pd.concat(
    [df[num_x], pd.get_dummies(df[cat_x], drop_first=True).astype(int)], axis=1
)
print("X churn:", X.shape)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000)
    ),
    "Random Forest": RandomForestClassifier(
        300, min_samples_leaf=5, n_jobs=-1, random_state=SEED
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, random_state=SEED
    ),
}
oof, rows = {}, []
for name, m in models.items():
    p = cross_val_predict(m, X, y, cv=skf, method="predict_proba")[:, 1]
    oof[name] = p
    rows.append(
        (
            name,
            roc_auc_score(y, p),
            average_precision_score(y, p),
            brier_score_loss(y, p),
            log_loss(y, p),
        )
    )
churn_tab = pd.DataFrame(
    rows, columns=["model", "AUC", "PR_AUC", "Brier", "LogLoss"]
).round(4)
print("CHURN MODELS (5-fold CV, out-of-fold):\n", churn_tab.to_string(index=False))
best = churn_tab.sort_values("AUC", ascending=False).iloc[0]["model"]
P_FLOOR = 0.05  # rui ro roi bo toi thieu (gia dinh), xem phan tich do nhay
raw_p = oof[best]
p_churn = np.clip(raw_p, P_FLOOR, 0.995)
print("Mo hinh duoc chon:", best)

# bang hieu chuan theo decile + lift
d = pd.DataFrame({"p": raw_p, "y": y})
d["decile"] = pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1
cal = (
    d.groupby("decile")
    .agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean"))
    .round(3)
)
print("HIEU CHUAN theo decile:\n", cal.to_string())
top10 = d.sort_values("p", ascending=False).head(int(len(d) * 0.1))
print(
    "Top 10% rui ro cao nhat bat duoc",
    round(top10.y.sum() / y.sum() * 100, 1),
    "% so churn | precision",
    round(top10.y.mean(), 3),
)
print(
    "Ti le KH co p_raw<0.05:",
    round((raw_p < 0.05).mean(), 3),
    "| p_raw trung binh:",
    round(raw_p.mean(), 3),
)

# do quan trong bien (hold-out)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)
gb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, random_state=SEED
).fit(Xtr, ytr)
pi = permutation_importance(
    gb, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=SEED
)
imp = (
    pd.Series(pi.importances_mean, index=X.columns)
    .sort_values(ascending=False)
    .head(8)
    .round(4)
)
print(
    "HOLD-OUT AUC GB:",
    round(roc_auc_score(yte, gb.predict_proba(Xte)[:, 1]), 4),
    "\nIMPORTANCE:\n",
    imp.to_string(),
)

# =============================================================== 3.2 TINH CLV
D_RATE, T, APR0, IC0 = 0.10, 5, 0.18, 0.015


def clv_calc(m, r, d=D_RATE, horizon=T):
    q = r / (1 + d)
    return m / (1 + d) * (1 - q**horizon) / (1 - q)


def profit_under(apr=APR0, ic=IC0):
    rev = df.Total_Trans_Amt * ic + df.Total_Revolving_Bal * apr + df.revenue_fee
    return rev - df.annual_cost


r = 1 - p_churn
df["p_churn"], df["p_retain"] = p_churn, r
df["clv"] = clv_calc(df.annual_profit.values, r)
s = df.clv.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(1)
print("CLV:\n", s.to_string())
srt = df.clv.sort_values(ascending=False)
pos = df.clv[df.clv > 0]
print(
    "CLV am:",
    int((df.clv < 0).sum()),
    "| top 10% khach chiem",
    round(srt.head(1013).sum() / df.clv.sum() * 100, 1),
    "% tong CLV | top 20%:",
    round(srt.head(2025).sum() / df.clv.sum() * 100, 1),
)
print(
    "CLV theo trang thai:",
    df.groupby("churn").clv.agg(["mean", "median"]).round(1).to_dict(),
)
print(
    "TONG CLV:",
    round(df.clv.sum()),
    "| tong neu r=1:",
    round(clv_calc(df.annual_profit.values, np.ones(len(df)) - 1e-9).sum()),
)

# doi chung & do nhay
cl_hist = df.annual_profit * df.Months_on_book / 12  # mo hinh lich su thô
print(
    "Spearman CLV vs annual_profit:",
    round(stats.spearmanr(df.clv, df.annual_profit)[0], 3),
    "| vs lich su:",
    round(stats.spearmanr(df.clv, cl_hist)[0], 3),
)
base = df.clv.values
top_base = set(np.argsort(-base)[:1013])
sens = []


def run(label, m=None, r_=None, d=D_RATE, h=T):
    mm = df.annual_profit.values if m is None else m
    rr = r if r_ is None else r_
    v = clv_calc(mm, rr, d, h)
    ov = len(top_base & set(np.argsort(-v)[:1013])) / 1013
    sens.append(
        (
            label,
            round(v.sum() / base.sum(), 3),
            round(stats.spearmanr(base, v)[0], 3),
            round(ov, 3),
        )
    )


run("Co so (d=10%, T=5, APR=18%, IC=1,5%)")
run("d = 8%", d=0.08)
run("d = 12%", d=0.12)
run("T = 3 nam", h=3)
run("T = 7 nam", h=7)
run("APR = 12%", m=profit_under(apr=0.12).values)
run("APR = 24%", m=profit_under(apr=0.24).values)
run("Interchange = 1,0%", m=profit_under(ic=0.010).values)
run("Interchange = 2,0%", m=profit_under(ic=0.020).values)
run("San churn 1% (gan nhu khong roi bo)", r_=1 - np.clip(raw_p, 0.01, 0.995))
run("San churn 10%", r_=1 - np.clip(raw_p, 0.10, 0.995))
run("San churn 15%", r_=1 - np.clip(raw_p, 0.15, 0.995))
run("Giu chan +/-: p_churn x1,5", r_=1 - np.clip(p_churn * 1.5, 0, 0.995))
run("Giu chan +/-: p_churn x0,5", r_=1 - p_churn * 0.5)
sens_tab = pd.DataFrame(
    sens, columns=["kich_ban", "tong_CLV/co_so", "Spearman", "trung_top10%"]
)
print("DO NHAY CLV:\n", sens_tab.to_string(index=False))

# =============================================================== 3.3 CHON K
Ks = range(2, 11)
rows = []
for k in Ks:
    km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
    lab = km.labels_
    labs = [
        KMeans(k, n_init=5, random_state=SEED + 10 + i).fit_predict(Z) for i in range(5)
    ]
    ari = np.mean([adjusted_rand_score(lab, l) for l in labs])
    rates = pd.Series(y).groupby(lab).mean()
    rows.append(
        (
            k,
            round(km.inertia_),
            round(silhouette_score(Z, lab), 3),
            round(davies_bouldin_score(Z, lab), 3),
            round(calinski_harabasz_score(Z, lab)),
            round(ari, 3),
            round(rates.max() - rates.min(), 3),
            int(pd.Series(lab).value_counts().min()),
        )
    )
ktab = pd.DataFrame(
    rows,
    columns=[
        "K",
        "inertia",
        "silhouette",
        "DB",
        "CH",
        "ARI_seed",
        "churn_spread",
        "min_size",
    ],
)
print("CHON K:\n", ktab.to_string(index=False))
ine = ktab.inertia.values
drop = -np.diff(ine)
print("Giam inertia:", dict(zip(list(Ks)[1:], drop.astype(int))))
# khuuyu elbow bang khoang cach toi duong thang
xs = np.arange(len(ine))
ys = (ine - ine.min()) / (ine.max() - ine.min())
xn = xs / xs.max()
dist = np.abs(ys - (1 - xn)) / np.sqrt(2)
print("Elbow (xa duong thang nhat): K =", list(Ks)[int(np.argmax(dist))])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(ktab.K, ktab.inertia, "o-")
ax[0].set_title("Elbow (inertia)")
ax[0].set_xlabel("K")
ax[1].plot(ktab.K, ktab.silhouette, "o-", color="tab:green")
ax[1].set_title("Silhouette")
ax[1].set_xlabel("K")
ax[2].plot(ktab.K, ktab.DB, "o-", color="tab:red")
ax[2].set_title("Davies-Bouldin (thấp tốt)")
ax[2].set_xlabel("K")
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig3_1_chon_K.png", dpi=150)
plt.close()

# =============================================================== phuong an B: them CLV vao phan cum
clv_z = (
    (
        np.sign(df.clv) * np.log1p(np.abs(df.clv))
        - (np.sign(df.clv) * np.log1p(np.abs(df.clv))).mean()
    )
    / (np.sign(df.clv) * np.log1p(np.abs(df.clv))).std()
).values
ZB = Z.copy()
ZB["clv_z"] = clv_z

# =============================================================== 3.4 CHOT K + HO SO CUM
K_FINAL = (
    int(json.load(open("k_final.json"))["k"])
    if __import__("os").path.exists("k_final.json")
    else 4
)
km = KMeans(K_FINAL, n_init=50, random_state=SEED).fit(Z)
lab = km.labels_
order = (
    df.groupby(lab).clv.mean().sort_values(ascending=False).index.tolist()
)  # 0 = CLV cao nhat
remap = {old: new for new, old in enumerate(order)}
df["cluster"] = [remap[l] for l in lab]
Z["cluster"] = df.cluster.values
raw_cols = [
    "Months_Inactive_12_mon",
    "Total_Trans_Ct",
    "avg_tx_value",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Relationship_Count",
    "tenure_years",
    "Total_Ct_Chng_Q4_Q1",
]
prof = df.groupby("cluster").agg(
    n=("clv", "size"),
    clv_mean=("clv", "mean"),
    clv_median=("clv", "median"),
    clv_sum=("clv", "sum"),
    churn=("churn", "mean"),
    p_churn=("p_churn", "mean"),
    profit=("annual_profit", "mean"),
    age=("Customer_Age", "mean"),
)
prof["share_n"] = prof.n / len(df) * 100
prof["share_clv"] = prof.clv_sum / df.clv.sum() * 100
print("HO SO CUM (K=%d):\n" % K_FINAL, prof.round(2).to_string())
print(
    "BIEN GOC TRUNG BINH:\n",
    df.groupby("cluster")[raw_cols].mean().round(2).to_string(),
)
print("Z-SCORE TAM CUM:\n", Z.groupby("cluster").mean().round(2).to_string())
print(
    "Hang the theo cum:\n",
    pd.crosstab(df.cluster, df.Card_Category, normalize="index").round(3).to_string(),
)
print(
    "Thu nhap theo cum:\n",
    pd.crosstab(df.cluster, df.Income_Category, normalize="index").round(2).to_string(),
)
print(
    "Gioi tinh theo cum:\n",
    pd.crosstab(df.cluster, df.Gender, normalize="index").round(3).to_string(),
)

ex = df[df.churn == 0]
risk = ex.groupby("cluster").agg(
    n_exist=("clv", "size"),
    clv_mean=("clv", "mean"),
    p_churn_mean=("p_churn", "mean"),
    n_high_risk=("p_churn", lambda x: int((x >= 0.5).sum())),
    clv_at_risk=("clv", lambda x: float((x * ex.loc[x.index, "p_churn"]).sum())),
)
print("KH CON LAI THEO CUM:\n", risk.round(2).to_string())
print(
    "KH con lai nguy co cao (p>=0.5):",
    int((ex.p_churn >= 0.5).sum()),
    "| CLV cua nhom nay:",
    round(ex.loc[ex.p_churn >= 0.5, "clv"].sum()),
)
# kiem dinh y nghia
groups = [df.clv[df.cluster == c] for c in sorted(df.cluster.unique())]
h, p_kw = stats.kruskal(*groups)
chi2, p_chi, _, _ = stats.chi2_contingency(pd.crosstab(df.cluster, df.churn))
eta2 = (
    1
    - sum(((g - g.mean()) ** 2).sum() for g in groups)
    / ((df.clv - df.clv.mean()) ** 2).sum()
)
print(
    f"Kruskal-Wallis CLV: H={h:.1f}, p={p_kw:.2e} | eta^2 CLV={eta2:.3f} | chi2 churn: chi2={chi2:.1f}, p={p_chi:.2e}"
)
Fs = {
    c: round(
        stats.f_oneway(*[Z.loc[Z.cluster == k, c] for k in sorted(Z.cluster.unique())])[
            0
        ]
    )
    for c in raw_cols
}
print(
    "F-stat tung bien (muc do phan biet cum):",
    dict(sorted(Fs.items(), key=lambda t: -t[1])),
)
sil_s = (
    pd.Series(
        __import__("sklearn.metrics", fromlist=["x"]).silhouette_samples(
            Z.drop(columns="cluster"), df.cluster
        )
    )
    .groupby(df.cluster.values)
    .mean()
    .round(3)
)
print("Silhouette tung cum:", sil_s.to_dict())

# on dinh: seed + bootstrap
labs_seed = [
    KMeans(K_FINAL, n_init=10, random_state=SEED + 100 + i).fit_predict(
        Z.drop(columns="cluster")
    )
    for i in range(10)
]
ari_seed = [adjusted_rand_score(lab, l) for l in labs_seed]
rng = np.random.default_rng(SEED)
ari_bs = []
Zf = Z.drop(columns="cluster").values
for _ in range(20):
    idx = rng.choice(len(Zf), int(0.8 * len(Zf)), replace=False)
    kb = KMeans(K_FINAL, n_init=10, random_state=int(rng.integers(1e6))).fit(Zf[idx])
    ari_bs.append(adjusted_rand_score(lab, kb.predict(Zf)))
print(
    "ARI 10 seed: mean=%.3f min=%.3f | ARI bootstrap 80%% x20: mean=%.3f min=%.3f"
    % (np.mean(ari_seed), np.min(ari_seed), np.mean(ari_bs), np.min(ari_bs))
)

# phuong an B
kmB = KMeans(K_FINAL, n_init=20, random_state=SEED).fit(ZB)
labB = kmB.labels_
gB = [df.clv[labB == c] for c in range(K_FINAL)]
eta2B = (
    1
    - sum(((g - g.mean()) ** 2).sum() for g in gB)
    / ((df.clv - df.clv.mean()) ** 2).sum()
)
rB = pd.Series(y).groupby(labB).mean()
print(
    "PA B (them CLV): silhouette=%.3f DB=%.3f eta2_CLV=%.3f churn_spread=%.3f ARI_vs_A=%.3f"
    % (
        silhouette_score(ZB, labB),
        davies_bouldin_score(ZB, labB),
        eta2B,
        rB.max() - rB.min(),
        adjusted_rand_score(lab, labB),
    )
)
print(
    "PA A: silhouette=%.3f DB=%.3f eta2_CLV=%.3f churn_spread=%.3f"
    % (
        silhouette_score(Zf, lab),
        davies_bouldin_score(Zf, lab),
        eta2,
        pd.Series(y).groupby(lab).mean().max() - pd.Series(y).groupby(lab).mean().min(),
    )
)


# =============================================================== 3.5 SO SANH THUAT TOAN
def metrics(name, l, Zm=Zf):
    mask = l >= 0
    ncl = len(set(l[mask]))
    if ncl < 2:
        return (
            name,
            ncl,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            round((~mask).mean() * 100, 1),
            0,
        )
    g = [df.clv.values[mask & (l == c)] for c in sorted(set(l[mask]))]
    et = (
        1
        - sum(((x - x.mean()) ** 2).sum() for x in g)
        / ((df.clv.values[mask] - df.clv.values[mask].mean()) ** 2).sum()
    )
    rt = pd.Series(y[mask]).groupby(l[mask]).mean()
    return (
        name,
        ncl,
        round(silhouette_score(Zm[mask], l[mask]), 3),
        round(davies_bouldin_score(Zm[mask], l[mask]), 3),
        round(et, 3),
        round(rt.max() - rt.min(), 3),
        round(adjusted_rand_score(lab[mask], l[mask]), 3),
        round((~mask).mean() * 100, 1),
        int(pd.Series(l[mask]).value_counts().min()),
    )


cmp_rows = [metrics("K-Means", lab)]
gm_seed = [
    adjusted_rand_score(
        GaussianMixture(K_FINAL, n_init=1, random_state=SEED + i).fit_predict(Zf),
        GaussianMixture(K_FINAL, n_init=1, random_state=SEED + 50 + i).fit_predict(Zf),
    )
    for i in range(5)
]
print("GMM on dinh giua cac lan chay (ARI):", np.round(gm_seed, 3))
hier = AgglomerativeClustering(K_FINAL, linkage="ward").fit_predict(Zf)
cmp_rows.append(metrics("Hierarchical (Ward)", hier))
gm = GaussianMixture(K_FINAL, covariance_type="full", n_init=5, random_state=SEED).fit(
    Zf
)
cmp_rows.append(metrics("GMM (full cov.)", gm.predict(Zf)))
bics = {
    k: round(
        GaussianMixture(k, covariance_type="full", n_init=3, random_state=SEED)
        .fit(Zf)
        .bic(Zf)
    )
    for k in range(2, 11)
}
print("GMM BIC theo K:", bics, "| K toi uu theo BIC:", min(bics, key=bics.get))
nn = NearestNeighbors(n_neighbors=2 * Zf.shape[1]).fit(Zf)
kd = np.sort(nn.kneighbors(Zf)[0][:, -1])
print("k-distance phan vi 50/90/95/99:", np.percentile(kd, [50, 90, 95, 99]).round(2))
db_rows = []
for eps in [1.0, 1.5, 2.0, 2.5]:
    l = DBSCAN(eps=eps, min_samples=2 * Zf.shape[1]).fit_predict(Zf)
    db_rows.append(
        (eps, len(set(l)) - (1 if -1 in l else 0), round((l == -1).mean() * 100, 1))
    )
    cmp_rows.append(metrics(f"DBSCAN eps={eps}", l))
print("DBSCAN:", db_rows)
cmp_tab = pd.DataFrame(
    cmp_rows,
    columns=[
        "thuat_toan",
        "so_cum",
        "silhouette",
        "DB",
        "eta2_CLV",
        "churn_spread",
        "ARI_vs_KMeans",
        "%_nhieu",
        "cum_nho_nhat",
    ],
)
print("SO SANH THUAT TOAN:\n", cmp_tab.to_string(index=False))

# =============================================================== hinh
pc = PCA(2, random_state=SEED).fit(Zf)
P = pc.transform(Zf)
print("PCA var:", pc.explained_variance_ratio_.round(3))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for c in sorted(df.cluster.unique()):
    m = df.cluster.values == c
    ax[0].scatter(P[m, 0], P[m, 1], s=4, alpha=0.45, label=f"Cụm {c}")
ax[0].set_title(
    "K-Means (K=%d) trên 2 thành phần chính (%.0f%% phương sai)"
    % (K_FINAL, pc.explained_variance_ratio_.sum() * 100)
)
ax[0].legend(markerscale=4)
ax[0].grid(alpha=0.3)
ax[1].boxplot(
    [df.clv[df.cluster == c] for c in sorted(df.cluster.unique())], showfliers=False
)
ax[1].set_xticklabels([f"Cụm {c}" for c in sorted(df.cluster.unique())])
ax[1].set_title("Phân phối CLV theo cụm (USD, ẩn ngoại lai)")
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig3_2_cum_va_CLV.png", dpi=150)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(df.clv, bins=60, color="tab:blue")
ax[0].set_title("Phân phối CLV (USD)")
ax[0].grid(alpha=0.3)
ax[1].plot(cal.index, cal.pred, "o-", label="Dự báo")
ax[1].plot(cal.index, cal.obs, "s-", label="Thực tế")
ax[1].set_title("Hiệu chuẩn xác suất churn theo decile (%s)" % best)
ax[1].legend()
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig3_3_CLV_va_hieu_chuan.png", dpi=150)
plt.close()

# =============================================================== xuat
NAMES = (
    json.load(open("cluster_names.json"))
    if __import__("os").path.exists("cluster_names.json")
    else {}
)
df["cluster_name"] = (
    df.cluster.astype(str).map(NAMES).fillna("Cụm " + df.cluster.astype(str))
)
df.to_csv("bankchurners_scored.csv", index=False)
con = sqlite3.connect("bank_clv.db")
con.execute("DELETE FROM customer_segment")
con.executemany(
    "INSERT INTO customer_segment VALUES (?,?,?,?,?)",
    df[["CLIENTNUM", "cluster", "cluster_name", "clv", "p_retain"]].itertuples(
        index=False, name=None
    ),
)
con.commit()
q = """SELECT s.cluster_id, s.cluster_name, COUNT(*) n, ROUND(AVG(s.clv),1) avg_clv, ROUND(SUM(s.clv)) total_clv,
              ROUND(AVG(a.churn),3) churn_rate
       FROM customer_segment s JOIN card_account a USING(customer_id) GROUP BY s.cluster_id ORDER BY s.cluster_id"""
print("SQL CUM:\n", pd.read_sql(q, con).to_string(index=False))
con.close()
