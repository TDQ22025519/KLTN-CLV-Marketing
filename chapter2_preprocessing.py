"""
Chuong 2 - Tien xu ly du lieu BankChurners (the tin dung) cho do an CLV + K-Means.
Chay: python chapter2_preprocessing.py  (can BankChurners.csv cung thu muc)
Xuat: bankchurners_clean.csv, bankchurners_model.csv, bank_clv.db (SQLite)
"""
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer

SEED = 42
raw = pd.read_csv("BankChurners.csv", encoding="utf-8-sig")
raw.columns = [str(c).replace("\ufeff", "").strip() for c in raw.columns]   # bo BOM / khoang trang
print("RAW", raw.shape)
print("Cac cot:", list(raw.columns))

# kiem tra cac cot bat buoc
required = ["CLIENTNUM", "Attrition_Flag", "Customer_Age", "Gender", "Dependent_count", "Education_Level",
            "Marital_Status", "Income_Category", "Card_Category", "Months_on_book", "Total_Relationship_Count",
            "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
            "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
            "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio"]
missing_cols = [c for c in required if c not in raw.columns]
if missing_cols:
    raise SystemExit(f"File thieu cot bat buoc: {missing_cols}. Kiem tra lai file BankChurners.csv.")

# ---------------------------------------------------------------- 2.2 lam sach
# Hai cot Naive_Bayes_Classifier_... (neu co) la dau ra cua mot mo hinh da biet nhan -> ro ri nhan, phai loai.
# Mot so ban tai ve da bo san hai cot nay; khi do bo qua buoc kiem tra.
nb_cols = [c for c in raw.columns if "naive_bayes" in c.lower()]
if nb_cols:
    auc_leak = roc_auc_score((raw.Attrition_Flag == "Attrited Customer").astype(int), raw[nb_cols[0]])
    print("AUC cot Naive Bayes so voi nhan:", round(auc_leak, 4), "-> loai bo", len(nb_cols), "cot")
else:
    print("Khong co cot Naive_Bayes trong file (da duoc loai san) -> bo qua buoc kiem tra ro ri nhan")
df = raw.drop(columns=nb_cols).copy()
df.columns = [c.strip() for c in df.columns]
print("trung CLIENTNUM:", df.CLIENTNUM.duplicated().sum(), "| trung dong:", df.duplicated().sum())
df["churn"] = (df.Attrition_Flag == "Attrited Customer").astype(int)
df = df.drop(columns="Attrition_Flag")

# kiem tra mien gia tri
checks = {
    "tuoi 18-100": df.Customer_Age.between(18, 100).all(),
    "Months_on_book >= 0": (df.Months_on_book >= 0).all(),
    "Credit_Limit > 0": (df.Credit_Limit > 0).all(),
    "Total_Revolving_Bal <= Credit_Limit": (df.Total_Revolving_Bal <= df.Credit_Limit).all(),
    "Utilization in [0,1]": df.Avg_Utilization_Ratio.between(0, 1).all(),
    "Open_To_Buy = Limit - Revolving": np.allclose(df.Avg_Open_To_Buy, df.Credit_Limit - df.Total_Revolving_Bal),
    "Months_on_book <= (tuoi-18)*12": (df.Months_on_book <= (df.Customer_Age - 18) * 12).all(),
}
print("KIEM TRA:", checks)

# ---------------------------------------------------------------- 2.3 gia tri thieu
unk = {c: int((df[c] == "Unknown").sum()) for c in ["Education_Level", "Marital_Status", "Income_Category"]}
print("UNKNOWN:", unk, {k: round(v / len(df) * 100, 1) for k, v in unk.items()})
for c in unk:
    ct = pd.crosstab(df[c] == "Unknown", df.churn)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    print(f"  {c}: churn khi Unknown={df.loc[df[c]=='Unknown','churn'].mean():.3f} vs khac={df.loc[df[c]!='Unknown','churn'].mean():.3f}, p={p:.3f}")
df["any_unknown"] = (df[list(unk)] == "Unknown").any(axis=1).astype(int)
print("dong co it nhat 1 Unknown:", df.any_unknown.sum(), round(df.any_unknown.mean() * 100, 1))
# giu "Unknown" nhu mot nhom rieng (chi dung de mo ta cum, khong dua vao K-Means)

# ---------------------------------------------------------------- 2.4 outlier
num = ["Customer_Age", "Months_on_book", "Total_Relationship_Count", "Months_Inactive_12_mon",
       "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal", "Total_Amt_Chng_Q4_Q1",
       "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio"]
rows = []
for c in num:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    z = int((np.abs(stats.zscore(df[c])) > 3).sum())
    rows.append((c, round(df[c].skew(), 2), n_out, round(n_out / len(df) * 100, 1), z))
print("OUTLIER:\n", pd.DataFrame(rows, columns=["bien", "skew", "n_IQR", "pct_IQR", "n_z3"]).to_string(index=False))

# ---------------------------------------------------------------- 2.5 feature engineering
APR, INTERCHANGE, RISK_COST, SERVICE_BASE, COST_PER_CONTACT = 0.18, 0.015, 0.03, 20.0, 5.0
ANNUAL_FEE = {"Blue": 0.0, "Silver": 50.0, "Gold": 100.0, "Platinum": 200.0}
df["tenure_years"] = df.Months_on_book / 12
df["avg_tx_value"] = df.Total_Trans_Amt / df.Total_Trans_Ct
df["is_revolver"] = (df.Total_Revolving_Bal > 0).astype(int)
df["revenue_interchange"] = df.Total_Trans_Amt * INTERCHANGE
df["revenue_interest"] = df.Total_Revolving_Bal * APR
df["revenue_fee"] = df.Card_Category.map(ANNUAL_FEE)
df["annual_revenue"] = df.revenue_interchange + df.revenue_interest + df.revenue_fee
df["annual_cost"] = SERVICE_BASE + COST_PER_CONTACT * df.Contacts_Count_12_mon + RISK_COST * df.Total_Revolving_Bal
df["annual_profit"] = df.annual_revenue - df.annual_cost
df["engagement_drop"] = (df.Total_Ct_Chng_Q4_Q1 < 0.5).astype(int)
print("annual_profit:", df.annual_profit.describe().round(1).to_dict(), "| am:", (df.annual_profit < 0).sum())
print("churn theo nhom loi nhuan am:", df.groupby(df.annual_profit < 0).churn.mean().round(3).to_dict())

# ---------------------------------------------------------------- 2.6 lech + chuan hoa
cluster_vars = ["Months_Inactive_12_mon", "Total_Trans_Ct", "Total_Trans_Amt", "Credit_Limit",
                "Total_Revolving_Bal", "Total_Relationship_Count", "tenure_years", "Total_Ct_Chng_Q4_Q1"]
skewed = ["Total_Trans_Amt", "Credit_Limit", "Total_Ct_Chng_Q4_Q1"]  # Revolving_Bal: log1p lam lech trai (-1.15) nen giu nguyen
X0 = df[cluster_vars].copy()
print("SKEW truoc:", X0[skewed].skew().round(2).to_dict())
X1 = X0.copy()
for c in skewed:
    X1[c] = np.log1p(X1[c])
print("SKEW sau log1p:", X1[skewed].skew().round(2).to_dict())
X2 = X1.copy()
for c in cluster_vars:
    lo, hi = X2[c].quantile([.01, .99]); X2[c] = X2[c].clip(lo, hi)

from sklearn.metrics import adjusted_rand_score
def score(M, k):
    labs = [KMeans(k, n_init=10, random_state=SEED + i).fit_predict(M) for i in range(3)]
    lab = labs[0]
    rates = pd.Series(df.churn.values).groupby(lab).mean()
    ari = np.mean([adjusted_rand_score(labs[0], labs[j]) for j in (1, 2)])
    return (round(silhouette_score(M, lab), 3), round(davies_bouldin_score(M, lab), 3),
            round(rates.max() - rates.min(), 3), round(ari, 3))

variants = {
    "Khong chuan hoa": X0.values,
    "MinMax (khong log)": MinMaxScaler().fit_transform(X0),
    "Standard (khong log)": StandardScaler().fit_transform(X0),
    "RobustScaler (khong log)": RobustScaler().fit_transform(X0),
    "Log + MinMax": MinMaxScaler().fit_transform(X1),
    "Log + Standard": StandardScaler().fit_transform(X1),
    "Log + Winsor + Standard": StandardScaler().fit_transform(X2),
    "Yeo-Johnson (PowerTransformer)": PowerTransformer().fit_transform(X0),
}
print("SO SANH CHUAN HOA (K=4): (Silhouette, DB, bien do churn giua cum, ARI on dinh)")
for k, M in variants.items():
    print(f"  {k}: {score(M, 4)}")

# ---------------------------------------------------------------- 2.7 tuong quan, VIF
corr = df[num].corr(method="spearman")
high = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(num) for b in num[i + 1:] if abs(corr.loc[a, b]) > 0.7]
print("CAP |rho|>0.7:", high)

def vif(M):
    out = {}
    A = np.asarray(M, float)
    for j, name in enumerate(M.columns):
        y = A[:, j]; Xo = np.delete(A, j, axis=1)
        Xo = np.column_stack([np.ones(len(Xo)), Xo])
        beta = np.linalg.lstsq(Xo, y, rcond=None)[0]
        r2 = 1 - ((y - Xo @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[name] = round(1 / (1 - r2), 2)
    return out
print("VIF tap day du:", vif(pd.DataFrame(StandardScaler().fit_transform(df[num]), columns=num)))
print("VIF tap chon:", vif(pd.DataFrame(variants["Log + Winsor + Standard"], columns=cluster_vars)))
alt = [c if c != "Total_Trans_Amt" else "avg_tx_value" for c in cluster_vars]
XA = df[alt].copy()
for c in ["avg_tx_value", "Credit_Limit", "Total_Ct_Chng_Q4_Q1"]:
    XA[c] = np.log1p(XA[c])
print("VIF phuong an thay Trans_Amt bang avg_tx_value:", vif(pd.DataFrame(StandardScaler().fit_transform(XA), columns=alt)))
print("PA avg_tx_value:", score(StandardScaler().fit_transform(XA), 4))
print("so gia tri bi winsorize:", int(sum(((X1[c] < X1[c].quantile(.01)) | (X1[c] > X1[c].quantile(.99))).sum() for c in cluster_vars)))
print("Tuong quan voi churn (Spearman):",
      df[cluster_vars].apply(lambda s: stats.spearmanr(s, df.churn)[0]).round(2).to_dict())

# ---------------------------------------------------------------- bo bien CUOI CUNG cho K-Means
# Thay Total_Trans_Amt bang avg_tx_value de giam da cong tuyen voi Total_Trans_Ct (VIF 5.9 -> 1.6)
final_vars = alt
XF = df[final_vars].copy()
print("SKEW avg_tx_value truoc/sau log1p:", round(XF.avg_tx_value.skew(), 2), round(np.log1p(XF.avg_tx_value).skew(), 2))
for c in ["avg_tx_value", "Credit_Limit", "Total_Ct_Chng_Q4_Q1"]:
    XF[c] = np.log1p(XF[c])
for c in final_vars:
    lo, hi = XF[c].quantile([.01, .99]); XF[c] = XF[c].clip(lo, hi)
sc = StandardScaler().fit(XF)
model = df[["CLIENTNUM"]].join(pd.DataFrame(sc.transform(XF), columns=final_vars, index=df.index))
print("Bien cuoi cung:", final_vars, "| mean~0:", model[final_vars].mean().abs().max().round(6), "| std~1:", model[final_vars].std().round(3).unique())
df.to_csv("bankchurners_clean.csv", index=False)
model.to_csv("bankchurners_model.csv", index=False)

# ---------------------------------------------------------------- 2.8 CSDL (SQLite)
con = sqlite3.connect("bank_clv.db")
cur = con.cursor()
cur.executescript("""
DROP TABLE IF EXISTS customer; DROP TABLE IF EXISTS card_account;
DROP TABLE IF EXISTS activity_12m; DROP TABLE IF EXISTS customer_segment;
CREATE TABLE customer (customer_id INTEGER PRIMARY KEY, age INT, gender TEXT, dependents INT,
  education TEXT, marital_status TEXT, income_category TEXT);
CREATE TABLE card_account (customer_id INTEGER PRIMARY KEY REFERENCES customer, card_category TEXT,
  months_on_book INT, relationship_count INT, credit_limit REAL, churn INT);
CREATE TABLE activity_12m (customer_id INTEGER PRIMARY KEY REFERENCES customer, months_inactive INT,
  contacts_count INT, revolving_bal REAL, trans_amt REAL, trans_ct INT, amt_chng_q4q1 REAL,
  ct_chng_q4q1 REAL, utilization REAL);
CREATE TABLE customer_segment (customer_id INTEGER PRIMARY KEY REFERENCES customer, cluster_id INT,
  cluster_name TEXT, clv REAL, p_retain REAL);
""")
d = df
cur.executemany("INSERT INTO customer VALUES (?,?,?,?,?,?,?)", d[["CLIENTNUM", "Customer_Age", "Gender",
    "Dependent_count", "Education_Level", "Marital_Status", "Income_Category"]].itertuples(index=False, name=None))
cur.executemany("INSERT INTO card_account VALUES (?,?,?,?,?,?)", d[["CLIENTNUM", "Card_Category", "Months_on_book",
    "Total_Relationship_Count", "Credit_Limit", "churn"]].itertuples(index=False, name=None))
cur.executemany("INSERT INTO activity_12m VALUES (?,?,?,?,?,?,?,?,?)", d[["CLIENTNUM", "Months_Inactive_12_mon",
    "Contacts_Count_12_mon", "Total_Revolving_Bal", "Total_Trans_Amt", "Total_Trans_Ct", "Total_Amt_Chng_Q4_Q1",
    "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio"]].itertuples(index=False, name=None))
con.commit()
q = """SELECT a.card_category, COUNT(*) n, ROUND(AVG(a.churn),3) churn_rate,
              ROUND(AVG(t.trans_amt),0) avg_trans_amt, ROUND(AVG(a.credit_limit),0) avg_limit
       FROM card_account a JOIN activity_12m t USING(customer_id) GROUP BY a.card_category ORDER BY n DESC"""
print("SQL churn theo hang the:\n", pd.read_sql(q, con).to_string(index=False))
q2 = """SELECT months_inactive, COUNT(*) n, ROUND(AVG(a.churn),3) churn_rate
        FROM activity_12m t JOIN card_account a USING(customer_id) GROUP BY months_inactive ORDER BY 1"""
print("SQL churn theo thang khong hoat dong:\n", pd.read_sql(q2, con).to_string(index=False))
con.close()
print("Final:", df.shape, "| mo hinh:", model.shape)
