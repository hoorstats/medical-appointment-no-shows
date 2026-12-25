"""
Medical Appointment No Shows Analysis
تحليل عدم الحضور للمواعيد الطبية
------------------------------------------------
تشغيل:  python no_show_analysis.py KaggleV2-May-2016.csv
المخرجات: cleaned_appointments.csv  +  results.json
المكتبات: pandas, numpy, scipy, statsmodels
"""
import sys, json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

path = sys.argv[1] if len(sys.argv) > 1 else "KaggleV2-May-2016.csv"
raw = pd.read_csv(path)
log = {"rows_raw": len(raw)}

# ============ 1) التنظيف ============
df = raw.rename(columns={"Hipertension": "Hypertension", "Handcap": "Handicap",
                         "No-show": "NoShow", "PatientId": "PatientID"}).copy()
log["missing_values"] = int(df.isna().sum().sum())
log["duplicate_appointment_ids"] = int(df.AppointmentID.duplicated().sum())
log["repeat_patients_rows"] = int(df.PatientID.duplicated().sum())  # طبيعي: مريض بعدة مواعيد

# التواريخ
df["ScheduledDay"] = pd.to_datetime(df.ScheduledDay, utc=True).dt.tz_localize(None)
df["AppointmentDay"] = pd.to_datetime(df.AppointmentDay, utc=True).dt.tz_localize(None)

# مدة الانتظار بالأيام (تاريخ الموعد - تاريخ الحجز، على مستوى اليوم)
df["WaitDays"] = (df.AppointmentDay.dt.normalize() - df.ScheduledDay.dt.normalize()).dt.days

# القيم غير المنطقية
bad_age = (df.Age < 0) | (df.Age > 110)
bad_wait = df.WaitDays < 0            # الموعد قبل الحجز = خطأ إدخال
log["removed_bad_age"] = int(bad_age.sum())
log["removed_negative_wait"] = int(bad_wait.sum())
df = df[~bad_age & ~bad_wait].copy()

# متغيرات مشتقة
df["NoShowFlag"] = (df.NoShow == "Yes").astype(int)
df["HandicapAny"] = (df.Handicap > 0).astype(int)
df["AgeGroup"] = pd.cut(df.Age, [-1, 12, 17, 35, 59, 120],
                        labels=["0-12", "13-17", "18-35", "36-59", "60+"])
df["WaitGroup"] = pd.cut(df.WaitDays, [-1, 0, 3, 7, 14, 400],
                         labels=["Same day", "1-3", "4-7", "8-14", "15+"])
df["Weekday"] = df.AppointmentDay.dt.day_name()
df["Chronic"] = ((df.Hypertension + df.Diabetes) > 0).astype(int)
log["rows_clean"] = len(df)
log["no_show_rate"] = round(df.NoShowFlag.mean() * 100, 2)

# ============ 2) الإحصاء الوصفي ============
log["age_mean"] = round(df.Age.mean(), 1)
log["age_median"] = float(df.Age.median())
log["wait_mean"] = round(df.WaitDays.mean(), 1)
log["wait_median"] = float(df.WaitDays.median())

def rate_by(col):
    t = df.groupby(col, observed=True).NoShowFlag.agg(["mean", "count"])
    return {str(k): {"rate": round(v["mean"] * 100, 1), "n": int(v["count"])}
            for k, v in t.iterrows()}

for c in ["Gender", "AgeGroup", "WaitGroup", "SMS_received", "Scholarship",
          "Hypertension", "Diabetes", "Alcoholism", "HandicapAny", "Weekday"]:
    log["rate_" + c] = rate_by(c)

nb = df.groupby("Neighbourhood").NoShowFlag.agg(["mean", "count"])
nb = nb[nb["count"] >= 500].sort_values("mean", ascending=False)
log["rate_Neighbourhood_top"] = {k: {"rate": round(v["mean"]*100, 1), "n": int(v["count"])}
                                 for k, v in nb.head(8).iterrows()}

# ============ 3) الاختبارات ============
def chi_test(col):
    ct = pd.crosstab(df[col], df.NoShowFlag)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return {"chi2": round(chi2, 1), "df": int(dof), "p": float(p), "cramers_v": round(v, 3)}

log["chi_square"] = {c: chi_test(c) for c in
    ["Gender", "AgeGroup", "WaitGroup", "SMS_received", "Scholarship",
     "Hypertension", "Diabetes", "Alcoholism", "HandicapAny", "Weekday"]}

# اختبارات الفروق: العمر ومدة الانتظار (توزيعاتها ملتوية => Mann-Whitney)
for v in ["Age", "WaitDays"]:
    a = df.loc[df.NoShowFlag == 1, v]; b = df.loc[df.NoShowFlag == 0, v]
    u, p = stats.mannwhitneyu(a, b)
    log["mannwhitney_" + v] = {"median_noshow": float(a.median()), "median_show": float(b.median()),
                               "U": float(u), "p": float(p)}

# مفارقة الرسائل: SMS مقابل عدم الحضور داخل كل فئة انتظار
log["sms_by_wait"] = {str(g): {str(s): round(x.NoShowFlag.mean()*100, 1) for s, x in d.groupby("SMS_received")}
                      for g, d in df.groupby("WaitGroup", observed=True)}

# ============ 4) انحدار لوجستي متعدد ============
X = df[["Age", "SMS_received", "Scholarship", "Hypertension",
        "Diabetes", "Alcoholism", "HandicapAny"]].copy()
X["Male"] = (df.Gender == "M").astype(int)
# مدة الانتظار كفئات (المرجع: نفس اليوم) لأن أثرها غير خطي
wait = pd.get_dummies(df.WaitGroup, prefix="W").drop(columns="W_Same day").astype(int)
X = X.join(wait)
X = sm.add_constant(X)
m = sm.Logit(df.NoShowFlag, X).fit(disp=0)
ci = np.exp(m.conf_int())
log["logit"] = {k: {"OR": round(float(np.exp(m.params[k])), 3),
                    "ci": [round(float(ci.loc[k, 0]), 3), round(float(ci.loc[k, 1]), 3)],
                    "p": float(m.pvalues[k])} for k in m.params.index if k != "const"}
log["logit_pseudo_r2"] = round(float(m.prsquared), 4)

df.to_csv("cleaned_appointments.csv", index=False)
json.dump(log, open("results.json", "w"), ensure_ascii=False, indent=2, default=str)
print(json.dumps(log, ensure_ascii=False, indent=1, default=str))
