import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

st.set_page_config(page_title="تطبيق التنبؤ بالمبيعات", layout="wide")
st.title("تطبيق التنبؤ بالمبيعات (Streamlit)")
st.caption("ارفع ملف CSV يحتوي على عمودي `date` و `sales` أو جرّب البيانات التجريبية الجاهزة.")


def generate_sample_data(days: int = 365, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    trend = np.linspace(120, 220, days)
    weekly = 30 * np.sin(2 * np.pi * dates.dayofweek / 7)
    yearly = 25 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    noise = rng.normal(0, 12, size=days)
    sales = np.maximum(15, np.round(trend + weekly + yearly + noise, 2))
    return pd.DataFrame({"date": dates, "sales": sales})


def load_sales_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return generate_sample_data()

    df = pd.read_csv(uploaded_file)
    cols_map = {c.lower().strip(): c for c in df.columns}
    if "date" not in cols_map or "sales" not in cols_map:
        st.error("الملف يجب أن يحتوي على عمودين باسم `date` و `sales`.")
        st.stop()

    df = df[[cols_map["date"], cols_map["sales"]]].rename(
        columns={cols_map["date"]: "date", cols_map["sales"]: "sales"}
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna().sort_values("date").drop_duplicates(subset=["date"])

    full_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = (
        df.set_index("date")
        .reindex(full_dates)
        .interpolate(method="time")
        .reset_index()
        .rename(columns={"index": "date"})
    )
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["dayofweek"] = data["date"].dt.dayofweek
    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["is_weekend"] = (data["dayofweek"] >= 5).astype(int)

    for lag in [1, 7, 14, 28]:
        data[f"lag_{lag}"] = data["sales"].shift(lag)

    data["rolling_7"] = data["sales"].shift(1).rolling(7).mean()
    data["rolling_14"] = data["sales"].shift(1).rolling(14).mean()
    data["rolling_28"] = data["sales"].shift(1).rolling(28).mean()
    return data


def predict_next_days(
    history_df: pd.DataFrame, model: GradientBoostingRegressor, horizon: int
) -> pd.DataFrame:
    work_df = history_df[["date", "sales"]].copy().reset_index(drop=True)
    predictions = []

    for _ in range(horizon):
        next_date = work_df["date"].iloc[-1] + pd.Timedelta(days=1)
        temp_df = pd.concat(
            [work_df, pd.DataFrame({"date": [next_date], "sales": [np.nan]})],
            ignore_index=True,
        )
        feat_row = create_features(temp_df).iloc[[-1]]
        feature_cols = [c for c in feat_row.columns if c not in ("date", "sales")]

        pred_val = max(0.0, float(model.predict(feat_row[feature_cols])[0]))
        work_df = pd.concat(
            [work_df, pd.DataFrame({"date": [next_date], "sales": [pred_val]})],
            ignore_index=True,
        )
        predictions.append({"date": next_date, "predicted_sales": round(pred_val, 2)})

    return pd.DataFrame(predictions)


# الشريط الجانبي للإعدادات
st.sidebar.header("الإعدادات")
uploaded_file = st.sidebar.file_uploader("رفع ملف المبيعات (CSV)", type=["csv"])
horizon = st.sidebar.slider("عدد أيام التنبؤ المستقبلية", min_value=7, max_value=90, value=30)
val_days = st.sidebar.slider("فترة الاختبار (Validation Days)", min_value=14, max_value=90, value=30)
n_estimators = st.sidebar.select_slider(
    "عدد الأشجار (n_estimators)", options=[100, 200, 300], value=200
)

df = load_sales_data(uploaded_file)

if len(df) < val_days + 35:
    st.warning("البيانات قصيرة مقارنة بفترة الاختبار؛ تم تقليص فترة الاختبار تلقائيًا.")
    val_days = max(7, len(df) // 5)

feat_df = create_features(df).dropna().reset_index(drop=True)
feature_cols = [c for c in feat_df.columns if c not in ("date", "sales")]

train_df = feat_df.iloc[:-val_days]
test_df = feat_df.iloc[-val_days:]

val_model = GradientBoostingRegressor(n_estimators=n_estimators, random_state=42)
val_model.fit(train_df[feature_cols], train_df["sales"])

val_pred = val_model.predict(test_df[feature_cols])
mae = mean_absolute_error(test_df["sales"], val_pred)
rmse = root_mean_squared_error(test_df["sales"], val_pred)

# تدريب النموذج النهائي على كامل البيانات
full_model = GradientBoostingRegressor(n_estimators=n_estimators, random_state=42)
full_model.fit(feat_df[feature_cols], feat_df["sales"])
forecast_df = predict_next_days(df, full_model, horizon)

# المؤشرات الأساسية
m1, m2, m3 = st.columns(3)
m1.metric("متوسط الخطأ المطلق (MAE)", f"{mae:,.2f}")
m2.metric("جذر متوسط مربع الخطأ (RMSE)", f"{rmse:,.2f}")
m3.metric(f"مجموع التنبؤ لـ {horizon} يوم", f"{forecast_df['predicted_sales'].sum():,.2f}")

# رسم بياني يجمع آخر 90 يومًا والتنبؤ القادم
hist_part = df.tail(90).set_index("date")[["sales"]].rename(columns={"sales": "المبيعات الفعلية"})
pred_part = forecast_df.set_index("date")[["predicted_sales"]].rename(
    columns={"predicted_sales": "المبيعات المتوقعة"}
)
chart_data = pd.concat([hist_part, pred_part], axis=0)

st.subheader("الرسم البياني للمبيعات والتنبؤ")
st.line_chart(chart_data)

# جدول التنبؤ والتحميل
st.subheader("جدول التنبؤات المستقبلية")
st.dataframe(forecast_df, use_container_width=True)

st.download_button(
    label="تحميل نتائج التنبؤ (CSV)",
    data=forecast_df.to_csv(index=False).encode("utf-8"),
    file_name="sales_forecast.csv",
    mime="text/csv",
)
