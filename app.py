import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="西屯區住宅大樓自動估價網站 (AVM)",
    page_icon="🏢",
    layout="wide",
)

DATA_FILE = "西屯住宅大樓_練習資料.xlsx"


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        c_low = cand.strip().lower()
        if c_low in cols_lower:
            return cols_lower[c_low]
    return None


def _metrics_from_actual_pred(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, float]:
    mask = np.isfinite(actual) & np.isfinite(pred) & (actual > 0) & (pred > 0)
    a = actual[mask]
    p = pred[mask]
    ape = np.abs(p - a) / a
    mape = float(np.mean(ape) * 100.0)
    medae_pct = float(np.median(ape) * 100.0)
    hit10 = float(np.mean(ape <= 0.10) * 100.0)
    hit20 = float(np.mean(ape <= 0.20) * 100.0)
    return mape, medae_pct, hit10, hit20


@st.cache_data(show_spinner="正在載入西屯住宅大樓實價資料並訓練迴歸模型...")
def load_and_fit_model(file_path: str):
    raw_df = pd.read_excel(file_path)
    df = raw_df.copy()

    price_col = _pick_col(df, ["total_adj", "price_adj", "adj_price", "total_price", "總價_調整", "調整後總價", "總價"])
    area_col = _pick_col(df, ["area", "total_area", "building_area", "面積", "建物移轉總面積"])
    age_col = _pick_col(df, ["age", "house_age", "building_age", "屋齡"])
    floor_col = _pick_col(df, ["floor", "移轉層次", "樓層"])
    total_floor_col = _pick_col(df, ["total_floor", "floors", "總樓層數", "總樓層"])
    parking_col = _pick_col(df, ["parking", "park_num", "car_num", "車位數", "車位"])
    mrt_open_col = _pick_col(df, ["mrt_open", "mrt_opened"])
    plan_col = _pick_col(df, ["plan", "detail_plan", "zoning_plan", "細部計畫區", "都市計畫"])
    split_col = _pick_col(df, ["split", "test_split", "is_test", "train_test"])
    bldg_col = _pick_col(df, ["bldg_id", "building_id", "社區編號", "建物編號"])

    if price_col is None or area_col is None:
        raise ValueError(
            f"找不到價格或面積欄位，現有欄位為：{list(df.columns)}。"
            "請確認 Excel 欄位名稱或調整 _pick_col 候選清單。"
        )

    df["_price"] = pd.to_numeric(df[price_col], errors="coerce")
    df["_area"] = pd.to_numeric(df[area_col], errors="coerce")
    df["_age"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else 15.0
    df["_floor"] = pd.to_numeric(df[floor_col], errors="coerce") if floor_col else 5.0
    df["_total_floor"] = pd.to_numeric(df[total_floor_col], errors="coerce") if total_floor_col else 12.0
    df["_parking"] = pd.to_numeric(df[parking_col], errors="coerce").fillna(0.0) if parking_col else 0.0
    df["_mrt_open"] = pd.to_numeric(df[mrt_open_col], errors="coerce").fillna(1.0) if mrt_open_col else 1.0

    for col_name, default_val in [
        ("_age", 15.0),
        ("_floor", 5.0),
        ("_total_floor", 12.0),
    ]:
        med_val = float(df[col_name].median()) if df[col_name].notna().any() else default_val
        df[col_name] = df[col_name].fillna(med_val)

    valid_mask = (
        np.isfinite(df["_price"])
        & (df["_price"] > 0)
        & np.isfinite(df["_area"])
        & (df["_area"] > 0)
        & np.isfinite(df["_age"])
        & (df["_age"] >= 0)
        & np.isfinite(df["_floor"])
        & np.isfinite(df["_total_floor"])
        & (df["_total_floor"] >= 1)
    )
    df = df.loc[valid_mask].copy()

    # 若價格單位疑似以「元」計而非「萬元」（例如中位數大於 100,000），自動換算為萬元
    price_unit_scale = 10000.0 if float(df["_price"].median()) > 100000.0 else 1.0
    df["_price_wan"] = df["_price"] / price_unit_scale

    df["ln_total_adj"] = np.log(df["_price_wan"])
    df["ln_area"] = np.log(df["_area"])
    df["floor_ratio"] = np.clip(df["_floor"] / np.maximum(df["_total_floor"], 1.0), 0.0, 1.5)

    # 細部計畫區（以 plan01 為基準組）
    if plan_col:
        raw_plans = df[plan_col].astype(str).str.strip().replace({"": "其他", "nan": "其他", "None": "其他"})
    else:
        raw_plans = pd.Series(["plan01"] * len(df), index=df.index)

    plan_counts = raw_plans.value_counts()
    rare_plans = set(plan_counts[plan_counts < 30].index)
    df["_plan_clean"] = raw_plans.where(~raw_plans.isin(rare_plans), "其他細部計畫區")

    base_plan = "plan01" if "plan01" in df["_plan_clean"].values else str(df["_plan_clean"].value_counts().index[0])
    plan_dummies = pd.get_dummies(df["_plan_clean"], prefix="plan", dtype=float)
    base_col_name = f"plan_{base_plan}"
    if base_col_name in plan_dummies.columns:
        plan_dummies = plan_dummies.drop(columns=[base_col_name])

    # 其他數值型區位/環境變數（自動納入，排除敏感或 ID 欄位）
    exclude_cols = {
        price_col, area_col, age_col, floor_col, total_floor_col, parking_col,
        mrt_open_col, plan_col, split_col, bldg_col,
        "_price", "_area", "_age", "_floor", "_total_floor", "_parking",
        "_mrt_open", "_price_wan", "ln_total_adj", "ln_area", "floor_ratio", "_plan_clean",
    }
    extra_num_cols = []
    for c in df.columns:
        if c in exclude_cols or str(c).startswith("ln_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            non_na = df[c].notna().sum()
            if non_na > len(df) * 0.5 and df[c].nunique(dropna=True) > 1:
                med = float(df[c].median())
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(med)
                extra_num_cols.append(c)

    base_features = pd.DataFrame(
        {
            "ln_area": df["ln_area"],
            "age": df["_age"],
            "floor": df["_floor"],
            "total_floor": df["_total_floor"],
            "floor_ratio": df["floor_ratio"],
            "parking": df["_parking"],
            "mrt_open": df["_mrt_open"],
        },
        index=df.index,
    )
    for c in extra_num_cols:
        base_features[c] = df[c].astype(float)

    X_full = pd.concat([base_features, plan_dummies], axis=1)
    y_full = df["ln_total_adj"].astype(float)

    # 全樣本迴歸模型（用於係數表與白話解讀）
    full_model = LinearRegression()
    full_model.fit(X_full, y_full)
    pred_ln_full = full_model.predict(X_full)
    ss_res = float(np.sum((y_full.values - pred_ln_full) ** 2))
    ss_tot = float(np.sum((y_full.values - np.mean(y_full.values)) ** 2))
    r2_full = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # 1. 隨機分組 (split) 驗證
    if split_col is not None:
        s_raw = df[split_col]
        if pd.api.types.is_numeric_dtype(s_raw):
            is_test_split = pd.to_numeric(s_raw, errors="coerce").fillna(0) != 0
        else:
            s_str = s_raw.astype(str).str.strip().str.lower()
            is_test_split = s_str.isin(["test", "val", "validation", "測試", "測試組", "1", "true"])
        if is_test_split.sum() == 0 or (~is_test_split).sum() == 0:
            rng = np.random.default_rng(42)
            perm = rng.permutation(len(df))
            is_test_split = pd.Series(False, index=df.index)
            is_test_split.iloc[perm[: max(1, int(len(df) * 0.2))]] = True
    else:
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(df))
        is_test_split = pd.Series(False, index=df.index)
        is_test_split.iloc[perm[: max(1, int(len(df) * 0.2))]] = True

    m_split_model = LinearRegression()
    m_split_model.fit(X_full.loc[~is_test_split], y_full.loc[~is_test_split])
    pred_split_wan = np.exp(m_split_model.predict(X_full.loc[is_test_split]))
    m_r = _metrics_from_actual_pred(df.loc[is_test_split, "_price_wan"].values, pred_split_wan)

    # 2. 整棟分組 (bldg_id) 驗證
    if bldg_col is not None:
        unique_bldgs = df[bldg_col].astype(str).fillna("missing_bldg").unique()
        rng_b = np.random.default_rng(42)
        shuffled_bldgs = rng_b.permutation(unique_bldgs)
        test_bldg_set = set(shuffled_bldgs[: max(1, int(len(unique_bldgs) * 0.2))])
        is_test_bldg = df[bldg_col].astype(str).fillna("missing_bldg").isin(test_bldg_set)
    else:
        is_test_bldg = is_test_split.copy()

    m_bldg_model = LinearRegression()
    m_bldg_model.fit(X_full.loc[~is_test_bldg], y_full.loc[~is_test_bldg])
    m_bldg_model = LinearRegression()
m_bldg_model.fit(X_full.loc[~is_test_bldg], y_full.loc[~is_test_bldg])
pred_bldg_wan = np.exp(m_bldg_model.predict(X_full.loc[is_test_bldg]))
