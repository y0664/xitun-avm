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
LOOKUP_FILE = "西屯門牌區位查找表.xlsx"


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        c_low = cand.strip().lower()
        if c_low in cols_lower:
            return cols_lower[c_low]
    for c in df.columns:
        c_low = str(c).strip().lower()
        for cand in candidates:
            if cand.strip().lower() in c_low:
                return c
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

    for col_name, default_val in [("_age", 15.0), ("_floor", 5.0), ("_total_floor", 12.0)]:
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

    price_unit_scale = 10000.0 if float(df["_price"].median()) > 100000.0 else 1.0
    df["_price_wan"] = df["_price"] / price_unit_scale
    df["ln_total_adj"] = np.log(df["_price_wan"])
    df["ln_area"] = np.log(df["_area"])
    df["floor_ratio"] = np.clip(df["_floor"] / np.maximum(df["_total_floor"], 1.0), 0.0, 1.5)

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

    exclude_cols = {
        price_col,
        area_col,
        age_col,
        floor_col,
        total_floor_col,
        parking_col,
        mrt_open_col,
        plan_col,
        split_col,
        bldg_col,
        "_price",
        "_area",
        "_age",
        "_floor",
        "_total_floor",
        "_parking",
        "_mrt_open",
        "_price_wan",
        "ln_total_adj",
        "ln_area",
        "floor_ratio",
        "_plan_clean",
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

    full_model = LinearRegression()
    full_model.fit(X_full, y_full)
    pred_ln_full = full_model.predict(X_full)
    ss_res = float(np.sum((y_full.values - pred_ln_full) ** 2))
    ss_tot = float(np.sum((y_full.values - np.mean(y_full.values)) ** 2))
    r2_full = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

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
    pred_bldg_wan = np.exp(m_bldg_model.predict(X_full.loc[is_test_bldg]))
    m_b = _metrics_from_actual_pred(df.loc[is_test_bldg, "_price_wan"].values, pred_bldg_wan)

    coef_df = pd.DataFrame(
        {
            "變數": list(X_full.columns),
            "迴歸係數": full_model.coef_,
            "近似百分比影響(%)": (np.exp(full_model.coef_) - 1.0) * 100.0,
        }
    )

    plan_options = sorted(df["_plan_clean"].unique().tolist())
    defaults = {
        "extra_medians": {c: float(df[c].median()) for c in extra_num_cols},
        "plan_options": plan_options,
        "base_plan": base_plan,
        "feature_cols": list(X_full.columns),
        "n_rows": int(len(df)),
        "r2_full": r2_full,
        "intercept": float(full_model.intercept_),
    }

    return full_model, coef_df, m_r, m_b, defaults


@st.cache_data(show_spinner="正在載入西屯門牌區位查找表...")
def load_address_lookup(lookup_path: str):
    try:
        ldf = pd.read_excel(lookup_path)
    except Exception as exc:
        return None, str(exc)

    addr_col = _pick_col(ldf, ["門牌", "地址", "address", "addr", "full_address", "建物門牌", "土地位置建物門牌"])
    plan_col = _pick_col(ldf, ["plan", "detail_plan", "zoning_plan", "細部計畫區", "都市計畫"])
    lat_col = _pick_col(ldf, ["lat", "latitude", "緯度", "y_wgs84", "wgs84_lat"])
    lon_col = _pick_col(ldf, ["lon", "lng", "longitude", "經度", "x_wgs84", "wgs84_lon"])

    if addr_col is None:
        return None, f"查找表中找不到門牌或地址欄位，現有欄位為：{list(ldf.columns)}"

    ldf = ldf.copy()
    ldf["_addr_str"] = ldf[addr_col].astype(str).str.strip()
    ldf = ldf[ldf["_addr_str"] != ""].drop_duplicates(subset=["_addr_str"]).reset_index(drop=True)

    meta = {
        "addr_col": addr_col,
        "plan_col": plan_col,
        "lat_col": lat_col,
        "lon_col": lon_col,
        "all_cols": [c for c in ldf.columns if c != "_addr_str"],
    }
    return (ldf, meta), None


def _render_map(lat: float, lon: float, label: str, has_exact_coord: bool):
    try:
        import pydeck as pdk

        point_df = pd.DataFrame([{"lat": lat, "lon": lon, "label": label}])
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=point_df,
            get_position="[lon, lat]",
            get_radius=120,
            get_fill_color="[220, 38, 38, 180]",
            pickable=True,
        )
        view_state = pdk.ViewState(latitude=lat, longitude=lon, zoom=15, pitch=0)
        deck = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "{label}"},
        )
        st.pydeck_chart(deck, use_container_width=True)
        if not has_exact_coord:
            st.caption("目前查找表無經緯度欄位或該筆未提供座標，地圖先以台中市西屯區中心位置示意。")
    except Exception:
        st.map(pd.DataFrame([{"lat": lat, "lon": lon}]), zoom=14)


st.title("🏢 西屯區住宅大樓自動估價網站 (AVM)")
st.caption("資料基準：西屯住宅大樓_練習資料.xlsx（價格已調整至 115 年 11 月；迴歸模型即時運算）")

try:
    full_model, coef_df, m_r, m_b, defaults = load_and_fit_model(DATA_FILE)
except Exception as e:
    st.error(f"資料載入或模型訓練發生錯誤：{e}")
    st.stop()

lookup_res, lookup_err = load_address_lookup(LOOKUP_FILE)

tab_est, tab_info = st.tabs(["🏠 立即試算估價", "📊 模型說明與準確度"])

with tab_est:
    st.subheader("1. 門牌／地址查詢與區域因素帶入")
    selected_row = None
    lookup_meta = None
    mapped_plan = None
    mapped_extra_vals: dict[str, float] = {}

    if lookup_err:
        st.info(f"尚未載入「{LOOKUP_FILE}」：{lookup_err}。你仍可手動選擇細部計畫區進行估價。")
    else:
        ldf, lookup_meta = lookup_res
        kw = st.text_input("輸入門牌或地址關鍵字（例如：台灣大道、市政北、逢甲、惠中）", value="")
        filtered = ldf[ldf["_addr_str"].str.contains(kw.strip(), case=False, na=False)] if kw.strip() else ldf
        if filtered.empty:
            st.warning("找不到符合關鍵字的門牌，請換個關鍵字或清空搜尋框。")
            filtered = ldf

        options_list = filtered["_addr_str"].head(200).tolist()
        chosen_addr = st.selectbox("選擇查詢門牌", options=options_list)
        matched = filtered[filtered["_addr_str"] == chosen_addr]
        if not matched.empty:
            selected_row = matched.iloc[0]

            if lookup_meta["plan_col"]:
                raw_p = str(selected_row[lookup_meta["plan_col"]]).strip()
                if raw_p in defaults["plan_options"]:
                    mapped_plan = raw_p
                else:
                    for opt in defaults["plan_options"]:
                        if raw_p and (raw_p in opt or opt in raw_p):
                            mapped_plan = opt
                            break

            for feat_col in defaults["feature_cols"]:
                hit_c = _pick_col(ldf, [feat_col])
                if hit_c is not None:
                    num_v = pd.to_numeric(selected_row[hit_c], errors="coerce")
                    if pd.notna(num_v) and np.isfinite(float(num_v)):
                        mapped_extra_vals[feat_col] = float(num_v)

            zone_cols = [
                c
                for c in lookup_meta["all_cols"]
                if c not in {lookup_meta["addr_col"], lookup_meta["lat_col"], lookup_meta["lon_col"]}
            ]
            if zone_cols:
                zone_items = []
                for zc in zone_cols[:8]:
                    val_str = str(selected_row[zc])
                    if pd.notna(selected_row[zc]) and val_str.strip() != "":
                        zone_items.append(f"**{zc}**：{val_str}")
                if zone_items:
                    st.markdown("帶出區域因素：" + "｜".join(zone_items))

    st.markdown("---")
    st.subheader("2. 輸入房屋條件")
    col1, col2 = st.columns(2)

    with col1:
        area_val = st.number_input("面積（坪，含車位）例：35.0", min_value=1.0, max_value=500.0, value=35.0, step=0.5)
        age_val = st.number_input("屋齡（年）例：12.0", min_value=0.0, max_value=100.0, value=12.0, step=0.5)
        floor_val = st.number_input("移轉樓層（樓）例：6", min_value=1, max_value=80, value=6, step=1)

    default_plan_idx = 0
    if mapped_plan and mapped_plan in defaults["plan_options"]:
        default_plan_idx = defaults["plan_options"].index(mapped_plan)

    with col2:
        total_floor_val = st.number_input("總樓層數（樓）例：15", min_value=1, max_value=80, value=15, step=1)
        parking_val = st.number_input("車位數（個）例：1", min_value=0, max_value=20, value=1, step=1)
        plan_choice = st.selectbox("細部計畫區", options=defaults["plan_options"], index=default_plan_idx)

    if floor_val > total_floor_val:
        st.warning("提醒：移轉樓層大於總樓層數，請確認輸入是否正確。")

    out_of_scope = []
    if not (8.0 <= area_val <= 150.0):
        out_of_scope.append("面積超出常見樣本範圍（8～150 坪）")
    if not (0.0 <= age_val <= 42.0):
        out_of_scope.append("屋齡超出常見樣本範圍（0～42 年）")
    if not (2.0 <= total_floor_val <= 41.0):
        out_of_scope.append("總樓層超出常見樣本範圍（2～41 層）")
    if "其他" in str(plan_choice):
        out_of_scope.append("所選細部計畫區成交樣本較少")

    if out_of_scope:
        st.warning("適用範圍提醒：" + "；".join(out_of_scope) + "，估價結果請審慎參考。")

    row_dict = {col: 0.0 for col in defaults["feature_cols"]}
    if "ln_area" in row_dict:
        row_dict["ln_area"] = float(np.log(max(area_val, 0.1)))
    if "age" in row_dict:
        row_dict["age"] = float(age_val)
    if "floor" in row_dict:
        row_dict["floor"] = float(floor_val)
    if "total_floor" in row_dict:
        row_dict["total_floor"] = float(max(total_floor_val, 1))
    if "floor_ratio" in row_dict:
        row_dict["floor_ratio"] = float(np.clip(floor_val / max(total_floor_val, 1), 0.0, 1.5))
    if "parking" in row_dict:
        row_dict["parking"] = float(parking_val)
    if "mrt_open" in row_dict:
        row_dict["mrt_open"] = 1.0

    for c, med_v in defaults["extra_medians"].items():
        if c in row_dict:
            row_dict[c] = float(med_v)

    for c, m_val in mapped_extra_vals.items():
        if c in row_dict:
            row_dict[c] = float(m_val)

    dummy_col = f"plan_{plan_choice}"
    if dummy_col in row_dict:
        row_dict[dummy_col] = 1.0

    X_input = pd.DataFrame([row_dict], columns=defaults["feature_cols"])
    pred_wan = float(np.exp(full_model.predict(X_input)[0]))
    unit_wan_per_ping = pred_wan / max(area_val, 0.1)

    band_pct = max(m_b[0] / 100.0, 0.05)
    low_wan = pred_wan * (1.0 - band_pct)
    high_wan = pred_wan * (1.0 + band_pct)

    st.markdown("---")
    st.subheader("3. 估價結果與互動地圖")
    m1, m2, m3 = st.columns(3)
    m1.metric("迴歸估計總價", f"{pred_wan:,.1f} 萬元")
    m2.metric("平均每坪單價", f"{unit_wan_per_ping:,.1f} 萬元/坪")
    m3.metric(f"參考區間（±{band_pct*100:.1f}%）", f"{low_wan:,.0f} ～ {high_wan:,.0f} 萬元")

    st.info(
        f"白話解讀：依目前輸入條件推估總價約 **{pred_wan:,.1f} 萬元**；"
        f"整棟分組測試集平均誤差約 **{m_b[0]:.1f}%**，跨社區或特殊產品建議搭配實價登錄逐筆比對。"
    )

    map_lat = 24.1631
    map_lon = 120.6400
    map_label = "台中市西屯區"
    has_coord = False

    if selected_row is not None and lookup_meta is not None:
        map_label = str(selected_row[lookup_meta["addr_col"]])
        if lookup_meta["lat_col"] and lookup_meta["lon_col"]:
            lat_v = pd.to_numeric(selected_row[lookup_meta["lat_col"]], errors="coerce")
            lon_v = pd.to_numeric(selected_row[lookup_meta["lon_col"]], errors="coerce")
            if pd.notna(lat_v) and pd.notna(lon_v) and np.isfinite(float(lat_v)) and np.isfinite(float(lon_v)):
                map_lat = float(lat_v)
                map_lon = float(lon_v)
                has_coord = True

    _render_map(map_lat, map_lon, map_label, has_coord)

with tab_info:
    st.subheader("測試組準確度比較（誤差以還原萬元計算）")
    perf_df = pd.DataFrame(
        {
            "分組方式": ["隨機分組 (split)", "整棟分組 (bldg_id)"],
            "MAPE (%)": [round(m_r[0], 2), round(m_b[0], 2)],
            "誤差中位數 (%)": [round(m_r[1], 2), round(m_b[1], 2)],
            "±10% 命中率 (%)": [round(m_r[2], 2), round(m_b[2], 2)],
            "±20% 命中率 (%)": [round(m_r[3], 2), round(m_b[3], 2)],
        }
    )
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.subheader("全樣本迴歸係數表")
    st.caption(f"有效樣本數：{defaults['n_rows']:,} 筆｜全樣本 R²：{defaults['r2_full']:.4f}")
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("免責聲明：本估值為統計模型之參考值，不構成不動產估價報告。")
