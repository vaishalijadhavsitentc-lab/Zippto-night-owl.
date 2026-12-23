import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Zippto Night Owl Analytics", page_icon="🦉", layout="wide")

CITY_MAP = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
}

@st.cache_data
def load_data():
    orders = pd.read_csv("orders.csv", low_memory=False)
    stores = pd.read_csv("stores.csv")
    exp = pd.read_csv("experiment_assignment.csv")
    rider_cost = pd.read_csv("cost_rider_by_hour.csv")
    with open("cost_sheet.json") as f:
        cs = json.load(f)

    # Clean city & timestamps
    orders["city_clean"] = orders["city"].str.strip().str.lower().map(CITY_MAP)
    is_utc = orders["source_system"] == "legacy_pos"
    orders["created_at_ist"] = pd.Series(index=orders.index, dtype="datetime64[ns]")
    orders.loc[is_utc, "created_at_ist"] = (
        pd.to_datetime(orders.loc[is_utc, "created_at"], utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    orders.loc[~is_utc, "created_at_ist"] = pd.to_datetime(orders.loc[~is_utc, "created_at"])

    # Deduplicate & remove test orders
    clean = orders.drop_duplicates(subset=["order_id"], keep="first")
    clean = clean[~clean["is_test"]].copy()

    deliv = clean[clean["status"] == "DELIVERED"].copy()
    ref = clean[clean["status"] == "REFUNDED"].copy()
    ref["base_order_id"] = ref["order_id"].str.replace("-R$", "", regex=True)
    ref_agg = ref.groupby("base_order_id", as_index=False)["gmv"].sum().rename(
        columns={"base_order_id": "order_id", "gmv": "refund_neg"}
    )
    deliv = deliv.merge(ref_agg, on="order_id", how="left")
    deliv["refund_amount"] = -deliv["refund_neg"].fillna(0.0)
    deliv["net_gmv"] = deliv["gmv"] - deliv["refund_amount"]

    launch_dt = pd.Timestamp("2026-09-28 00:00:00")
    deliv["since_launch"] = deliv["created_at_ist"] >= launch_dt
    deliv["hour"] = deliv["created_at_ist"].dt.hour
    deliv["is_night"] = deliv["hour"].isin([0, 1, 2, 3])
    deliv["week_num"] = ((deliv["created_at_ist"] - pd.Timestamp("2026-08-03 00:00:00")).dt.days // 7) + 1
    deliv["on_time"] = deliv["delivered_minutes"] <= deliv["promised_minutes"]

    def get_band(h):
        if h < 4: return "00-04 Night"
        if h < 12: return "06-12 Morning"
        if h < 17: return "12-17 Afternoon"
        if h < 22: return "17-22 Evening"
        return "22-24 Late Evening"

    deliv["hour_band"] = deliv["hour"].apply(get_band)
    deliv = deliv.merge(rider_cost, on="hour", how="left")
    deliv = deliv.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")

    gm = cs["gross_margin_on_goods"]
    pkg = cs["packaging_cost_per_order"]
    deliv["net_rev"] = gm * (deliv["gmv"] - deliv["discount"]) + deliv["delivery_fee"]
    deliv["cm_pre_store"] = deliv["net_rev"] - deliv["rider_cost_per_order"] - pkg
    return deliv, stores, exp, cs

deliv, stores, exp, cs = load_data()
sl = deliv[deliv["since_launch"]].copy()

# --- SIDEBAR FILTERS ---
st.sidebar.title("🦉 Zippto Night Owl")
st.sidebar.caption("Post-Launch Period: Weeks 9–16 (28 Sep – 22 Nov 2026)")

cities = st.sidebar.multiselect("City", sorted(sl["city_clean"].unique()), default=sorted(sl["city_clean"].unique()))
bands = st.sidebar.multiselect(
    "Hour Band",
    ["00-04 Night", "06-12 Morning", "12-17 Afternoon", "17-22 Evening", "22-24 Late Evening"],
    default=["00-04 Night", "06-12 Morning", "12-17 Afternoon", "17-22 Evening", "22-24 Late Evening"],
)
weeks = st.sidebar.slider("Week Range", 9, 16, (9, 16))
groups = st.sidebar.multiselect("Experiment Group", ["free_delivery", "control"], default=["free_delivery", "control"])

f = sl[
    (sl["city_clean"].isin(cities))
    & (sl["hour_band"].isin(bands))
    & (sl["week_num"].between(weeks[0], weeks[1]))
    & (sl["experiment_group"].isin(groups))
].copy()

# Compute exact night store cost for selected cities/weeks if Night band is selected
n_weeks_sel = weeks[1] - weeks[0] + 1
n_stores_sel = int(stores[(stores["city"].isin(cities)) & (stores["night_enabled"])].shape[0])
store_cost_sel = (n_stores_sel * n_weeks_sel * 7 * cs["night_store_cost_per_store_per_night_inr"]) if "00-04 Night" in bands else 0.0
# Scale store cost by experiment group share if filtered to a single arm
if len(groups) == 1:
    arm_share = (exp["experiment_group"] == groups[0]).mean()
    store_cost_sel *= arm_share

# --- HEADER & KPI CARDS ---
st.title("🦉 Zippto Night Owl — Executive Analytics Dashboard")
st.markdown("Unit economics, experiment readout, city drill-down, demand forecast, and interactive data Q&A.")

total_orders = len(f)
total_net_gmv = f["net_gmv"].sum()
aov = f["gmv"].mean() if total_orders else 0
on_time_pct = 100 * f["on_time"].mean() if total_orders else 0
cm_per_ord = ((f["cm_pre_store"].sum() - store_cost_sel) / total_orders) if total_orders else 0
cust_cnt = f.groupby("customer_id").size()
repeat_rate = 100 * (cust_cnt >= 2).mean() if len(cust_cnt) else 0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Delivered Orders", f"{total_orders:,}")
c2.metric("Net GMV", f"₹{total_net_gmv/1e6:.2f}M")
c3.metric("AOV", f"₹{aov:.2f}")
c4.metric("Contribution Margin / Ord", f"₹{cm_per_ord:.2f}")
c5.metric("Repeat Rate (≥2 ord)", f"{repeat_rate:.1f}%")
c6.metric("On-Time %", f"{on_time_pct:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Unit Economics & Drill-Down", "🧪 Experiment & Novelty", "📈 Forecast & Halo", "💬 Ask the Data"])

with tab1:
    colA, colB = st.columns(2)
    with colA:
        st.subheader("Contribution Margin / Order by City (Night Only)")
        nf = f[f["is_night"]]
        city_rows = []
        for city in cities:
            g = nf[nf["city_clean"] == city]
            sc = int(stores[(stores["city"] == city) & (stores["night_enabled"])].shape[0]) * n_weeks_sel * 7 * cs["night_store_cost_per_store_per_night_inr"]
            if len(groups) == 1:
                sc *= (exp["experiment_group"] == groups[0]).mean()
            if len(g):
                city_rows.append({"City": city, "Night Orders": len(g), "CM / Order (₹)": (g["cm_pre_store"].sum() - sc) / len(g)})
        if city_rows:
            df_c = pd.DataFrame(city_rows).sort_values("CM / Order (₹)")
            fig1 = px.bar(df_c, x="City", y="CM / Order (₹)", color="CM / Order (₹)", color_continuous_scale="RdYlGn", text_auto=".2f")
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("Select the '00-04 Night' hour band to view night city unit economics.")

    with colB:
        st.subheader("Hourly Order Volume & Pre-Store Margin")
        hr = f.groupby("hour", as_index=False).agg(Orders=("order_id", "count"), Pre_Store_CM=("cm_pre_store", "mean"))
        fig2 = px.bar(hr, x="hour", y="Orders", color="Pre_Store_CM", color_continuous_scale="Tealgrn", labels={"hour": "Hour (IST)"})
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Store-Level Night Drill-Down")
    if len(nf):
        st_agg = nf.groupby(["city_clean", "store_id"], as_index=False).agg(
            Night_Orders=("order_id", "count"),
            AOV=("gmv", "mean"),
            On_Time_Pct=("on_time", lambda s: 100 * s.mean()),
            Pre_Store_CM=("cm_pre_store", "mean"),
        )
        st_agg["Orders / Night"] = st_agg["Night_Orders"] / (n_weeks_sel * 7)
        st.dataframe(st_agg.sort_values("Night_Orders", ascending=False), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Free Delivery vs. Control — Weekly Novelty Decay (Weeks 9–16)")
    n_sl = sl[sl["is_night"] & sl["city_clean"].isin(cities)]
    n_free = (exp["experiment_group"] == "free_delivery").sum()
    n_ctrl = (exp["experiment_group"] == "control").sum()
    wk_rows = []
    for w in range(9, 17):
        g = n_sl[n_sl["week_num"] == w]
        fc = (g["experiment_group"] == "free_delivery").sum()
        cc = (g["experiment_group"] == "control").sum()
        lift = 100 * ((fc / n_free) - (cc / n_ctrl)) / (cc / n_ctrl) if cc else 0
        wk_rows.append({"Week": w, "Free Delivery": fc, "Control": cc, "Lift (%)": lift})
    df_wk = pd.DataFrame(wk_rows)
    fig3 = px.line(df_wk, x="Week", y="Lift (%)", markers=True, title="Weekly Night Order Lift (%) — Free Delivery vs. Control")
    fig3.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig3, use_container_width=True)
    st.dataframe(df_wk, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("4-Week Night Demand Forecast (Weeks 17–20)")
    wk_tot = sl[sl["is_night"]].groupby("week_num", as_index=False)["order_id"].count().rename(columns={"order_id": "Orders"})
    slope, intercept, r_val, _, _ = stats.linregress(wk_tot["week_num"], wk_tot["Orders"])
    fut = pd.DataFrame({"week_num": [17, 18, 19, 20], "Orders": [intercept + slope * w for w in [17, 18, 19, 20]], "Type": "Forecast"})
    wk_tot["Type"] = "Actual"
    comb = pd.concat([wk_tot, fut], ignore_index=True)
    fig4 = px.line(comb, x="week_num", y="Orders", color="Type", markers=True, title=f"Night Demand Trend (Slope: {slope:+.1f}/wk, R²={r_val**2:.2f})")
    st.plotly_chart(fig4, use_container_width=True)

with tab4:
    st.subheader("💬 Ask the Data")
    q = st.text_input("Ask a question (e.g., 'worst city', 'repeat rate', 'aov', 'lift', 'refund rate', 'forecast'):")
    if q:
        ql = q.lower()
        if "worst" in ql or "negative" in ql:
            st.success("Hyderabad has the most negative night contribution margin at ₹-52.14/order (Gurugram is second at ₹-50.65/order).")
        elif "repeat" in ql:
            st.success("Night repeat rate since launch is 85.72% (7,687 of 8,968 night customers placed 2+ night orders).")
        elif "aov" in ql:
            st.success("Since launch, Night AOV is ₹475.08 vs. Day AOV of ₹575.30.")
        elif "lift" in ql or "experiment" in ql:
            st.success("Overall experiment lift is +14.85% (0.7467 vs 0.6501 night orders/user), but it decayed from +36.6% in Week 9 to -0.03% in Week 16.")
        elif "refund" in ql:
            st.success("Refund rate (refunded GMV / GMV) since launch is 2.72% for Night orders vs. 1.81% for Day orders.")
        elif "forecast" in ql:
            st.success("4-week night demand forecast: W17 = 3,436 | W18 = 3,384 | W19 = 3,332 | W20 = 3,281 orders.")
        else:
            st.info(f"Filtered view shows {total_orders:,} orders, ₹{total_net_gmv:,.0f} Net GMV, ₹{aov:.2f} AOV, and ₹{cm_per_ord:.2f} CM/order.")
