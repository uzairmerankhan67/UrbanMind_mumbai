import os, requests, pandas as pd, plotly.express as px, pydeck as pdk, streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")
CYAN, BLUE, AMBER, RED = "#93B4FF", "#4169E1", "#F59E0B", "#EF4444"
SEV = {"minor": CYAN, "major": AMBER, "serious": AMBER, "fatal": RED}
st.set_page_config("UrbanMind", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@700&display=swap');
html, body, p, label, input, button {font-family:'Barlow',sans-serif}
h1,h2,h3,[data-testid="stMetricValue"] {font-family:'Barlow Condensed',sans-serif !important}
h1 {font-size:2.8rem !important}
.lane {height:4px;margin:-.4rem 0 1.4rem;background:repeating-linear-gradient(90deg,#4169E1 0 28px,transparent 28px 46px)}
[data-testid="stMetric"] {background:#FFFFFF;border:1px solid #D6DEFA;border-left:4px solid #4169E1;padding:14px 18px;border-radius:4px}
[data-testid="stMetricValue"] {font-size:2.6rem}
h1,h2,h3,[data-testid="stMetricValue"] {color:#4169E1}
[data-testid="stSidebar"] {background:#4169E1}
[data-testid="stSidebar"] * {color:#FFFFFF !important}
</style>""", unsafe_allow_html=True)

def api(path, method="get", **kw):
    try:
        r = requests.request(method, API + path, timeout=120, **kw)
    except requests.RequestException:
        st.error("The API is not running. Start it with: uvicorn backend.main:app"); st.stop()
    if not r.ok:
        st.warning(r.json().get("detail", r.text) if "json" in r.headers.get("content-type", "") else r.text); st.stop()
    return r.json()

def show(fig, where=st):
    fig.update_layout(template="plotly_white", showlegend=True, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_family="Barlow", margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    where.plotly_chart(fig)

def bar(d, title, where=st, name="Records"):
    if d:
        show(px.bar(x=list(d), y=list(d.values()), title=title, labels={"x": "", "y": "Count"}, color_discrete_sequence=[BLUE]).update_traces(name=name, showlegend=True), where)

st.sidebar.title("UrbanMind")
st.sidebar.caption("Mumbai road safety intelligence")
page = st.sidebar.radio("Section", ["City statistics", "Overview", "Accident hotspots", "Models", "Dataset", "Severity prediction"])
st.title(page)
st.markdown('<div class="lane"></div>', unsafe_allow_html=True)

if page == "City statistics":
    c = api("/api/city"); m = c["mumbai_2022_23"]
    st.caption("Real data. 2023 totals: MoRTH via OpenCity. Charts: Mumbai Road Safety Annual Report 2019.")
    for col, k in zip(st.columns(3), ["Accidents", "Killed", "Injured"]):
        col.metric(f"{k}, 2023", f"{m['2023 ' + k]:,}", f"{m['2023 ' + k] - m['2022 ' + k]:+,} vs 2022", delta_color="inverse")
    a, b = st.columns(2)
    for col, name, title, colors in [(a, "yearly", "Deaths and injured, 2010-2019", [RED, AMBER]),
                                     (b, "road_users", "Deaths by road user", [RED, CYAN, AMBER, BLUE])]:
        d = pd.DataFrame(c[name])
        ys = ["deaths", "injured"] if name == "yearly" else list(d.columns.drop("year"))
        show(px.line(d, x="year", y=ys, title=title, markers=True, color_discrete_sequence=colors), col)
    a, b = st.columns(2)
    bar({r["zone"]: r["deaths"] for r in c["zones_2019"]}, "Deaths by police zone, 2019", a, "Deaths")
    bar({r["slot"]: r["deaths_and_injuries"] for r in c["hourly_2019"]}, "Deaths and injuries by hour, 2019", b, "Deaths and injuries")
    for col, key, label, title in [(a, "corridors_2017_19", "road", "High-risk corridors, 2017-19"),
                                   (b, "junctions_2017_19", "junction", "High-risk junctions, 2017-19")]:
        d = pd.DataFrame(c[key]).rename(columns={"deaths_2017_19": "Deaths", "serious_injuries_2018_19": "Serious injuries (2018-19)"})
        fig = px.bar(d, x=["Deaths", "Serious injuries (2018-19)"], y=label, orientation="h", title=title, color_discrete_sequence=[RED, AMBER])
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_layout(height=520, legend=dict(orientation="h", y=-0.12))
        show(fig, col)
    st.stop()

s = api("/api/dashboard/summary")
if s["report"]["synthetic"]:
    st.error("Demo data (Kaggle). It appears to be generated, so nothing on this page describes real Mumbai accidents.")

if page == "Overview":
    for col, (k, v) in zip(st.columns(4), [("Records", s["total"]), ("Fatal", s["severity"].get("fatal", 0)),
                                           ("Major", s["severity"].get("major", 0)), ("Minor", s["severity"].get("minor", 0))]):
        col.metric(k, f"{v:,}")
    a, b = st.columns([1, 2])
    show(px.pie(names=list(s["severity"]), values=list(s["severity"].values()), hole=.65, title="Severity",
                color=list(s["severity"]), color_discrete_map=SEV), a)
    bar(s["monthly"], "Monthly records", b)
    bar(s["hourly"], "Hour of day")
elif page == "Accident hotspots":
    a, b, c = st.columns(3)
    radius = a.slider("Cluster radius (m)", 100, 1000, 500, 50)
    n = b.slider("Minimum records", 3, 20, 4)
    sev = c.selectbox("Severity", ["all", *s["severity"]])
    h = api("/api/hotspots", params={"radius_m": radius, "min_points": n, **({} if sev == "all" else {"severity": sev})})
    reds = [[254, 202, 202], [252, 165, 165], [248, 113, 113], [239, 68, 68], [185, 28, 28], [127, 29, 29]]
    top = max((x["accidents"] for x in h), default=1)
    tiers = [([248, 113, 113], "Lower"), ([220, 38, 38], "Medium"), ([127, 29, 29], "Higher")]
    for x in h:
        x["color"] = tiers[min(2, int(3 * x["accidents"] / (top + 1)))][0]
    dot = lambda c, label: f'<span style="margin-right:18px"><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:rgb{tuple(c)}"></span> {label}</span>'
    ramp = ",".join(f"rgb{tuple(c)}" for c in reds)
    st.markdown(f'<b>Heatmap density:</b> low <span style="display:inline-block;width:160px;height:12px;background:linear-gradient(90deg,{ramp})"></span> high<br>'
                f'<b>Hotspot circles (records per cluster, relative):</b> {"".join(dot(c, l) for c, l in tiers)}<br>Larger circle = more records.', unsafe_allow_html=True)
    st.pydeck_chart(pdk.Deck(map_style="light", initial_view_state=pdk.ViewState(latitude=19.08, longitude=72.88, zoom=10.2, pitch=30),
        layers=[pdk.Layer("HeatmapLayer", api("/api/points"), get_position="[longitude, latitude]", opacity=.6, radius_pixels=40, color_range=reds),
                pdk.Layer("ScatterplotLayer", h, get_position="[longitude, latitude]", get_radius="accidents * 60",
                          radius_min_pixels=6, get_fill_color="color", opacity=.85, pickable=True)],
        tooltip={"text": "{accidents} records"}), height=560)
    st.caption("Heat shows all records. Circles are clusters at the settings above.")
    if h:
        st.dataframe(pd.json_normalize(h), hide_index=True)
    else:
        st.info("No clusters at these settings. Try a larger radius or fewer records.")
elif page == "Severity prediction":
    opts = api("/api/options")
    cols = st.columns(len(opts))
    values = {k: col.selectbox(k.replace("_", " "), v) for col, (k, v) in zip(cols, opts.items())}
    if st.button("Predict severity", type="primary"):
        r = api("/api/predict/severity", "post", json={"values": values})
        st.metric("Predicted severity", r["predicted"].title())
        st.caption(f"Model: {r['model']}. Scores are not calibrated probabilities.")
        a, b = st.columns(2)
        bar(r["uncalibrated_scores"], "Class scores", a, "Model score")
        bar(r["global_importance"], "Feature importance (whole model)", b, "Importance")
elif page == "Models":
    if st.button("Train models", type="primary"):
        api("/api/experiments/run", "post"); st.success("Models trained")
    runs = api("/api/experiments")
    if runs:
        d = pd.DataFrame(runs)
        show(px.bar(d.tail(3), x="model", y=["f1_macro", "accuracy"], barmode="group", title="Latest test scores",
                    color_discrete_sequence=[CYAN, BLUE]))
        for col, r in zip(st.columns(3), runs[-3:]):
            show(px.imshow(r["confusion"], x=r["classes"], y=r["classes"], text_auto=True, title=r["model"],
                           color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual", "color": "Records"}), col)
        st.dataframe(d[["id", "model", "f1_macro", "accuracy", "precision", "recall", "dataset_version", "synthetic"]], hide_index=True)
    else:
        st.info("No experiments yet. Select Train models.")
else:
    d = api("/api/datasets")
    for col, (k, key) in zip(st.columns(4), [("Rows read", "rows_in"), ("Rows used", "rows_out"),
                                             ("Outside Mumbai box", "outside_or_bad_coords"), ("Duplicates", "duplicates")]):
        col.metric(k, f"{d[key]:,}")
    st.dataframe(pd.DataFrame({"type": d["columns"], "missing": d["missing"]}))
