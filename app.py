import streamlit as st
import torch
from piml_model import AWJ_PIML

st.set_page_config(
    page_title="AWJM-PIML Multi-Nozzle Parameter Predictor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for an engineering-grade web portal look (no sidebar)
st.markdown("""
<style>
    [data-testid="collapsedControl"] { display: none; }
    section[data-testid="stSidebar"] { display: none; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1F618D 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(15, 41, 66, 0.15);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
        letter-spacing: -0.3px;
    }
    .hero-banner p {
        color: #D6EAF8;
        font-size: 0.95rem;
        margin: 0;
    }
    .nozzle-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1F618D;
        border-radius: 10px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.75rem;
    }
    .nozzle-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F2942;
        margin-bottom: 0.85rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .badge-ok {
        background-color: #E8F8F5; color: #117A65;
        padding: 0.25rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600;
    }
    .badge-warn {
        background-color: #FEF5E7; color: #B9770E;
        padding: 0.25rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600;
    }
    .badge-err {
        background-color: #FDEDEC; color: #B03A2E;
        padding: 0.25rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px 8px 0 0;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1F618D !important;
        color: #FFFFFF !important;
        border-color: #1F618D !important;
    }
</style>
""", unsafe_allow_html=True)

NOZZLES = [0.76, 1.57]
MATERIAL_PRESETS = {
    "Ti-6Al-4V": (385.0, 108.0),
    "SS 316": (425.0, 82.5),
    "Nimonic C-263": (460.0, 84.0),
    "Inconel 718": (485.0, 90.0),
}

@st.cache_resource
def load_model():
    model = AWJ_PIML()
    model.load_state_dict(torch.load("awjm_piml_weights.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# Hero Header
st.markdown("""
<div class="hero-banner">
    <h1>AWJM-PIML Multi-Nozzle Parameter Predictor</h1>
    <p>Physics-Informed Machine Learning Interface for Kerf Geometry Prediction & Inverse Parameter Selection</p>
</div>
""", unsafe_allow_html=True)

tab_fwd, tab_inv = st.tabs([
    "Forward Prediction  (SOD, TS → Kerf Geometry)",
    "Inverse Solver  (Target Kerf → Optimal SOD, TS)"
])

# ==============================================================================
# TAB 1: FORWARD PREDICTION
# ==============================================================================
with tab_fwd:
    with st.container(border=True):
        st.markdown("#### Process & Material Inputs")
        in1, in2, in3 = st.columns(3)
        sod_in = in1.number_input("Stand-Off Distance — SOD (mm)", min_value=1.0, max_value=35.0, value=10.0, step=0.5, format="%.2f")
        ts_in = in2.number_input("Traverse Speed — TS (mm/min)", min_value=240.0, max_value=4500.0, value=1200.0, step=60.0, format="%.1f")
        mat_fwd = in3.selectbox("Workpiece Material", options=list(MATERIAL_PRESETS.keys()), key="fwd_mat")
        hv_in, nm_in = MATERIAL_PRESETS[mat_fwd]

        calc_fwd = st.button("Calculate Kerf Depth & Width for Both Nozzles", type="primary", use_container_width=True)

    if calc_fwd:
        sod_t = torch.tensor([[float(sod_in)], [float(sod_in)]])
        ts_t = torch.tensor([[float(ts_in)], [float(ts_in)]])
        df_t = torch.tensor([[NOZZLES[0]], [NOZZLES[1]]])
        hv_t = torch.tensor([[float(hv_in)], [float(hv_in)]])
        nm_t = torch.tensor([[float(nm_in)], [float(nm_in)]])

        with torch.no_grad():
            h_pred, w_pred = model(sod_t, ts_t, df_t, hv_t, nm_t)

        in_range = (3.0 <= sod_in <= 25.0) and (480.0 <= ts_in <= 3240.0)
        badge = '<span class="badge-ok">Experimental Range</span>' if in_range else '<span class="badge-warn">Physics Extrapolation</span>'

        st.markdown("#### Predicted Kerf Geometry")
        col_n1, col_n2 = st.columns(2)
        for idx, col in enumerate([col_n1, col_n2]):
            d_val = NOZZLES[idx]
            h_val = h_pred[idx].item()
            w_val = w_pred[idx].item()
            with col:
                st.markdown(f'<div class="nozzle-card"><div class="nozzle-title"><span>Nozzle Diameter: {d_val:.2f} mm</span>{badge}</div>', unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Kerf Depth (h)", f"{h_val:.3f} mm")
                m2.metric("Kerf Width (w)", f"{w_val:.3f} mm")
                m3.metric("Aspect Ratio (h/w)", f"{(h_val / max(w_val, 1e-6)):.2f}")
                st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# TAB 2: INVERSE SOLVER
# ==============================================================================
with tab_inv:
    with st.container(border=True):
        st.markdown("#### Target Kerf Geometry & Material")
        t1, t2, t3 = st.columns(3)
        target_h = t1.number_input("Target Kerf Depth (mm)", min_value=0.001, max_value=15.000, value=1.200, step=0.001, format="%.3f")
        target_w = t2.number_input("Target Kerf Width (mm)", min_value=0.100, max_value=6.000, value=1.500, step=0.001, format="%.3f")
        mat_inv = t3.selectbox("Workpiece Material", options=list(MATERIAL_PRESETS.keys()), key="inv_mat")
        target_hv, target_nm = MATERIAL_PRESETS[mat_inv]

        calc_inv = st.button("Calculate Optimal SOD & TS for Both Nozzles", type="primary", use_container_width=True)

    if calc_inv:
        sod_cand = torch.linspace(3.0, 25.0, 45)
        ts_cand = torch.linspace(480.0, 3240.0, 115)
        grid_sod, grid_ts = torch.meshgrid(sod_cand, ts_cand, indexing="ij")
        flat_sod = grid_sod.reshape(-1, 1)
        flat_ts = grid_ts.reshape(-1, 1)
        flat_hv = torch.full_like(flat_sod, float(target_hv))
        flat_nm = torch.full_like(flat_sod, float(target_nm))

        st.markdown("#### Recommended Process Parameters")
        inv_col1, inv_col2 = st.columns(2)

        for idx, col in enumerate([inv_col1, inv_col2]):
            d_val = NOZZLES[idx]
            flat_df = torch.full_like(flat_sod, d_val)

            with torch.no_grad():
                pred_h, pred_w = model(flat_sod, flat_ts, flat_df, flat_hv, flat_nm)
                err_h = (pred_h - target_h) / target_h
                err_w = (pred_w - target_w) / target_w
                total_loss = err_h.pow(2) + err_w.pow(2) - 1e-5 * (flat_ts / 3240.0)
                best_idx = torch.argmin(total_loss)

            opt_sod = flat_sod[best_idx].item()
            opt_ts = flat_ts[best_idx].item()
            ach_h = pred_h[best_idx].item()
            ach_w = pred_w[best_idx].item()
            rel_err_h = abs(ach_h - target_h) / target_h * 100.0
            rel_err_w = abs(ach_w - target_w) / target_w * 100.0

            if target_w < d_val:
                badge = '<span class="badge-err">Width < Nozzle Dia</span>'
            elif max(rel_err_h, rel_err_w) > 15.0:
                badge = '<span class="badge-warn">Outside Envelope</span>'
            else:
                badge = '<span class="badge-ok">Optimal Match</span>'

            with col:
                st.markdown(f'<div class="nozzle-card"><div class="nozzle-title"><span>Nozzle Diameter: {d_val:.2f} mm</span>{badge}</div>', unsafe_allow_html=True)
                r1, r2 = st.columns(2)
                r1.metric("Recommended SOD", f"{opt_sod:.1f} mm")
                r2.metric("Recommended TS", f"{opt_ts:.0f} mm/min")
                if target_w < d_val:
                    st.warning(f"Target width ({target_w:.3f} mm) is narrower than the {d_val:.2f} mm nozzle diameter.")
                elif max(rel_err_h, rel_err_w) > 15.0:
                    st.info(f"Target lies outside the {d_val:.2f} mm nozzle's tested envelope; closest feasible setting shown.")
                st.markdown("</div>", unsafe_allow_html=True)
