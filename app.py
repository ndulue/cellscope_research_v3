import os
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from skimage import color, filters, measure, morphology, feature, exposure, segmentation
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler as ClusterScaler
import sqlite3
from datetime import datetime
import joblib
import tifffile
import matplotlib.pyplot as plt

APP_TITLE = "CellScope Research v5"
MODEL_PATH = "cellscope_v5_model.joblib"
DB_PATH = "cellscope_research.db"

def init_db():
    """Create a local, persistent SQLite store for analyzed image measurements."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analyzed_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                modality TEXT,
                image_category TEXT,
                sample_id TEXT,
                specimen_id TEXT,
                spheroid_id TEXT,
                group_name TEXT,
                treatment TEXT,
                dose TEXT,
                timepoint REAL,
                label TEXT,
                features_json TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                report_title TEXT NOT NULL,
                report_text TEXT NOT NULL
            )
        """)

def load_saved_measurements():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM measurements ORDER BY id DESC", conn)

def save_measurements(records):
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        for row in records:
            features = {k: v for k, v in row.items()
                        if isinstance(v, (int, float, np.integer, np.floating))
                        and not pd.isna(v)}
            conn.execute("""
                INSERT INTO measurements
                (analyzed_at, filename, modality, image_category, sample_id, specimen_id,
                 spheroid_id, group_name, treatment, dose, timepoint, label, features_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now, str(row.get("filename", "")), str(row.get("modality", "")),
                str(row.get("image_category", "")), str(row.get("sample_id", "")),
                str(row.get("specimen_id", "")), str(row.get("spheroid_id", "")),
                str(row.get("group", "")), str(row.get("treatment", "")),
                str(row.get("dose", "")),
                float(row["timepoint"]) if pd.notna(row.get("timepoint")) and str(row.get("timepoint")) != "" else None,
                str(row.get("label", "")), json.dumps(features)
            ))
        conn.commit()

def save_report(report_text, title="Batch analysis report"):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO reports (created_at, report_title, report_text) VALUES (?, ?, ?)",
                     (datetime.now().isoformat(timespec="seconds"), title, report_text))
        conn.commit()

def safe_num(value):
    try:
        return float(value)
    except Exception:
        return np.nan

init_db()

st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title("🔬 CellScope Research v5")
st.caption("Research workflow for cell morphology, cancer/normal classification, spheroid tracking, and microscopy stacks.")

st.warning(
    "Research prototype only—not a validated diagnostic system. Do not use its outputs for clinical decisions. "
    "Segmentation and predictions require visual review, reliable labels, and independent validation."
)

def read_image_file(upload):
    name = upload.name.lower()
    raw = upload.getvalue()
    if name.endswith((".tif", ".tiff")):
        arr = tifffile.imread(io.BytesIO(raw))
        return normalize_axes_to_rgb_or_gray(arr), arr
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    return np.asarray(im.convert("RGB")), None

def normalize_axes_to_rgb_or_gray(arr):
    arr = np.asarray(arr)
    # Preserve a Z stack if it is grayscale 3D. Convert RGB images to RGB and simple channel-last images.
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        return arr[..., :3]
    if arr.ndim == 3:
        return arr  # interpreted as a grayscale stack when uploaded as TIFF
    if arr.ndim == 4 and arr.shape[-1] in (3, 4):
        return arr[..., :3]
    return arr

def to_rgb2d(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        a = normalize_plane(arr)
        return np.stack([a, a, a], axis=-1)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        a = arr[..., :3].astype(np.float32)
        if a.max() > 1: a = a / 255.0
        return (np.clip(a, 0, 1) * 255).astype(np.uint8)
    if arr.ndim == 3:  # grayscale stack: maximum-intensity projection for overview only
        plane = np.max(arr, axis=0)
        a = normalize_plane(plane)
        return np.stack([a, a, a], axis=-1)
    raise ValueError(f"Unsupported image shape: {arr.shape}")

def normalize_plane(arr):
    arr = np.asarray(arr).astype(np.float32)
    finite = arr[np.isfinite(arr)]
    if not len(finite): return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo: hi = lo + 1
    return (np.clip((arr-lo)/(hi-lo), 0, 1)*255).astype(np.uint8)

def gray_from_rgb(rgb):
    return exposure.rescale_intensity(color.rgb2gray(rgb.astype(np.float32)/255.0), in_range="image", out_range=(0,1))

def entropy_gray(gray):
    hist, _ = np.histogram(gray, bins=64, range=(0,1), density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist*np.log2(hist))) if len(hist) else 0.0

def make_mask(gray, polarity="auto"):
    t = filters.threshold_otsu(gray)
    options = ["dark", "bright"] if polarity == "auto" else [polarity]
    candidates=[]
    for pol in options:
        m = gray < t if pol == "dark" else gray > t
        m = morphology.remove_small_objects(m, min_size=max(8, int(m.size*0.000015)))
        m = morphology.remove_small_holes(m, area_threshold=max(8, int(m.size*0.00002)))
        props=measure.regionprops(measure.label(m))
        border=sum(1 for p in props if p.bbox[0]==0 or p.bbox[1]==0 or p.bbox[2]>=m.shape[0] or p.bbox[3]>=m.shape[1])
        frac=float(m.mean())
        score=border/max(1,len(props))+max(0,frac-.8)+max(0,.003-frac)
        candidates.append((score,m,pol,t))
    _,m,pol,t=min(candidates,key=lambda x:x[0])
    return m,pol,float(t)

def morphology_features(mask, prefix="object"):
    labels=measure.label(mask)
    props=measure.regionprops(labels)
    min_area=max(8,int(mask.size*0.000015))
    props=[p for p in props if min_area <= p.area <= mask.size*.8]
    area=np.array([p.area for p in props],float)
    per=np.array([p.perimeter for p in props],float)
    circ=np.array([4*np.pi*p.area/(p.perimeter**2) if p.perimeter else 0 for p in props],float)
    out={
        f"{prefix}_count":int(len(props)), f"{prefix}_area_fraction":float(mask.mean()),
        f"{prefix}_area_mean_px":float(area.mean()) if len(area) else 0.,
        f"{prefix}_area_median_px":float(np.median(area)) if len(area) else 0.,
        f"{prefix}_area_std_px":float(area.std()) if len(area) else 0.,
        f"{prefix}_area_p90_px":float(np.percentile(area,90)) if len(area) else 0.,
        f"{prefix}_perimeter_mean_px":float(per.mean()) if len(per) else 0.,
        f"{prefix}_circularity_mean":float(circ.mean()) if len(circ) else 0.,
        f"{prefix}_eccentricity_mean":float(np.mean([p.eccentricity for p in props])) if len(props) else 0.,
        f"{prefix}_solidity_mean":float(np.mean([p.solidity for p in props])) if len(props) else 0.,
        f"{prefix}_extent_mean":float(np.mean([p.extent for p in props])) if len(props) else 0.,
    }
    return out, labels, props

def analyze_2d(rgb, image_type, polarity, pixel_size_um=None):
    gray=gray_from_rgb(rgb)
    mask,pol,threshold=make_mask(gray,polarity)
    feats,labels,props=morphology_features(mask,"segmented")
    edges=feature.canny(gray,sigma=1.0)
    q=np.clip((gray*7).astype(np.uint8),0,7)
    glcm=feature.graycomatrix(q,distances=[1,3],angles=[0,np.pi/4],levels=8,symmetric=True,normed=True)
    for p in ["contrast","homogeneity","energy","correlation"]:
        vals=feature.graycoprops(glcm,p)
        feats[f"texture_{p}_mean"]=float(vals.mean())
        feats[f"texture_{p}_std"]=float(vals.std())
    feats.update({
        "width_px":int(rgb.shape[1]),"height_px":int(rgb.shape[0]),"image_area_px":int(gray.size),
        "mean_intensity":float(gray.mean()),"std_intensity":float(gray.std()),
        "median_intensity":float(np.median(gray)),"intensity_entropy":entropy_gray(gray),
        "otsu_threshold":threshold,"edge_fraction":float(edges.mean()),
        "red_mean":float(rgb[:,:,0].mean()/255),"green_mean":float(rgb[:,:,1].mean()/255),
        "blue_mean":float(rgb[:,:,2].mean()/255),"segmentation_polarity":pol
    })
    if pixel_size_um and pixel_size_um > 0:
        feats["pixel_size_um"]=float(pixel_size_um)
        feats["segmented_area_mean_um2"]=feats["segmented_area_mean_px"]*pixel_size_um**2
        feats["segmented_perimeter_mean_um"]=feats["segmented_perimeter_mean_px"]*pixel_size_um
    if image_type == "3D tumour spheroid":
        if props:
            p=max(props,key=lambda x:x.area)
            r0,c0,r1,c1=p.bbox
            feats.update({
                "spheroid_largest_area_px":float(p.area),
                "spheroid_equivalent_diameter_px":float(p.equivalent_diameter_area),
                "spheroid_bbox_width_px":float(c1-c0),"spheroid_bbox_height_px":float(r1-r0),
                "spheroid_aspect_ratio":float((c1-c0)/(r1-r0)) if r1>r0 else 0.,
                "spheroid_circularity":float(4*np.pi*p.area/(p.perimeter**2)) if p.perimeter else 0.,
                "spheroid_solidity":float(p.solidity)
            })
            if pixel_size_um and pixel_size_um > 0:
                feats["spheroid_area_um2"]=float(p.area*pixel_size_um**2)
                feats["spheroid_equivalent_diameter_um"]=float(p.equivalent_diameter_area*pixel_size_um)
        else:
            for k in ["spheroid_largest_area_px","spheroid_equivalent_diameter_px","spheroid_bbox_width_px","spheroid_bbox_height_px","spheroid_aspect_ratio","spheroid_circularity","spheroid_solidity"]:
                feats[k]=0.
    overlay=rgb.copy()
    overlay[segmentation.find_boundaries(mask,mode="outer")]=[255,35,35]
    return feats,mask,overlay,gray

def stack_metrics(stack, z_spacing_um=None, pixel_size_um=None):
    a=np.asarray(stack)
    if a.ndim != 3:
        return {"stack_dimensions":str(a.shape),"stack_slices":int(a.shape[0]),"stack_volume_estimate_um3":np.nan}
    vol=[]
    for plane in a:
        p=normalize_plane(plane)
        gray=p.astype(float)/255
        try:
            t=filters.threshold_otsu(gray)
            m=gray<t if gray.mean()>t else gray>t
            m=morphology.remove_small_objects(m,min_size=max(8,int(m.size*.00002)))
            vol.append(int(m.sum()))
        except Exception:
            vol.append(0)
    out={"stack_dimensions":str(a.shape),"stack_slices":int(a.shape[0]),
         "stack_foreground_voxels_proxy":int(np.sum(vol))}
    if pixel_size_um and z_spacing_um and pixel_size_um>0 and z_spacing_um>0:
        out["stack_volume_proxy_um3"]=float(np.sum(vol)*pixel_size_um**2*z_spacing_um)
    else:
        out["stack_volume_proxy_um3"]=np.nan
    return out

def normalize_label(series):
    return series.astype(str).str.lower().str.strip().replace({
        "tumour":"cancer","tumor":"cancer","malignant":"cancer",
        "non-cancer":"normal","non_cancer":"normal","healthy":"normal","benign":"normal"
    })

modality=st.selectbox("Microscopy modality",["Unknown / mixed","Brightfield / optical","Fluorescence","Confocal","Electron microscopy","Public dataset / published figure"], help="Different modalities can have very different intensity and texture characteristics. Consider analyzing each modality separately.")
kind=st.selectbox("Primary image category",["Individual cells","3D tumour spheroid","Histopathology tissue","General microscopy"])
polarity_name=st.selectbox("Segmentation foreground",["Auto-detect","Darker structures","Brighter structures"])
polarity={"Auto-detect":"auto","Darker structures":"dark","Brighter structures":"bright"}[polarity_name]
col1,col2=st.columns(2)
with col1: pixel_size=st.number_input("Pixel size (µm/pixel; 0 if unknown)",min_value=0.0,value=0.0,step=0.01)
with col2: z_spacing=st.number_input("Z spacing (µm; stacks only, 0 if unknown)",min_value=0.0,value=0.0,step=0.1)

tab1,tab2,tab3,tab4,tab5=st.tabs(["Image analysis & reports","Time-lapse comparison","Cancer / normal model","Methods & workflow","Saved research history"])

with tab1:
    uploads=st.file_uploader("Upload images or TIFF stacks",type=["png","jpg","jpeg","tif","tiff","bmp"],accept_multiple_files=True,key="images")
    if uploads:
        rows=[]
        for up in uploads:
            try:
                arr,raw_stack=read_image_file(up)
                if raw_stack is not None and np.asarray(raw_stack).ndim==3 and np.asarray(raw_stack).shape[-1] not in (3,4):
                    stack=np.asarray(raw_stack)
                    overview=to_rgb2d(stack)
                    sm=stack_metrics(stack,z_spacing if z_spacing>0 else None,pixel_size if pixel_size>0 else None)
                    with st.expander(f"{up.name} — possible image stack",expanded=len(uploads)==1):
                        st.image(overview,caption="Maximum-intensity projection (visual overview only)",use_container_width=True)
                        st.write(sm)
                        st.caption("Automatic stack volume is a threshold-based proxy, not a validated 3D segmentation. Confirm stack axis order and calibration.")
                    rows.append({"filename":up.name,"image_type":"stack",**sm})
                else:
                    rgb=to_rgb2d(arr)
                    feats,mask,overlay,gray=analyze_2d(rgb,kind,polarity,pixel_size if pixel_size>0 else None)
                    rows.append({"filename":up.name,"image_type":kind,**feats})
                    with st.expander(f"Inspect {up.name}",expanded=len(uploads)==1):
                        a,b,c=st.columns(3)
                        a.image(rgb,caption="Original",use_container_width=True)
                        b.image(mask.astype(np.uint8)*255,caption="Threshold mask",clamp=True,use_container_width=True)
                        c.image(overlay,caption="Boundary overlay",use_container_width=True)
                        st.dataframe(pd.DataFrame({"feature":list(feats.keys()),"value":list(feats.values())}),use_container_width=True)
                        if os.path.exists(MODEL_PATH):
                            try:
                                model=joblib.load(MODEL_PATH)
                                numeric={k:v for k,v in feats.items() if isinstance(v,(int,float,np.integer,np.floating))}
                                X=pd.DataFrame([numeric]).reindex(columns=model.feature_names_in_,fill_value=np.nan)
                                pred=model.predict(X)[0]
                                probs=model.predict_proba(X)[0]
                                st.subheader(f"Exploratory model output: {str(pred).upper()}")
                                st.json({str(c):round(float(p),3) for c,p in zip(model.classes_,probs)})
                            except Exception as e: st.info(f"Saved model not applied: {e}")
            except Exception as e:
                st.error(f"Could not read {up.name}: {e}")
        if rows:
            df=pd.DataFrame(rows)
            st.subheader("Batch measurements")
            st.dataframe(df,use_container_width=True)
            st.download_button("Download measurements CSV",df.to_csv(index=False).encode(),"cellscope_v5_measurements.csv","text/csv")

            st.subheader("Sample and experiment metadata")
            meta = pd.DataFrame({"filename": df["filename"].astype(str)})
            for col in ["sample_id", "specimen_id", "spheroid_id", "group", "treatment", "dose", "timepoint", "label"]:
                meta[col] = ""
            meta = st.data_editor(
                meta, num_rows="fixed", use_container_width=True, key="v5_batch_metadata",
                column_config={
                    "timepoint": st.column_config.TextColumn("timepoint (numeric, e.g. hours)"),
                    "label": st.column_config.SelectboxColumn("verified label (optional)", options=["", "normal", "cancer"]),
                    "group": st.column_config.TextColumn("group (e.g. control / TTFields)")
                }
            )
            enriched = pd.concat([df.reset_index(drop=True), meta.reset_index(drop=True)], axis=1)
            enriched["modality"] = modality
            enriched["image_category"] = kind
            enriched["timepoint"] = enriched["timepoint"].apply(safe_num)

            save_col, history_col = st.columns(2)
            with save_col:
                if st.button("Save this batch to local research database", key="save_v5_batch"):
                    save_measurements(enriched.to_dict(orient="records"))
                    st.success(f"Saved {len(enriched)} image records to {DB_PATH}.")
            with history_col:
                st.caption("The database stays on this computer in the folder from which you launch Streamlit. Back it up with your project files.")

            # Per-batch written report and optional time-aware forecast.
            st.subheader("Comprehensive batch report and exploratory forecast")
            st.caption("The report describes measurements extracted from this upload batch. Forecasts require time-ordered measurements from the same sample/spheroid; unrelated images cannot establish a growth trajectory.")
            numeric_cols=[c for c in df.select_dtypes(include=[np.number]).columns if df[c].notna().any()]
            if numeric_cols:
                report=[]
                report.append("CELLSCOPE RESEARCH — BATCH ANALYSIS REPORT")
                report.append("="*46)
                report.append(f"Images/files successfully analyzed: {len(df)}")
                report.append(f"Image category selected: {kind}")
                report.append(f"Microscopy modality selected: {modality}")
                report.append(f"Segmentation foreground setting: {polarity_name}")
                report.append(f"Pixel calibration: {pixel_size:g} µm/pixel" if pixel_size>0 else "Pixel calibration: not supplied; pixel-based measurements are not physical units")
                report.append(f"Z spacing: {z_spacing:g} µm" if z_spacing>0 else "Z spacing: not supplied")
                report.append("")
                report.append("BATCH-LEVEL FINDINGS")
                report.append("-"*24)
                report.append(f"Rows with measurements: {len(df)}; columns/features recorded: {len(df.columns)}.")
                if "image_type" in df:
                    report.append("File types/categories: " + ", ".join(f"{k} ({v})" for k,v in df["image_type"].value_counts(dropna=False).items()) + ".")
                # Useful interpretable features, prioritizing biological measurements.
                preferred=[c for c in numeric_cols if any(x in c.lower() for x in ["spheroid_area","equivalent_diameter","volume_proxy","circularity","solidity","segmented_count","area_fraction","mean_intensity","edge_fraction"])]
                chosen=preferred[:12] if preferred else numeric_cols[:12]
                for c in chosen:
                    vals=pd.to_numeric(df[c],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
                    if len(vals):
                        report.append(f"• {c}: mean {vals.mean():.4g}, median {vals.median():.4g}, range {vals.min():.4g}–{vals.max():.4g} (n={len(vals)}).")
                # Variability notes help flag heterogeneous batches without asserting biology.
                area_col=next((c for c in ["spheroid_area_um2","spheroid_largest_area_px","spheroid_equivalent_diameter_um","spheroid_equivalent_diameter_px","segmented_area_mean_um2","segmented_area_mean_px"] if c in df.columns),None)
                if area_col:
                    vals=pd.to_numeric(df[area_col],errors="coerce").dropna()
                    if len(vals)>=2 and vals.mean()!=0:
                        cv=vals.std(ddof=1)/abs(vals.mean())
                        report.append(f"Across-image variability in {area_col}: coefficient of variation {cv:.1%}. This may reflect biology, imaging differences, segmentation errors, or a mixture of these factors.")
                report.append("")
                report.append("INTERPRETATION AND QUALITY CHECKS")
                report.append("- Threshold-based segmentation and image features are algorithmic measurements, not direct proof of cancer status or treatment efficacy.")
                report.append("- Differences between images may arise from magnification, staining, illumination, microscope modality, focus, or sample preparation.")
                report.append("- Inspect original images, masks, and boundary overlays before interpreting measurements. Use consistent calibration and acquisition settings.")
                report.append("- This batch report does not make a clinical diagnosis.")

                st.markdown("#### Add timepoint/sample information for forecasts")
                meta=pd.DataFrame({"filename":df["filename"].astype(str)})
                meta["sample_id"]=""
                meta["timepoint"]=""
                meta["group"]=""
                meta=st.data_editor(meta, num_rows="fixed", use_container_width=True, key="batch_forecast_metadata", column_config={
                    "timepoint":st.column_config.TextColumn("timepoint (numeric; e.g. hours or days)"),
                    "sample_id":st.column_config.TextColumn("sample_id (same biological unit across times)"),
                    "group":st.column_config.TextColumn("group/treatment (optional)")})
                timed=pd.concat([df.reset_index(drop=True),meta[["sample_id","timepoint","group"]].reset_index(drop=True)],axis=1)
                timed["timepoint_numeric"]=pd.to_numeric(timed["timepoint"],errors="coerce")
                forecast_rows=[]
                metric_candidates=[c for c in ["spheroid_area_um2","spheroid_largest_area_px","spheroid_equivalent_diameter_um","spheroid_equivalent_diameter_px","spheroid_volume_proxy_um3","stack_volume_proxy_um3","spheroid_circularity","spheroid_solidity"] if c in timed.columns]
                if not metric_candidates:
                    metric_candidates=[c for c in numeric_cols if any(x in c.lower() for x in ["area","diameter","circularity","volume_proxy"])][:8]
                if st.button("Generate written report and future estimates",key="generate_batch_report"):
                    forecast_rows=[]
                    if metric_candidates:
                        for sid,g in timed.dropna(subset=["timepoint_numeric"]).groupby("sample_id",dropna=False):
                            sid=str(sid).strip()
                            if not sid or sid.lower()=="nan":
                                continue
                            g=g.sort_values("timepoint_numeric")
                            for metric in metric_candidates:
                                sub=g[["timepoint_numeric",metric]].copy()
                                sub[metric]=pd.to_numeric(sub[metric],errors="coerce")
                                sub=sub.dropna().groupby("timepoint_numeric",as_index=False)[metric].mean()
                                if len(sub)<3 or sub["timepoint_numeric"].nunique()<3:
                                    continue
                                x=sub[["timepoint_numeric"]].to_numpy(dtype=float); y=sub[metric].to_numpy(dtype=float)
                                model=LinearRegression().fit(x,y)
                                pred=model.predict(np.array([[x.max()+1],[x.max()+2]],dtype=float))
                                fitted=model.predict(x)
                                ss_res=float(np.sum((y-fitted)**2)); ss_tot=float(np.sum((y-y.mean())**2))
                                r2=1-ss_res/ss_tot if ss_tot>0 else np.nan
                                slope=float(model.coef_[0])
                                forecast_rows.append({"sample_id":sid,"metric":metric,"observed_timepoints":len(sub),"last_timepoint":float(x.max()),"slope_per_time_unit":slope,"estimate_next_time_unit":float(pred[0]),"estimate_two_time_units_ahead":float(pred[1]),"in_sample_R2_not_validation":r2})
                    if forecast_rows:
                        fdf=pd.DataFrame(forecast_rows)
                        report.append("")
                        report.append("EXPLORATORY LINEAR TREND ESTIMATES")
                        report.append("-"*36)
                        report.append("These are simple linear extrapolations, not validated biological forecasts. They assume the recent trend continues and can be unreliable for nonlinear growth, treatment response, saturation, or measurement noise.")
                        for _,r in fdf.iterrows():
                            report.append(f"• Sample {r['sample_id']}, {r['metric']}: trend {r['slope_per_time_unit']:.4g} units/time unit; estimated one time unit after last observation {r['estimate_next_time_unit']:.4g}; two time units after {r['estimate_two_time_units_ahead']:.4g}; in-sample R² {r['in_sample_R2_not_validation']:.3g}.")
                        st.dataframe(fdf,use_container_width=True)
                        st.download_button("Download forecast estimates CSV",fdf.to_csv(index=False).encode(),"cellscope_exploratory_forecasts.csv","text/csv",key="forecast_download")
                    else:
                        report.append("")
                        report.append("FUTURE PREDICTION STATUS")
                        report.append("No forecast was produced. Enter a numeric timepoint and a consistent sample_id for repeated images of the same biological unit. At least three distinct timepoints per sample are required for the simple trend model. For cross-sectional images without time metadata, future change cannot be inferred responsibly.")
                    report_text="\n".join(report)
                    st.session_state["cellscope_batch_report"] = report_text
                    save_report(report_text, "CellScope v5 batch analysis report")
                if st.session_state.get("cellscope_batch_report"):
                    st.markdown("#### Written summary")
                    st.text_area("Generated report",st.session_state["cellscope_batch_report"],height=360)
                    st.download_button("Download written report (TXT)",st.session_state["cellscope_batch_report"].encode("utf-8"),"cellscope_batch_report.txt","text/plain",key="report_download")

with tab2:
    st.markdown("""
    Upload a CSV of measurements for repeated images. Recommended columns:
    - `sample_id` or `spheroid_id` to identify the same biological unit
    - `timepoint` as numeric hours/days from treatment or baseline
    - `group` such as `control` or `treated`
    - `spheroid_area_um2` or `spheroid_largest_area_px`, and optionally `spheroid_equivalent_diameter_um`

    This module plots observed measurements over time; it does not automatically identify the same spheroid across arbitrary images.
    """)
    track=st.file_uploader("Upload time-lapse measurement CSV",type=["csv"],key="timelapse")
    if track:
        df=pd.read_csv(track)
        st.dataframe(df.head(30),use_container_width=True)
        needed={"timepoint"}
        metrics=[c for c in df.columns if any(s in c.lower() for s in ["spheroid_area","diameter","circularity","volume_proxy"])]
        if "timepoint" not in df.columns or not metrics:
            st.error("CSV must contain a numeric 'timepoint' column and at least one spheroid area, diameter, circularity, or volume measurement column.")
        else:
            metric=st.selectbox("Measurement to plot",metrics)
            groupcol="group" if "group" in df.columns else None
            idcol=next((c for c in ["spheroid_id","sample_id","specimen_id"] if c in df.columns),None)
            df["timepoint"]=pd.to_numeric(df["timepoint"],errors="coerce")
            df[metric]=pd.to_numeric(df[metric],errors="coerce")
            if groupcol:
                chart=df.groupby(["timepoint",groupcol],dropna=False)[metric].agg(["mean","std","count"]).reset_index()
                st.line_chart(chart.pivot(index="timepoint",columns=groupcol,values="mean"))
                st.write("Group summary (mean, standard deviation, sample count)")
                st.dataframe(chart,use_container_width=True)
            elif idcol:
                st.line_chart(df.pivot_table(index="timepoint",columns=idcol,values=metric,aggfunc="mean"))
            else:
                st.line_chart(df.groupby("timepoint")[metric].mean())
            if idcol and df["timepoint"].nunique()>1:
                st.subheader("Relative change from each sample's first recorded timepoint")
                df=df.sort_values("timepoint")
                df["baseline"]=df.groupby(idcol)[metric].transform("first")
                df["relative_change_percent"]=np.where(df["baseline"]!=0,(df[metric]/df["baseline"]-1)*100,np.nan)
                st.dataframe(df[[idcol,"timepoint",metric,"relative_change_percent"]],use_container_width=True)
                st.line_chart(df.pivot_table(index="timepoint",columns=idcol,values="relative_change_percent",aggfunc="mean"))
            st.download_button("Download plotted data CSV",df.to_csv(index=False).encode(),"cellscope_timelapse_summary.csv","text/csv")

with tab3:
    st.markdown("""
    For labelled data, train a **pilot** cancer-versus-normal classifier from the numerical features CSV exported from Image analysis. Since your current images are unlabelled, use the exploratory clustering option below to explore feature similarities. Clusters are NOT cancer/normal diagnoses.

    For supervised classification, add a verified `label` column (`normal` or `cancer`). Keep specimen/patient IDs as metadata and do not use them as predictive features.

    For fewer than 100 images, report results as exploratory. If multiple images come from one specimen, use specimen-level/group-aware validation; the basic cross-validation below is not group-aware and can overestimate performance.
    """)

    st.markdown("### Unlabelled image exploration (not diagnostic)")
    cluster_csv = st.file_uploader("Upload an unlabelled feature CSV", type=["csv"], key="unlabelled_features")
    if st.button("Explore feature clusters", key="cluster_unlabelled"):
        if cluster_csv is None:
            st.error("Upload a feature CSV first.")
        else:
            try:
                cdata = pd.read_csv(cluster_csv)
                excluded = {"filename","image_type","modality","image_category","sample_id","patient_id","specimen_id","spheroid_id","group","treatment","dose","timepoint","label"}
                numeric = cdata.drop(columns=[c for c in cdata.columns if c.lower() in excluded], errors="ignore").select_dtypes(include=[np.number])
                numeric = numeric.replace([np.inf,-np.inf], np.nan)
                numeric = numeric.loc[:, numeric.notna().any()]
                if len(numeric) < 4 or numeric.shape[1] < 2:
                    raise ValueError("Clustering needs at least 4 images and 2 numeric features.")
                numeric = numeric.fillna(numeric.median()).fillna(0)
                scaler = ClusterScaler()
                scaled = scaler.fit_transform(numeric)
                k = st.slider("Number of exploratory clusters", 2, min(6, len(numeric)-1), min(3, len(numeric)-1), key="cluster_k")
                km = KMeans(n_clusters=k, n_init=20, random_state=42)
                cdata["exploratory_cluster"] = km.fit_predict(scaled) + 1
                st.dataframe(cdata[["exploratory_cluster"] + [c for c in cdata.columns if c.lower() in {"filename","sample_id","group","timepoint"}]], use_container_width=True)
                st.caption("Clusters group images with similar numeric feature profiles. They do not identify malignancy or treatment response without validated labels and experimental design.")
                st.download_button("Download exploratory cluster assignments", cdata.to_csv(index=False).encode(), "cellscope_unlabelled_clusters.csv", "text/csv")
            except Exception as e:
                st.error(str(e))

    csv=st.file_uploader("Upload labelled feature CSV",type=["csv"],key="labels")
    if st.button("Train pilot classifier"):
        if csv is None:
            st.error("Upload a labelled feature CSV first.")
        else:
            try:
                data=pd.read_csv(csv)
                if "label" not in data.columns: raise ValueError("CSV must include a 'label' column.")
                y=normalize_label(data["label"])
                valid=y.isin(["normal","cancer"])
                data=data.loc[valid].copy(); y=y.loc[valid].to_numpy()
                excluded={"label","filename","image_type","sample_id","patient_id","specimen_id","group","timepoint","spheroid_id"}
                X=data.drop(columns=[c for c in data.columns if c.lower() in excluded],errors="ignore").select_dtypes(include=[np.number])
                counts=pd.Series(y).value_counts()
                if X.shape[1]==0: raise ValueError("No numeric feature columns found.")
                if len(counts)<2 or counts.min()<3: raise ValueError("Need at least 3 images in each class for this preliminary workflow.")
                folds=min(5,int(counts.min()))
                model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),RandomForestClassifier(n_estimators=300,class_weight="balanced",min_samples_leaf=2,random_state=42))
                cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=42)
                scores=cross_val_score(model,X,y,cv=cv,scoring="balanced_accuracy")
                model.fit(X,y)
                model.feature_names_in_=np.asarray(X.columns,dtype=object)
                joblib.dump(model,MODEL_PATH)
                st.metric("Mean cross-validated balanced accuracy",f"{scores.mean():.1%}")
                st.write("Fold scores:",", ".join(f"{v:.1%}" for v in scores))
                st.write(f"Images: {len(y)} · Numeric features: {X.shape[1]}")
                st.warning("This is not an external validation result. With small datasets, scores are unstable; do not report them as evidence of clinical performance.")
                st.success(f"Pilot model saved as {MODEL_PATH}.")
            except Exception as e: st.error(str(e))

with tab4:
    st.markdown("""
    ### Three separate research objectives
    **Cell classification:** morphology/texture features can be explored, but they do not prove malignancy. Staining, magnification, illumination, and specimen source can dominate the signal.

    **Treatment response:** use matched treated/control experiments and record dose, exposure duration, replicate, spheroid ID, and timepoint. Compare trajectories and uncertainty, not just a single image.

    **Spheroid growth and structure:** use calibrated images to estimate area/diameter; true volume requires suitable 3D data and correct Z-axis spacing. A maximum-intensity projection is for visualization, not volume measurement.

    ### Recommended data sheet
    `filename, label, image_type, sample_id, specimen_id, spheroid_id, group, treatment, dose, timepoint, pixel_size_um, z_spacing_um, microscope, magnification, stain`

    ### Limitations
    - Threshold segmentation is a baseline and may fail for crowded cells, variable staining, fluorescence channels, or low contrast.
    - Different modalities should generally be analyzed in separate pipelines.
    - Public-paper images may be compressed, cropped, or lack calibration and ground truth.
    - Do not split related images from the same sample across training and test sets.
    - Clinical use requires rigorous independent validation and regulatory review.
    """)


with tab5:
    st.subheader("Saved measurements and reports")
    st.caption("Records are stored locally in a SQLite database. Saving is manual; uploaded images themselves are not stored, only their measurements and metadata.")
    try:
        history = load_saved_measurements()
        if history.empty:
            st.info("No saved measurements yet. Analyze a batch and click 'Save this batch to local research database'.")
        else:
            st.write(f"Saved image records: {len(history)}")
            st.dataframe(history.drop(columns=["features_json"], errors="ignore").head(200), use_container_width=True)
            st.download_button("Export saved metadata table", history.drop(columns=["features_json"], errors="ignore").to_csv(index=False).encode(), "cellscope_saved_history.csv", "text/csv")
            if st.button("Rebuild feature table from saved records", key="rebuild_saved_features"):
                records = []
                for _, row in history.iterrows():
                    try:
                        features = json.loads(row["features_json"])
                    except Exception:
                        features = {}
                    records.append({
                        "id": row["id"], "analyzed_at": row["analyzed_at"], "filename": row["filename"],
                        "modality": row["modality"], "image_category": row["image_category"],
                        "sample_id": row["sample_id"], "specimen_id": row["specimen_id"],
                        "spheroid_id": row["spheroid_id"], "group": row["group_name"],
                        "treatment": row["treatment"], "dose": row["dose"], "timepoint": row["timepoint"],
                        "label": row["label"], **features
                    })
                featdf = pd.DataFrame(records)
                st.dataframe(featdf, use_container_width=True)
                st.download_button("Download combined historical feature table", featdf.to_csv(index=False).encode(), "cellscope_historical_features.csv", "text/csv", key="historical_features_dl")
        with sqlite3.connect(DB_PATH) as conn:
            reports_df = pd.read_sql_query("SELECT id, created_at, report_title, report_text FROM reports ORDER BY id DESC", conn)
        st.markdown("### Saved reports")
        if reports_df.empty:
            st.info("No reports saved yet. Generate a report in Image analysis & reports.")
        else:
            chosen = st.selectbox("Choose a saved report", reports_df["id"].tolist(), format_func=lambda x: f"Report #{x} — {reports_df.loc[reports_df.id == x, 'created_at'].iloc[0]}")
            report_text = reports_df.loc[reports_df.id == chosen, "report_text"].iloc[0]
            st.text_area("Saved report content", report_text, height=300)
            st.download_button("Download selected saved report", report_text.encode("utf-8"), f"cellscope_report_{chosen}.txt", "text/plain")
    except Exception as e:
        st.error(f"Could not read local research database: {e}")
