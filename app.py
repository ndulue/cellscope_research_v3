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
import joblib
import tifffile
import matplotlib.pyplot as plt

APP_TITLE = "CellScope Research v3"
MODEL_PATH = "cellscope_v3_model.joblib"
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title("🔬 CellScope Research v3")
st.caption("Research workflow for cell morphology, cancer/normal classification, spheroid tracking, and microscopy stacks.")

st.warning(
    "Disclaimer:Research prototype only not a validated diagnostic system. Do not use its outputs for clinical decisions. "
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

kind=st.selectbox("Primary image category",["Individual cells","3D tumour spheroid","Histopathology tissue","General microscopy"])
polarity_name=st.selectbox("Segmentation foreground",["Auto-detect","Darker structures","Brighter structures"])
polarity={"Auto-detect":"auto","Darker structures":"dark","Brighter structures":"bright"}[polarity_name]
col1,col2=st.columns(2)
with col1: pixel_size=st.number_input("Pixel size (µm/pixel; 0 if unknown)",min_value=0.0,value=0.0,step=0.01)
with col2: z_spacing=st.number_input("Z spacing (µm; stacks only, 0 if unknown)",min_value=0.0,value=0.0,step=0.1)

tab1,tab2,tab3,tab4=st.tabs(["Image analysis","Time-lapse comparison","Cancer / normal model","Methods & workflow"])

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
            st.download_button("Download measurements CSV",df.to_csv(index=False).encode(),"cellscope_v3_measurements.csv","text/csv")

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
    Train a **pilot** cancer-versus-normal classifier from the numerical features CSV exported from Image analysis.
    Add a `label` column (`normal` or `cancer`). Keep specimen/patient IDs as metadata and do not use them as predictive features.

    For fewer than 100 images, report results as exploratory. If multiple images come from one specimen, use specimen-level/group-aware validation; the basic cross-validation below is not group-aware and can overestimate performance.
    """)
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
