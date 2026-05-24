import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_v2_preprocess_input
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess_input
    from tensorflow.keras.layers import (
        BatchNormalization,
        Dense,
        Dropout,
        GlobalAveragePooling2D,
        Input,
        Lambda,
        Resizing,
    )

    TENSORFLOW_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    tf = None
    keras = None
    MobileNetV2 = None
    mobilenet_v2_preprocess_input = None
    ResNet50 = None
    resnet50_preprocess_input = None
    BatchNormalization = None
    Dense = Dropout = GlobalAveragePooling2D = Input = Lambda = Resizing = None
    TENSORFLOW_IMPORT_ERROR = exc


APP_DIR = Path(__file__).parent
RAF_WEIGHTS_PATH = APP_DIR / "rafdb_resnet50_multihead.weights.h5"
RAF_WEIGHTS_NPZ_PATH = APP_DIR / "rafdb_resnet50_multihead.weights.npz"
RAF_METADATA_PATH = APP_DIR / "rafdb_metadata.json"
WEIGHTS_PATH = APP_DIR / "fer2013_multihead.weights.h5"
WEIGHTS_NPZ_PATH = APP_DIR / "fer2013_multihead.weights.npz"
METADATA_PATH = APP_DIR / "fer2013_metadata.json"

APP_MODEL_VARIANT = os.environ.get("APP_MODEL_VARIANT", "ensemble").strip().lower()
USE_RAF_MODEL = APP_MODEL_VARIANT != "fer"
ENSEMBLE_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
ENSEMBLE_CLASS_WEIGHTS = {
    "happy": (0.20, 0.80),
    "sad": (0.70, 0.30),
    "fear": (0.30, 0.70),
    "disgust": (0.70, 0.30),
    "angry": (0.70, 0.30),
    "neutral": (0.55, 0.45),
    "surprise": (0.55, 0.45),
}
HIGH_CONFIDENCE_THRESHOLD = 0.90

DEFAULT_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

EMOTION_LABELS_RO = {
    "angry": "Furie",
    "disgust": "Dezgust",
    "fear": "Frica",
    "happy": "Bucurie",
    "neutral": "Neutru",
    "sad": "Tristete",
    "surprise": "Surpriza",
}


st.set_page_config(
    page_title="FER-2013 Emotion Classifier",
    page_icon=":)",
    layout="centered",
)


st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 2.25rem;
        max-width: 980px;
    }
    .app-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: 0;
        margin-bottom: 0.2rem;
    }
    .app-subtitle {
        color: #5d6673;
        font-size: 1.03rem;
        margin-bottom: 1.4rem;
    }
    .prediction-box {
        border: 1px solid #e3e8ef;
        border-radius: 8px;
        padding: 1.1rem 1.2rem;
        background: #ffffff;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.06);
        margin-top: 0.5rem;
    }
    .prediction-label {
        color: #475569;
        font-size: 0.9rem;
        margin-bottom: 0.1rem;
    }
    .prediction-value {
        color: #0f172a;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .prediction-confidence {
        color: #334155;
        font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_metadata():
    metadata_path = RAF_METADATA_PATH if USE_RAF_MODEL and RAF_METADATA_PATH.exists() else METADATA_PATH

    if not metadata_path.exists():
        return {
            "classes": DEFAULT_CLASSES,
            "train_mean": 0.5,
            "train_std": 0.25,
            "combine_main_weight": 0.85,
            "combine_aux_weight": 0.15,
        }

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    metadata.setdefault("classes", DEFAULT_CLASSES)
    metadata.setdefault("train_mean", 0.5)
    metadata.setdefault("train_std", 0.25)
    metadata.setdefault("combine_main_weight", 0.85)
    metadata.setdefault("combine_aux_weight", 0.15)
    metadata["_metadata_file"] = metadata_path.name
    return metadata


def load_metadata_file(metadata_path):
    if not metadata_path.exists():
        return {
            "classes": DEFAULT_CLASSES,
            "train_mean": 0.5,
            "train_std": 0.25,
            "combine_main_weight": 0.85,
            "combine_aux_weight": 0.15,
        }

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    metadata.setdefault("classes", DEFAULT_CLASSES)
    metadata.setdefault("train_mean", 0.5)
    metadata.setdefault("train_std", 0.25)
    metadata.setdefault("combine_main_weight", 0.85)
    metadata.setdefault("combine_aux_weight", 0.15)
    metadata["_metadata_file"] = metadata_path.name
    return metadata


def build_multihead_model(num_classes, compact_main_head=False):
    input_tensor = Input(shape=(48, 48, 1), name="fer_input")
    x = Lambda(
        lambda img: tf.image.grayscale_to_rgb(img),
        output_shape=(48, 48, 3),
        name="gray_to_rgb",
    )(input_tensor)
    x = Resizing(224, 224, interpolation="bilinear", name="resize_for_mobilenet")(x)
    x = Lambda(mobilenet_v2_preprocess_input, name="mobilenetv2_preprocess")(x)

    backbone = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None,
    )

    features = backbone(x, training=False)
    features = GlobalAveragePooling2D(name="global_average_pooling")(features)

    aux = Dense(64, activation="relu", kernel_initializer="he_normal", name="aux_dense_64")(features)
    aux = Dropout(0.25, name="aux_dropout")(aux)
    aux_output = Dense(num_classes, activation="softmax", name="aux_emotion")(aux)

    if compact_main_head:
        main = Dense(64, activation="relu", kernel_initializer="he_normal", name="main_dense_64")(features)
        main = Dropout(0.25, name="main_dropout_2")(main)
    else:
        main = Dense(128, activation="relu", kernel_initializer="he_normal", name="main_dense_128")(features)
        main = Dropout(0.45, name="main_dropout_1")(main)
        main = Dense(64, activation="relu", kernel_initializer="he_normal", name="main_dense_64")(main)
        main = Dropout(0.25, name="main_dropout_2")(main)
    main_output = Dense(num_classes, activation="softmax", name="main_emotion")(main)

    return keras.Model(
        inputs=input_tensor,
        outputs={
            "main_emotion": main_output,
            "aux_emotion": aux_output,
        },
        name="FER_MobileNetV2_MultiHead",
    )


def build_resnet50_multihead_model(num_classes, include_pair_heads=False, input_shape=(48, 48, 1), rgb_input=False):
    input_tensor = Input(shape=input_shape, name="rafdb_input" if rgb_input else "fer_input")
    if rgb_input:
        x = input_tensor
    else:
        x = Lambda(
            lambda img: tf.image.grayscale_to_rgb(img),
            output_shape=(input_shape[0], input_shape[1], 3),
            name="gray_to_rgb",
        )(input_tensor)
    x = Resizing(224, 224, interpolation="bilinear", name="resize_for_resnet50")(x)
    x = Lambda(resnet50_preprocess_input, name="resnet50_preprocess")(x)

    backbone = ResNet50(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None,
    )

    features = backbone(x, training=False)
    features = GlobalAveragePooling2D(name="global_average_pooling")(features)

    aux = Dense(128, activation="relu", kernel_initializer="he_normal", name="aux_dense_128")(features)
    aux = Dropout(0.30, name="aux_dropout")(aux)
    aux_output = Dense(num_classes, activation="softmax", name="aux_emotion")(aux)

    main = Dense(256, activation="relu", kernel_initializer="he_normal", name="main_dense_256")(features)
    main = BatchNormalization(name="main_bn_256")(main)
    main = Dropout(0.50, name="main_dropout_1")(main)
    main = Dense(128, activation="relu", kernel_initializer="he_normal", name="main_dense_128")(main)
    main = Dropout(0.35, name="main_dropout_2")(main)
    main_output = Dense(num_classes, activation="softmax", name="main_emotion")(main)

    outputs = {
        "main_emotion": main_output,
        "aux_emotion": aux_output,
    }

    if include_pair_heads:
        def build_pair_head(features, name):
            pair = Dense(64, activation="relu", kernel_initializer="he_normal", name=f"{name}_dense_64")(features)
            pair = Dropout(0.25, name=f"{name}_dropout")(pair)
            return Dense(2, activation="softmax", name=name)(pair)

        outputs["fs_pair"] = build_pair_head(features, "fs_pair")
        outputs["sn_pair"] = build_pair_head(features, "sn_pair")
        outputs["nh_pair"] = build_pair_head(features, "nh_pair")

    return keras.Model(
        inputs=input_tensor,
        outputs=outputs,
        name="FER_ResNet50_MultiHead",
    )


@st.cache_resource(show_spinner=False)
def load_model_and_metadata():
    metadata = load_metadata()

    if TENSORFLOW_IMPORT_ERROR is not None:
        return None, metadata, False

    use_raf = USE_RAF_MODEL and RAF_WEIGHTS_NPZ_PATH.exists() and RAF_METADATA_PATH.exists()
    weights_npz_path = RAF_WEIGHTS_NPZ_PATH if use_raf else WEIGHTS_NPZ_PATH
    weights_h5_path = RAF_WEIGHTS_PATH if use_raf else WEIGHTS_PATH
    is_raf_model = metadata.get("model") == "RAFDB_ResNet50_MultiHead" or metadata.get("input_pixels") == "0_255_rgb"

    if weights_npz_path.exists():
        weights_archive = np.load(weights_npz_path)
        weights = [weights_archive[f"arr_{i}"] for i in range(len(weights_archive.files))]
        if is_raf_model:
            model = build_resnet50_multihead_model(
                num_classes=len(metadata["classes"]),
                include_pair_heads=len(weights) > 332,
                input_shape=(100, 100, 3),
                rgb_input=True,
            )
        elif len(weights) >= 332 or metadata.get("model") == "FER_ResNet50_MultiHead":
            model = build_resnet50_multihead_model(
                num_classes=len(metadata["classes"]),
                include_pair_heads=len(weights) > 332,
            )
        else:
            compact_main_head = len(weights) == 268
            model = build_multihead_model(
                num_classes=len(metadata["classes"]),
                compact_main_head=compact_main_head,
            )
        model.set_weights(weights)
        loaded = True
    elif weights_h5_path.exists():
        if is_raf_model:
            model = build_resnet50_multihead_model(
                num_classes=len(metadata["classes"]),
                include_pair_heads=True,
                input_shape=(100, 100, 3),
                rgb_input=True,
            )
        else:
            model = build_multihead_model(num_classes=len(metadata["classes"]))
        model.load_weights(weights_h5_path)
        loaded = True
    else:
        model = build_multihead_model(num_classes=len(metadata["classes"]))
        loaded = False

    return model, metadata, loaded


def load_specific_model(model_key):
    if model_key == "raf":
        metadata = load_metadata_file(RAF_METADATA_PATH)
        weights_npz_path = RAF_WEIGHTS_NPZ_PATH
        weights_h5_path = RAF_WEIGHTS_PATH
    else:
        metadata = load_metadata_file(METADATA_PATH)
        weights_npz_path = WEIGHTS_NPZ_PATH
        weights_h5_path = WEIGHTS_PATH

    if TENSORFLOW_IMPORT_ERROR is not None:
        return None, metadata, False

    is_raf_model = metadata.get("model") == "RAFDB_ResNet50_MultiHead" or metadata.get("input_pixels") == "0_255_rgb"

    if weights_npz_path.exists():
        weights_archive = np.load(weights_npz_path)
        weights = [weights_archive[f"arr_{i}"] for i in range(len(weights_archive.files))]
        if is_raf_model:
            model = build_resnet50_multihead_model(
                num_classes=len(metadata["classes"]),
                include_pair_heads=len(weights) > 332,
                input_shape=(100, 100, 3),
                rgb_input=True,
            )
        elif len(weights) >= 332 or metadata.get("model") == "FER_ResNet50_MultiHead":
            model = build_resnet50_multihead_model(
                num_classes=len(metadata["classes"]),
                include_pair_heads=len(weights) > 332,
            )
        else:
            compact_main_head = len(weights) == 268
            model = build_multihead_model(
                num_classes=len(metadata["classes"]),
                compact_main_head=compact_main_head,
            )
        model.set_weights(weights)
        return model, metadata, True

    if weights_h5_path.exists():
        if is_raf_model:
            model = build_resnet50_multihead_model(
                num_classes=len(metadata["classes"]),
                include_pair_heads=True,
                input_shape=(100, 100, 3),
                rgb_input=True,
            )
        else:
            model = build_multihead_model(num_classes=len(metadata["classes"]))
        model.load_weights(weights_h5_path)
        return model, metadata, True

    return None, metadata, False


@st.cache_resource(show_spinner=False)
def load_ensemble_models():
    raf_model, raf_metadata, raf_loaded = load_specific_model("raf")
    fer_model, fer_metadata, fer_loaded = load_specific_model("fer")
    return {
        "raf": {"model": raf_model, "metadata": raf_metadata, "loaded": raf_loaded},
        "fer": {"model": fer_model, "metadata": fer_metadata, "loaded": fer_loaded},
    }


def preprocess_image_for_metadata(uploaded_image, metadata):
    uploaded_image.seek(0)
    is_raf_model = metadata.get("model") == "RAFDB_ResNet50_MultiHead" or metadata.get("input_pixels") == "0_255_rgb"
    image = Image.open(uploaded_image).convert("RGB" if is_raf_model else "L")
    display_image = image.copy()
    image_size = tuple(metadata.get("image_size", [100, 100] if is_raf_model else [48, 48]))
    image = image.resize(image_size)
    arr = np.asarray(image, dtype=np.float32)
    if not is_raf_model:
        arr = np.expand_dims(arr, axis=-1)
    arr = np.expand_dims(arr, axis=0)
    return display_image, arr


def preprocess_image(uploaded_image, mean, std):
    return preprocess_image_for_metadata(uploaded_image, metadata)


def get_prediction(model, batch, metadata):
    outputs = model.predict(batch, verbose=0)
    main_probs = outputs["main_emotion"]
    aux_probs = outputs["aux_emotion"]

    main_weight = float(metadata["combine_main_weight"])
    aux_weight = float(metadata["combine_aux_weight"])
    combined_probs = main_weight * main_probs + aux_weight * aux_probs
    combined_probs = combined_probs[0]

    top_index = int(np.argmax(combined_probs))
    return top_index, combined_probs, main_probs[0], aux_probs[0]


def align_probs_to_ensemble(probs, source_classes):
    aligned = np.zeros(len(ENSEMBLE_CLASSES), dtype=np.float32)
    target_index = {class_name: idx for idx, class_name in enumerate(ENSEMBLE_CLASSES)}
    for source_idx, class_name in enumerate(source_classes):
        if class_name in target_index:
            aligned[target_index[class_name]] = float(probs[source_idx])
    total = aligned.sum()
    if total > 0:
        aligned = aligned / total
    return aligned


def get_ensemble_prediction(uploaded_image, ensemble_models):
    raf_info = ensemble_models["raf"]
    fer_info = ensemble_models["fer"]

    _, raf_batch = preprocess_image_for_metadata(uploaded_image, raf_info["metadata"])
    _, fer_batch = preprocess_image_for_metadata(uploaded_image, fer_info["metadata"])

    raf_top, raf_probs_raw, raf_main, raf_aux = get_prediction(
        raf_info["model"], raf_batch, raf_info["metadata"]
    )
    fer_top, fer_probs_raw, fer_main, fer_aux = get_prediction(
        fer_info["model"], fer_batch, fer_info["metadata"]
    )

    raf_probs = align_probs_to_ensemble(raf_probs_raw, raf_info["metadata"]["classes"])
    fer_probs = align_probs_to_ensemble(fer_probs_raw, fer_info["metadata"]["classes"])

    raf_class = raf_info["metadata"]["classes"][raf_top]
    fer_class = fer_info["metadata"]["classes"][fer_top]
    raf_conf = float(raf_probs_raw[raf_top])
    fer_conf = float(fer_probs_raw[fer_top])

    ensemble_probs = np.zeros(len(ENSEMBLE_CLASSES), dtype=np.float32)
    for class_idx, class_name in enumerate(ENSEMBLE_CLASSES):
        raf_weight, fer_weight = ENSEMBLE_CLASS_WEIGHTS[class_name]
        ensemble_probs[class_idx] = raf_weight * raf_probs[class_idx] + fer_weight * fer_probs[class_idx]

    total = ensemble_probs.sum()
    if total > 0:
        ensemble_probs = ensemble_probs / total

    ensemble_top = int(np.argmax(ensemble_probs))
    ensemble_class = ENSEMBLE_CLASSES[ensemble_top]

    if raf_conf >= HIGH_CONFIDENCE_THRESHOLD or fer_conf >= HIGH_CONFIDENCE_THRESHOLD:
        if raf_conf >= fer_conf:
            decision_source = "RAF-DB peste prag"
            final_class = raf_class
            confidence = raf_conf
        else:
            decision_source = "FER-2013 peste prag"
            final_class = fer_class
            confidence = fer_conf
        final_index = ENSEMBLE_CLASSES.index(final_class)
    else:
        decision_source = "ensemble ponderat"
        final_class = ensemble_class
        final_index = ensemble_top
        confidence = float(ensemble_probs[ensemble_top])

    return {
        "final_index": final_index,
        "final_class": final_class,
        "confidence": confidence,
        "decision_source": decision_source,
        "ensemble_probs": ensemble_probs,
        "raf_probs": raf_probs,
        "fer_probs": fer_probs,
        "raf_class": raf_class,
        "fer_class": fer_class,
        "raf_conf": raf_conf,
        "fer_conf": fer_conf,
    }


st.markdown('<div class="app-title">Clasificare emotii din imagini</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Incarca o poza cu o fata, iar modelul antrenat pe FER-2013 o clasifica in una dintre cele 7 clase.</div>',
    unsafe_allow_html=True,
)

IS_ENSEMBLE = APP_MODEL_VARIANT == "ensemble"

if IS_ENSEMBLE:
    ensemble_models = load_ensemble_models()
    model = None
    metadata = {"classes": ENSEMBLE_CLASSES}
    classes = ENSEMBLE_CLASSES
    model_loaded = ensemble_models["raf"]["loaded"] and ensemble_models["fer"]["loaded"]
else:
    ensemble_models = None
    model, metadata, model_loaded = load_model_and_metadata()
    classes = metadata["classes"]

if TENSORFLOW_IMPORT_ERROR is not None:
    st.error("TensorFlow nu este instalat in mediul Python care ruleaza Streamlit.")
    st.code(
        "conda activate first\n"
        "python -m pip install tensorflow==2.10.1\n"
        "streamlit run app.py",
        language="powershell",
    )
    st.caption(
        "Pe calculatorul tau, mediul `base` are Python 3.13, dar TensorFlow pentru Windows trebuie rulat dintr-un mediu Python compatibil, de exemplu `first` cu Python 3.10."
    )
elif model_loaded:
    if IS_ENSEMBLE:
        st.success(
            "Ensemble incarcat: `rafdb_resnet50_multihead.weights.npz` + `fer2013_multihead.weights.npz`"
        )
    else:
        if RAF_WEIGHTS_NPZ_PATH.exists() and RAF_METADATA_PATH.exists() and USE_RAF_MODEL:
            loaded_file = RAF_WEIGHTS_NPZ_PATH.name
        elif WEIGHTS_NPZ_PATH.exists():
            loaded_file = WEIGHTS_NPZ_PATH.name
        elif RAF_WEIGHTS_PATH.exists() and RAF_METADATA_PATH.exists() and USE_RAF_MODEL:
            loaded_file = RAF_WEIGHTS_PATH.name
        else:
            loaded_file = WEIGHTS_PATH.name
        st.success(f"Model incarcat: `{loaded_file}`")
else:
    st.warning(
        "Nu am gasit fisierele de weight-uri pentru model. "
        "Ruleaza notebook-ul pana la celula de salvare a modelului, apoi reporneste aplicatia."
    )

uploaded_file = st.file_uploader(
    "Alege o imagine",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    uploaded_file.seek(0)
    display_image = Image.open(uploaded_file).convert("RGB")
    batch = None
    if not IS_ENSEMBLE:
        display_image, batch = preprocess_image(
            uploaded_file,
            metadata["train_mean"],
            metadata["train_std"],
        )

    left, right = st.columns([0.92, 1.08], gap="large")

    with left:
        st.image(display_image, caption="Imagine incarcata", use_column_width=True)

    with right:
        if model_loaded:
            if IS_ENSEMBLE:
                prediction = get_ensemble_prediction(uploaded_file, ensemble_models)
                predicted_class = prediction["final_class"]
                combined_probs = prediction["ensemble_probs"]
                raf_probs = prediction["raf_probs"]
                fer_probs = prediction["fer_probs"]
                confidence = prediction["confidence"]
                decision_source = prediction["decision_source"]
            else:
                top_index, combined_probs, main_probs, aux_probs = get_prediction(model, batch, metadata)
                predicted_class = classes[top_index]
                confidence = float(combined_probs[top_index])
                decision_source = "model"

            translated_class = EMOTION_LABELS_RO.get(predicted_class, predicted_class)

            st.markdown(
                f"""
                <div class="prediction-box">
                    <div class="prediction-label">Predictie finala</div>
                    <div class="prediction-value">{translated_class}</div>
                    <div class="prediction-confidence">Incredere: {confidence:.2%} | Sursa: {decision_source}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if IS_ENSEMBLE:
                results = (
                    pd.DataFrame(
                        {
                            "clasa": [EMOTION_LABELS_RO.get(cls, cls) for cls in classes],
                            "probabilitate": combined_probs,
                            "RAF-DB": raf_probs,
                            "FER-2013": fer_probs,
                        }
                    )
                    .sort_values("probabilitate", ascending=False)
                    .reset_index(drop=True)
                )
                st.caption(
                    f"RAF-DB: {EMOTION_LABELS_RO.get(prediction['raf_class'], prediction['raf_class'])} "
                    f"({prediction['raf_conf']:.2%}) | FER-2013: "
                    f"{EMOTION_LABELS_RO.get(prediction['fer_class'], prediction['fer_class'])} "
                    f"({prediction['fer_conf']:.2%})"
                )
                st.caption("Probabilitatile finale folosesc ponderi diferite pe clasa pentru RAF-DB si FER-2013.")
            else:
                results = (
                    pd.DataFrame(
                        {
                            "clasa": [EMOTION_LABELS_RO.get(cls, cls) for cls in classes],
                            "probabilitate": combined_probs,
                            "head principal": main_probs,
                            "head auxiliar": aux_probs,
                        }
                    )
                    .sort_values("probabilitate", ascending=False)
                    .reset_index(drop=True)
                )

            st.bar_chart(results.set_index("clasa")["probabilitate"])

            with st.expander("Detalii probabilitati"):
                format_cols = {col: "{:.2%}" for col in results.columns if col != "clasa"}
                st.dataframe(results.style.format(format_cols))
        else:
            st.info("Interfata este pregatita. Lipseste doar modelul salvat din notebook.")
else:
    st.info("Incarca o imagine pentru a porni clasificarea.")
