"""Student Performance Predictor - Streamlit web app (start it with:  python run.py)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow "python app.py" as well as "streamlit run app.py"
try:
    from streamlit.runtime import exists as _runtime_exists
    if not _runtime_exists():
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
        sys.exit(0)
except ImportError:
    pass

import core
from config import FEATURES, GROUP_ORDER, NEG_LABEL, POS_LABEL

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")


# --------------------------------------------------------------------------
# Load data and models (trained models ship with the project)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models (first start only may take a minute) ...")
def get_models():
    return core.load_models(log=print)


@st.cache_data
def get_raw() -> pd.DataFrame:
    return core.load_raw()


models, meta = get_models()
raw = get_raw()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 Student Predictor")
    mode_label = st.radio(
        "Prediction mode",
        [core.SCENARIO_TITLES["grades"], core.SCENARIO_TITLES["early"]],
        help="'With grades' is very accurate because earlier grades strongly predict the final "
             "grade. 'Early warning' predicts without G1/G2, which is much harder.")
    SCEN = "grades" if mode_label == core.SCENARIO_TITLES["grades"] else "early"
    USE_GRADES = core.SCENARIOS[SCEN]
    info = meta["scenarios"][SCEN]
    model = models[SCEN]
    best = next(b for b in info["leaderboard"] if b["selected"])
    st.divider()
    st.caption(f"**Model:** {info['best_model']}")
    st.metric("Cross-validated accuracy", f"{best['accuracy'] * 100:.1f}%")
    st.metric("ROC-AUC", f"{best['roc_auc']:.3f}")
    st.caption(f"Trained on {info['n_students']} students")
    st.divider()
    st.caption("Educational demo. Predictions can be wrong and must not be the only basis "
               "for academic decisions.")

INPUT_COLS = core.raw_columns(USE_GRADES)


def p_pass(df: pd.DataFrame) -> pd.Series:
    return pd.Series(core.predict_pass_proba(model, df, USE_GRADES), index=df.index)


def verdict(p: float):
    if p >= 0.75:
        return "Low risk of failing", "success"
    if p >= 0.50:
        return "Moderate risk of failing", "warning"
    return "High risk of failing", "error"


def advice(v: dict) -> list[str]:
    tips = []
    if v["failures"] > 0:
        tips.append("Past class failures - consider targeted remedial support.")
    if v["absences"] >= 10:
        tips.append("High number of absences - follow up on attendance.")
    if v["studytime"] <= 1:
        tips.append("Very low weekly study time - a study plan could help.")
    if v["higher"] == "no":
        tips.append("No plan for higher education - motivation support may help.")
    if v["goout"] >= 4 and (v["Dalc"] + v["Walc"]) >= 5:
        tips.append("Frequent going out combined with higher alcohol use.")
    if USE_GRADES:
        if v["G2"] < v["G1"]:
            tips.append("Grade dropped from G1 to G2 - find out what changed.")
        if v["G2"] < 10:
            tips.append("Latest grade is below the pass mark (10).")
    return tips or ["No obvious risk factors in the entered data."]


# --------------------------------------------------------------------------
# Form widgets (state is kept in st.session_state so examples can fill the form)
# --------------------------------------------------------------------------
for f in FEATURES:
    st.session_state.setdefault(f["name"], f["default"])

EXAMPLES = {
    "Default values": {},
    "Strong student": dict(studytime=4, failures=0, absences=1, higher="yes", Medu=4, Fedu=4,
                           G1=16, G2=17, goout=2, internet="yes"),
    "Average student": dict(G1=11, G2=11, studytime=2, absences=4),
    "At-risk student": dict(studytime=1, failures=2, absences=14, higher="no", Medu=1, Fedu=1,
                            G1=6, G2=5, goout=5, Walc=4, Dalc=2, schoolsup="yes"),
}


def apply_example():
    ex = EXAMPLES[st.session_state["example_choice"]]
    for f in FEATURES:
        st.session_state[f["name"]] = ex.get(f["name"], f["default"])


def render(f: dict):
    labels = f.get("labels")
    if f["type"] == "select":
        return st.selectbox(f["label"], f["options"], key=f["name"], help=f.get("help"))
    if labels:
        return st.select_slider(f["label"], options=list(range(f["min"], f["max"] + 1)),
                                format_func=lambda v, m=labels: m.get(v, str(v)),
                                key=f["name"], help=f.get("help"))
    return st.slider(f["label"], f["min"], f["max"], key=f["name"], help=f.get("help"))


# --------------------------------------------------------------------------
st.title("Student Performance Prediction")
st.caption("Predict whether a student will PASS (final grade 10 or higher) or FAIL.")
tab_pred, tab_batch, tab_data, tab_model, tab_about = st.tabs(
    ["🎯 Predict", "📂 Batch CSV", "📊 Data explorer", "🧠 Model performance", "ℹ️ About"])

# ============================= PREDICT ====================================
with tab_pred:
    if not USE_GRADES:
        st.info("Early-warning mode: no grades are used. This is much harder, so treat the result "
                "as a rough screening signal (cross-validated ROC-AUC "
                f"{best['roc_auc']:.2f}).")
    st.selectbox("Quick example", list(EXAMPLES), key="example_choice", on_change=apply_example)

    with st.form("student_form"):
        values = {}
        groups = [g for g in GROUP_ORDER if USE_GRADES or g != "Previous grades"]
        cols = st.columns(3)
        for i, group in enumerate(groups):
            with cols[i % 3]:
                st.subheader(group)
                for f in FEATURES:
                    if f["group"] == group and f["name"] in INPUT_COLS:
                        values[f["name"]] = render(f)
        go = st.form_submit_button("Predict performance", type="primary")

    if go:
        row = pd.DataFrame([values])[INPUT_COLS]
        p = float(p_pass(row).iloc[0])
        label, level = verdict(p)
        st.subheader("Result")
        a, b, c = st.columns(3)
        a.metric("Prediction", POS_LABEL if p >= 0.5 else NEG_LABEL)
        b.metric("Probability of PASS", f"{p * 100:.1f}%")
        c.metric("Probability of FAIL", f"{(1 - p) * 100:.1f}%")
        st.progress(min(max(p, 0.0), 1.0))
        getattr(st, level)(f"**{label}**")

        left, right = st.columns(2)
        with left:
            st.markdown("**Points to look at**")
            for t in advice(values):
                st.write(f"- {t}")
        with right:
            scenarios = {"Study time over 10 h/week": {"studytime": 4},
                         "No absences": {"absences": 0},
                         "No past failures": {"failures": 0},
                         "Wants higher education": {"higher": "yes"}}
            if USE_GRADES:
                scenarios["G2 improves by 2 points"] = {"G2": min(20, values["G2"] + 2)}
            names, rows = [], []
            for n, ch in scenarios.items():
                if any(values[k] != v for k, v in ch.items()):
                    names.append(n)
                    rows.append({**values, **ch})
            if rows:
                newp = p_pass(pd.DataFrame(rows)[INPUT_COLS]).values
                st.markdown("**What-if analysis**")
                st.dataframe(pd.DataFrame({
                    "Scenario": names,
                    "PASS probability": [f"{x * 100:.1f}%" for x in newp],
                    "Change": [f"{(x - p) * 100:+.1f} pts" for x in newp]}),
                    hide_index=True)
                st.caption("Associations learned from past data - not guaranteed cause and effect.")

# ============================= BATCH ======================================
with tab_batch:
    st.write("Upload a CSV with one student per row to predict many students at once.")
    tmpl = pd.DataFrame([{f["name"]: f["default"] for f in FEATURES if f["name"] in INPUT_COLS}])
    st.download_button("⬇️ Download CSV template", tmpl.to_csv(index=False),
                       file_name="student_template.csv", mime="text/csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        problems = core.validate_input(data, USE_GRADES)
        if problems:
            st.error("Cannot predict:\n\n" + "\n".join(f"- {x}" for x in problems))
        else:
            pp = p_pass(data)
            out = data.copy()
            out["predicted"] = [POS_LABEL if x >= 0.5 else NEG_LABEL for x in pp]
            out["pass_probability"] = pp.round(4).values
            m1, m2, m3 = st.columns(3)
            m1.metric("Students", len(out))
            m2.metric("Predicted PASS", int((out["predicted"] == POS_LABEL).sum()))
            m3.metric("Predicted FAIL", int((out["predicted"] == NEG_LABEL).sum()))
            st.dataframe(out.sort_values("pass_probability"))
            st.download_button("⬇️ Download predictions", out.to_csv(index=False),
                               file_name="predictions.csv", mime="text/csv")

# ============================= DATA EXPLORER ==============================
with tab_data:
    passed = raw["G3"] >= 10
    d = st.columns(4)
    d[0].metric("Students", len(raw))
    d[1].metric("Pass rate", f"{passed.mean() * 100:.1f}%")
    d[2].metric("Average final grade", f"{raw['G3'].mean():.1f}")
    d[3].metric("Average absences", f"{raw['absences'].mean():.1f}")

    st.subheader("Final grade (G3) distribution")
    st.bar_chart(raw["G3"].value_counts().sort_index().rename("students"))
    st.caption("Grades below 10 count as FAIL. The spike at 0 is mostly students who dropped out "
               "or did not sit the final exam.")

    st.subheader("Pass rate by feature")
    options = [f["name"] for f in FEATURES if f["name"] != "absences"
               and (USE_GRADES or f["name"] not in ("G1", "G2"))]
    labels = {f["name"]: f["label"] for f in FEATURES}
    choice = st.selectbox("Feature", options, format_func=lambda n: labels[n],
                          index=options.index("failures"))
    grp = (raw.assign(_pass=(raw["G3"] >= 10).astype(float)).groupby(choice)
           .agg(students=("_pass", "size"), **{"pass_rate_%": ("_pass", "mean")}))
    grp["pass_rate_%"] = grp["pass_rate_%"] * 100
    st.bar_chart(grp["pass_rate_%"])
    st.dataframe(grp.round(1))

    st.subheader("Correlation of numeric features with the final grade")
    corr = raw.select_dtypes("number").corr()["G3"].drop("G3").sort_values()
    st.bar_chart(corr.rename("correlation with G3"))

    with st.expander("Show raw dataset"):
        st.dataframe(raw)

# ============================= MODEL PERFORMANCE ==========================
with tab_model:
    st.subheader(f"{core.SCENARIO_TITLES[SCEN]} - selected model: {info['best_model']}")
    st.write("Several models were compared with **repeated 5-fold cross-validation** (2 repeats, "
             "10 tests per model). The best one by ROC-AUC was selected.")

    base = next(b for b in info["leaderboard"] if b["model"].startswith("Majority"))
    k = st.columns(5)
    k[0].metric("Accuracy", f"{best['accuracy'] * 100:.1f}%",
                f"{(best['accuracy'] - base['accuracy']) * 100:+.1f} vs always-PASS")
    k[1].metric("Balanced accuracy", f"{best['balanced_accuracy'] * 100:.1f}%")
    k[2].metric("F1 (PASS)", f"{best['f1']:.3f}")
    k[3].metric("ROC-AUC", f"{best['roc_auc']:.3f}")
    k[4].metric("Accuracy +/-", f"{best['accuracy_std'] * 100:.1f} pts")

    board = pd.DataFrame(info["leaderboard"])
    show = board[["model", "accuracy", "balanced_accuracy", "f1", "roc_auc", "selected"]].copy()
    show["selected"] = show["selected"].map({True: "✅", False: ""})
    show.columns = ["Model", "Accuracy", "Balanced acc.", "F1 (PASS)", "ROC-AUC", "Chosen"]
    st.dataframe(show.round(3), hide_index=True)
    st.bar_chart(board.set_index("model")["roc_auc"].rename("ROC-AUC (cross-validated)"))

    st.subheader("Hold-out test (20% of students never used for training)")
    h = info["holdout"]
    k = st.columns(5)
    k[0].metric("Accuracy", f"{h['accuracy'] * 100:.1f}%")
    k[1].metric("Recall FAIL", f"{h['recall_fail'] * 100:.1f}%")
    k[2].metric("Recall PASS", f"{h['recall_pass'] * 100:.1f}%")
    k[3].metric("ROC-AUC", f"{h['roc_auc']:.3f}")
    k[4].metric("MCC", f"{h['mcc']:.2f}")
    st.caption(f"Only {info['n_test']} students are in the hold-out set, so one student moves accuracy "
               "by more than 1 point. Cross-validation above is the more reliable estimate.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        cm = h["confusion_matrix"]
        ax.imshow(cm, cmap="Blues")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=[NEG_LABEL, POS_LABEL],
               yticklabels=[NEG_LABEL, POS_LABEL], xlabel="Predicted", ylabel="Actual",
               title="Confusion matrix")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot(h["roc_fpr"], h["roc_tpr"], color="#E15759", label=f"AUC = {h['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Most important features")
    imp = pd.DataFrame(info["importance"]).set_index("feature")["importance"]
    st.bar_chart(imp.rename("importance (drop in ROC-AUC when shuffled)"))
    st.caption("Permutation importance on the hold-out set: how much the model gets worse when a "
               "feature's values are shuffled. Related features (e.g. G2 and grade_avg) share importance.")

# ============================= ABOUT ======================================
with tab_about:
    st.markdown(f"""
### How it works
1. **Data** – UCI *Student Performance* dataset (Mathematics course, {len(raw)} students, 30 input
   attributes) is bundled inside the project.
2. **Target** – final grade `G3` >= 10 is **PASS**, otherwise **FAIL**. `G3` is never used as an input.
3. **Features** – raw attributes plus engineered ones: `parent_edu`, `alcohol_total`, `has_failures`,
   `grade_avg`, `grade_trend`.
4. **Model selection (AutoML-style)** – logistic regression, random forest, extra trees, gradient
   boosting, calibrated SVM and a soft-voting ensemble are compared with repeated cross-validation
   against an always-PASS baseline. The best model is refitted on all students.
5. **Two modes** – *with grades* (G1, G2) and *early warning* (without them).

### Limitations
- Only {len(raw)} students from two Portuguese schools; results may not transfer elsewhere.
- Early-warning mode is only moderately better than guessing. Use it to prioritise attention, not to decide.
- Sensitive attributes (sex, age, home area, family background) are in the data and may encode bias.
- The what-if table shows learned associations, not proven causes.

### Retraining (optional)
The project already includes trained models. To retrain: `python train.py`.
(Trained with scikit-learn {meta['sklearn_version']}; if your version differs, the app retrains
automatically on first start.)
""")
