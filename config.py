"""Paths, constants and the description of every input feature."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "student-mat.csv"
MODEL_DIR = BASE_DIR / "models"
METRICS_FILE = MODEL_DIR / "metrics.json"

TARGET = "performance"
PASS_MARK = 10          # G3 >= 10 -> PASS
POS_LABEL = "PASS"
NEG_LABEL = "FAIL"
RANDOM_STATE = 42
TEST_SIZE = 0.20

YES_NO = ["yes", "no"]
JOBS = ["teacher", "health", "services", "at_home", "other"]

EDU_LABELS = {0: "0 - None", 1: "1 - Primary (4th grade)", 2: "2 - 5th to 9th grade",
              3: "3 - Secondary", 4: "4 - Higher education"}
STUDY_LABELS = {1: "1 - under 2 h/week", 2: "2 - 2 to 5 h/week",
                3: "3 - 5 to 10 h/week", 4: "4 - over 10 h/week"}
TRAVEL_LABELS = {1: "1 - under 15 min", 2: "2 - 15 to 30 min",
                 3: "3 - 30 min to 1 h", 4: "4 - over 1 h"}
SCALE_5 = {1: "1 - very low", 2: "2", 3: "3", 4: "4", 5: "5 - very high"}

# Describes every raw input column (used to build the web form, validate
# uploaded CSV files and create the sample template).
FEATURES = [
    # ---------- Background ----------
    dict(name="school", label="School", type="select", options=["GP", "MS"], default="GP",
         group="Background", help="GP = Gabriel Pereira, MS = Mousinho da Silveira"),
    dict(name="sex", label="Sex", type="select", options=["F", "M"], default="F", group="Background"),
    dict(name="age", label="Age", type="slider", min=15, max=22, default=17, group="Background"),
    dict(name="address", label="Home area", type="select", options=["U", "R"], default="U",
         group="Background", help="U = urban, R = rural"),
    dict(name="traveltime", label="Home-to-school travel time", type="slider", min=1, max=4,
         default=1, labels=TRAVEL_LABELS, group="Background"),
    # ---------- Family ----------
    dict(name="famsize", label="Family size", type="select", options=["LE3", "GT3"], default="GT3",
         group="Family", help="LE3 = 3 or fewer members, GT3 = more than 3"),
    dict(name="Pstatus", label="Parents live", type="select", options=["T", "A"], default="T",
         group="Family", help="T = together, A = apart"),
    dict(name="Medu", label="Mother's education", type="slider", min=0, max=4, default=2,
         labels=EDU_LABELS, group="Family"),
    dict(name="Fedu", label="Father's education", type="slider", min=0, max=4, default=2,
         labels=EDU_LABELS, group="Family"),
    dict(name="Mjob", label="Mother's job", type="select", options=JOBS, default="other", group="Family"),
    dict(name="Fjob", label="Father's job", type="select", options=JOBS, default="other", group="Family"),
    dict(name="guardian", label="Guardian", type="select", options=["mother", "father", "other"],
         default="mother", group="Family"),
    dict(name="famrel", label="Family relationship quality", type="slider", min=1, max=5, default=4,
         labels=SCALE_5, group="Family"),
    # ---------- School & study ----------
    dict(name="reason", label="Reason for choosing school", type="select",
         options=["home", "reputation", "course", "other"], default="course", group="School & study"),
    dict(name="studytime", label="Weekly study time", type="slider", min=1, max=4, default=2,
         labels=STUDY_LABELS, group="School & study"),
    dict(name="failures", label="Past class failures", type="slider", min=0, max=3, default=0,
         group="School & study", help="Number of past class failures (3 means 3 or more)"),
    dict(name="schoolsup", label="Extra school support", type="select", options=YES_NO, default="no",
         group="School & study"),
    dict(name="famsup", label="Family educational support", type="select", options=YES_NO,
         default="yes", group="School & study"),
    dict(name="paid", label="Paid extra classes", type="select", options=YES_NO, default="no",
         group="School & study"),
    dict(name="higher", label="Wants higher education", type="select", options=YES_NO,
         default="yes", group="School & study"),
    dict(name="absences", label="Absences", type="slider", min=0, max=93, default=4,
         group="School & study"),
    # ---------- Lifestyle ----------
    dict(name="activities", label="Extra-curricular activities", type="select", options=YES_NO,
         default="no", group="Lifestyle"),
    dict(name="nursery", label="Attended nursery school", type="select", options=YES_NO,
         default="yes", group="Lifestyle"),
    dict(name="internet", label="Internet at home", type="select", options=YES_NO, default="yes",
         group="Lifestyle"),
    dict(name="romantic", label="In a relationship", type="select", options=YES_NO, default="no",
         group="Lifestyle"),
    dict(name="freetime", label="Free time after school", type="slider", min=1, max=5, default=3,
         labels=SCALE_5, group="Lifestyle"),
    dict(name="goout", label="Going out with friends", type="slider", min=1, max=5, default=3,
         labels=SCALE_5, group="Lifestyle"),
    dict(name="Dalc", label="Workday alcohol use", type="slider", min=1, max=5, default=1,
         labels=SCALE_5, group="Lifestyle"),
    dict(name="Walc", label="Weekend alcohol use", type="slider", min=1, max=5, default=1,
         labels=SCALE_5, group="Lifestyle"),
    dict(name="health", label="Current health", type="slider", min=1, max=5, default=3,
         labels=SCALE_5, group="Lifestyle"),
    # ---------- Previous grades ----------
    dict(name="G1", label="First-period grade (G1)", type="slider", min=0, max=20, default=11,
         group="Previous grades"),
    dict(name="G2", label="Second-period grade (G2)", type="slider", min=0, max=20, default=11,
         group="Previous grades"),
]

GRADE_COLUMNS = ["G1", "G2"]
RAW_FEATURE_NAMES = [f["name"] for f in FEATURES]
FEATURE_BY_NAME = {f["name"]: f for f in FEATURES}
GROUP_ORDER = ["Background", "Family", "School & study", "Lifestyle", "Previous grades"]
