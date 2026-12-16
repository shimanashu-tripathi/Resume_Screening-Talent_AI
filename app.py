"""
RESUME AI  -  Advanced AI Resume Screening & Job Role Recommendation System
---------------------------------------------------------------------------
Features
  1. Resume parsing (PDF / DOCX / TXT) + contact, education, experience extraction
  2. Job role recommendation  (hybrid: weighted skills + TF-IDF similarity + experience)
  3. Explainable AI           (per-skill point contributions, TF-IDF keyword evidence)
  4. Skill Gap Analyzer       (missing skills, priority, radar chart, learning roadmap)
  5. ATS resume quality score (sections, action verbs, metrics, length, contact info)
  6. Recruiter mode           (rank many resumes against a Job Description)
  7. Resume vs Job Description match + CSV report downloads
  8. Desktop launcher window  (run `python app.py` -> window opens -> web app starts)

Run:   pip install -r requirements.txt
       python app.py
"""
import io
import json
import os
import re
import subprocess
import sys
import time
import uuid
import webbrowser
from collections import OrderedDict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Works on old and new Streamlit: newer releases use width="stretch", older ones use_container_width
try:
    _V = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
except Exception:
    _V = (1, 66)
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

# --------------------------------------------------------------------------
# KNOWLEDGE BASE
# --------------------------------------------------------------------------
SKILL_DB = OrderedDict({
    "Programming": ["python", "java", "c++", "c#", "c programming", "javascript", "typescript", "go", "rust",
                    "kotlin", "swift", "r programming", "scala", "php", "sql", "bash", "matlab"],
    "Web": ["html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask",
            "fastapi", "spring boot", "rest api", "graphql", "tailwind", "bootstrap", "next.js"],
    "Data & ML": ["machine learning", "deep learning", "nlp", "computer vision", "pandas", "numpy",
                  "scikit-learn", "tensorflow", "pytorch", "keras", "statistics", "data analysis",
                  "data visualization", "feature engineering", "xgboost", "opencv", "llm",
                  "time series", "a/b testing", "excel", "tableau", "power bi", "spark", "hadoop",
                  "etl", "airflow"],
    "Databases": ["mysql", "postgresql", "mongodb", "redis", "sqlite", "oracle", "elasticsearch",
                  "data warehousing", "nosql"],
    "Cloud & DevOps": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins",
                       "ci/cd", "git", "github actions", "linux", "ansible", "prometheus",
                       "grafana", "microservices"],
    "Security": ["cybersecurity", "penetration testing", "network security", "siem", "owasp",
                 "cryptography", "firewall", "incident response", "vulnerability assessment"],
    "Mobile & Design": ["android", "ios", "flutter", "react native", "figma", "ui design",
                        "ux research", "wireframing", "prototyping", "adobe xd"],
    "Testing": ["selenium", "pytest", "junit", "test automation", "cypress", "postman",
                "manual testing", "jmeter"],
    "Soft Skills": ["communication", "leadership", "teamwork", "problem solving",
                    "project management", "agile", "scrum", "critical thinking", "time management"],
})
SKILL_TO_CAT = {s: c for c, lst in SKILL_DB.items() for s in lst}
SYNONYMS = {"js": "javascript", "ts": "typescript", "reactjs": "react", "react.js": "react",
            "nodejs": "node.js", "node": "node.js", "ml": "machine learning",
            "dl": "deep learning", "sklearn": "scikit-learn", "postgres": "postgresql",
            "k8s": "kubernetes", "golang": "go", "natural language processing": "nlp",
            "large language model": "llm", "large language models": "llm",
            "powerbi": "power bi", "cicd": "ci/cd", "restful": "rest api",
            "unit testing": "test automation", "scikit learn": "scikit-learn"}

ROLES = {
    "Data Scientist": {"min_years": 1, "desc": "build statistical and machine learning models, analyse large datasets, feature engineering, experimentation and communicate insights",
        "skills": {"python": 5, "machine learning": 5, "statistics": 4, "pandas": 4, "numpy": 3, "scikit-learn": 4, "sql": 3, "data visualization": 3, "deep learning": 2, "feature engineering": 3, "communication": 2}},
    "Machine Learning Engineer": {"min_years": 2, "desc": "deploy, optimise and monitor machine learning models in production pipelines",
        "skills": {"python": 5, "machine learning": 5, "deep learning": 4, "pytorch": 4, "tensorflow": 3, "docker": 3, "aws": 3, "git": 2, "sql": 2, "ci/cd": 2, "kubernetes": 2}},
    "Data Analyst": {"min_years": 0, "desc": "analyse business data, build dashboards and reports, answer questions with SQL and visualisation",
        "skills": {"sql": 5, "excel": 4, "data analysis": 5, "tableau": 3, "power bi": 3, "python": 3, "statistics": 3, "data visualization": 4, "communication": 2}},
    "Data Engineer": {"min_years": 2, "desc": "design data pipelines, warehouses and ETL workflows at scale",
        "skills": {"python": 4, "sql": 5, "etl": 4, "spark": 4, "airflow": 3, "data warehousing": 4, "aws": 3, "hadoop": 2, "docker": 2, "postgresql": 2}},
    "NLP / LLM Engineer": {"min_years": 1, "desc": "build language models, text classification, chatbots and retrieval systems",
        "skills": {"python": 5, "nlp": 5, "llm": 4, "pytorch": 4, "deep learning": 4, "machine learning": 3, "git": 2, "fastapi": 2, "docker": 2}},
    "Backend Developer": {"min_years": 1, "desc": "design server side applications, REST APIs, databases and scalable services",
        "skills": {"python": 4, "java": 3, "node.js": 3, "rest api": 5, "sql": 4, "postgresql": 3, "django": 3, "flask": 3, "docker": 3, "git": 3, "microservices": 2, "redis": 2}},
    "Frontend Developer": {"min_years": 0, "desc": "build responsive interactive user interfaces for web applications",
        "skills": {"html": 5, "css": 5, "javascript": 5, "react": 4, "typescript": 3, "tailwind": 2, "bootstrap": 2, "git": 2, "figma": 2, "rest api": 2}},
    "Full Stack Developer": {"min_years": 1, "desc": "develop end to end web applications covering frontend, backend and databases",
        "skills": {"javascript": 5, "react": 4, "node.js": 4, "html": 3, "css": 3, "sql": 3, "mongodb": 3, "rest api": 4, "git": 3, "docker": 2, "typescript": 2}},
    "DevOps Engineer": {"min_years": 2, "desc": "automate build, deployment and infrastructure with CI/CD and containers",
        "skills": {"linux": 5, "docker": 5, "kubernetes": 4, "ci/cd": 5, "jenkins": 3, "terraform": 4, "aws": 4, "git": 3, "bash": 3, "ansible": 3, "prometheus": 2, "grafana": 2}},
    "Cloud Engineer": {"min_years": 1, "desc": "design, migrate and operate secure scalable cloud infrastructure",
        "skills": {"aws": 5, "azure": 3, "gcp": 3, "terraform": 4, "docker": 3, "linux": 3, "kubernetes": 3, "network security": 2, "python": 2, "ci/cd": 2}},
    "Cybersecurity Analyst": {"min_years": 1, "desc": "monitor threats, assess vulnerabilities and respond to security incidents",
        "skills": {"cybersecurity": 5, "network security": 4, "siem": 4, "penetration testing": 3, "owasp": 3, "incident response": 4, "vulnerability assessment": 4, "linux": 3, "cryptography": 2, "firewall": 3, "python": 2}},
    "Mobile App Developer": {"min_years": 1, "desc": "create native and cross platform mobile applications",
        "skills": {"flutter": 4, "kotlin": 4, "android": 4, "swift": 3, "ios": 3, "react native": 3, "rest api": 3, "git": 2, "firebase": 1, "ui design": 2}},
    "UI/UX Designer": {"min_years": 0, "desc": "research users, create wireframes and prototypes, craft intuitive visual interfaces",
        "skills": {"figma": 5, "ui design": 5, "ux research": 4, "wireframing": 4, "prototyping": 4, "adobe xd": 2, "html": 1, "css": 1, "communication": 3, "critical thinking": 2}},
    "QA Automation Engineer": {"min_years": 1, "desc": "design automated test suites, ensure software quality and reliability",
        "skills": {"test automation": 5, "selenium": 4, "pytest": 3, "python": 3, "java": 2, "postman": 3, "jmeter": 2, "ci/cd": 3, "git": 2, "cypress": 2, "agile": 2}},
}

ACTION_VERBS = {"developed", "built", "designed", "implemented", "led", "created", "optimized",
                "optimised", "automated", "improved", "deployed", "managed", "analyzed",
                "analysed", "engineered", "architected", "reduced", "increased", "launched",
                "delivered", "collaborated", "mentored", "migrated", "integrated", "trained"}
SECTIONS = {"Summary": r"\b(summary|objective|profile|about me)\b",
            "Skills": r"\bskills?\b", "Experience": r"\b(experience|employment|internship)\b",
            "Education": r"\b(education|academic|qualification)\b",
            "Projects": r"\bprojects?\b", "Certifications": r"\b(certifications?|courses?|achievements?)\b"}

SAMPLE_RESUME = """Aarav Sharma
aarav.sharma@email.com | +91 98765 43210 | linkedin.com/in/aarav

SUMMARY
B.E. Computer Science student with 1 year of internship experience in data science and web development.

SKILLS
Python, SQL, Pandas, NumPy, scikit-learn, Machine Learning, Data Visualization, Flask, HTML, CSS, JavaScript, Git, Docker, Communication, Teamwork

EXPERIENCE
Data Science Intern, Techwave (2024 - 2025)
- Built a churn prediction model using scikit-learn that improved recall by 18%
- Automated reporting with Python and SQL, reducing manual work by 6 hours per week
- Developed a Flask REST API to serve the model to 3 internal teams

PROJECTS
Resume classifier using NLP and TF-IDF, sentiment analysis dashboard with Streamlit

EDUCATION
B.E. Computer Science and Engineering, 2021 - 2025, CGPA 8.4
CERTIFICATIONS
Machine Learning Specialization, SQL for Data Science
"""

JOBS_FILE, APPS_FILE = "jobs.json", "applications.json"
EDU_LEVELS = ["Any", "Diploma", "Bachelor's", "Master's", "PhD"]
EDU_RANK = {"Any": 0, "Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}
DEG_RANK = {"DIPLOMA": 1, "BE": 2, "BTECH": 2, "BCA": 2, "BSC": 2,
            "ME": 3, "MTECH": 3, "MCA": 3, "MSC": 3, "MBA": 3, "PHD": 4}
DEMO_JOBS = [
    {"company": "NovaTech Solutions", "title": "Python Backend Developer", "location": "Bangalore", "job_type": "Full-time",
     "salary": "6-10 LPA", "min_years": 1, "education": "Bachelor's",
     "description": "Build REST APIs and microservices with Python, Flask or Django, SQL databases and Docker.",
     "required": ["python", "flask", "sql", "rest api", "git"], "preferred": ["docker", "postgresql", "microservices"]},
    {"company": "DataSphere Analytics", "title": "Data Scientist", "location": "Remote", "job_type": "Full-time",
     "salary": "8-14 LPA", "min_years": 1, "education": "Bachelor's",
     "description": "Develop machine learning models, run experiments and present insights with data visualization.",
     "required": ["python", "machine learning", "pandas", "scikit-learn", "statistics"], "preferred": ["sql", "deep learning", "tableau"]},
    {"company": "CloudNest", "title": "DevOps Engineer", "location": "Hyderabad", "job_type": "Full-time",
     "salary": "9-15 LPA", "min_years": 2, "education": "Bachelor's",
     "description": "Automate CI/CD pipelines, manage containers and cloud infrastructure on AWS.",
     "required": ["docker", "kubernetes", "ci/cd", "linux", "aws"], "preferred": ["terraform", "jenkins", "bash"]},
]

RESOURCE_HINT = {
    "Programming": "Practice on LeetCode / HackerRank and build 2 small projects.",
    "Web": "Follow the official docs, then clone a real website as a project.",
    "Data & ML": "Take a Kaggle course, then finish one end-to-end Kaggle project.",
    "Databases": "Practise queries on a sample database and design a schema for a project.",
    "Cloud & DevOps": "Use free-tier cloud labs and containerise one of your projects.",
    "Security": "Try TryHackMe / HackTheBox beginner paths and read the OWASP Top 10.",
    "Mobile & Design": "Rebuild one popular app screen from scratch as a portfolio piece.",
    "Testing": "Automate tests for an open-source or personal project.",
    "Soft Skills": "Add concrete examples to your resume: team size, ownership, outcomes.",
}

# --------------------------------------------------------------------------
# PARSING & NLP
# --------------------------------------------------------------------------
def read_file(uploaded) -> str:
    name = uploaded.name.lower()
    data = uploaded.read()
    try:
        if name.endswith(".pdf"):
            try:
                from pypdf import PdfReader
            except ImportError:
                from PyPDF2 import PdfReader
            return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        if name.endswith(".docx"):
            import docx
            return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
        return data.decode("utf-8", errors="ignore")
    except Exception as e:  # noqa
        st.warning(f"Could not read {uploaded.name}: {e}")
        return ""


def _pat(skill: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9+#.])" + re.escape(skill) + r"(?![A-Za-z0-9+#])", re.I)


_PATTERNS = {s: _pat(s) for s in SKILL_TO_CAT}
_SYN_PATTERNS = {a: (_pat(a), t) for a, t in SYNONYMS.items()}


def extract_skills(text: str, extra=()) -> list:
    found = {s for s, p in _PATTERNS.items() if p.search(text)}
    for s in extra:  # custom skills typed by companies
        s = s.lower().strip()
        if s and s not in _PATTERNS and _pat(s).search(text):
            found.add(s)
    for _, (p, target) in _SYN_PATTERNS.items():
        if p.search(text):
            found.add(target)
    return sorted(found)


def extract_info(text: str) -> dict:
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = next((m for m in re.finditer(r"\+?\d[\d\s-]{8,16}\d", text)
                  if 10 <= len(re.sub(r"\D", "", m.group(0))) <= 13
                  and not re.fullmatch(r"\s*(19|20)\d{2}\s*-\s*(19|20)\d{2}\s*", m.group(0))), None)
    years = [int(x) for x in re.findall(r"(\d{1,2})\+?\s*(?:years?|yrs?)", text, re.I)]
    exp = max(years) if years else 0
    if not exp:
        spans = re.findall(r"(20\d{2}|19\d{2})\s*[-–to]+\s*(20\d{2}|present|current)", text, re.I)
        total = 0
        for a, b in spans:
            b = 2026 if b.lower() in ("present", "current") else int(b)
            if 0 < b - int(a) <= 10:
                total += b - int(a)
        exp = min(total, 15) if "intern" not in text.lower() or total > 4 else min(total, 2)
    degrees = re.findall(r"\b(ph\.?d|m\.?tech|m\.?e|mba|mca|msc|m\.?sc|b\.?tech|b\.?e|bca|bsc|b\.?sc|diploma)\b", text, re.I)
    return {"email": email.group(0) if email else "Not found",
            "phone": phone.group(0).strip() if phone else "Not found",
            "experience_years": exp,
            "education": sorted({d.upper().replace(".", "") for d in degrees}) or ["Not detected"],
            "words": len(text.split())}


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9+#./ ]", " ", text.lower()))


# --------------------------------------------------------------------------
# RECOMMENDER + EXPLAINABLE AI
# --------------------------------------------------------------------------
def score_roles(resume_text: str, skills: list, exp_years: float):
    role_docs = {r: v["desc"] + " " + " ".join(v["skills"]) for r, v in ROLES.items()}
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    mat = vec.fit_transform(list(role_docs.values()) + [clean(resume_text)])
    sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
    terms = np.array(vec.get_feature_names_out())
    results = []
    for i, (role, meta) in enumerate(ROLES.items()):
        total_w = sum(meta["skills"].values())
        matched = {s: w for s, w in meta["skills"].items() if s in skills}
        skill_pts = 60 * sum(matched.values()) / total_w
        text_pts = 25 * min(1.0, sims[i] * 2.5)
        exp_pts = 15 * min(1.0, (exp_years + 0.5) / (meta["min_years"] + 0.5)) if meta["min_years"] else 15
        contrib = (mat[-1].multiply(mat[i])).toarray().ravel()
        top = np.argsort(contrib)[::-1][:6]
        evidence = [(terms[j], round(float(contrib[j]) * 100, 1)) for j in top if contrib[j] > 0]
        results.append({
            "role": role, "score": round(skill_pts + text_pts + exp_pts, 1),
            "skill_pts": round(skill_pts, 1), "text_pts": round(text_pts, 1), "exp_pts": round(exp_pts, 1),
            "matched": matched, "missing": {s: w for s, w in meta["skills"].items() if s not in skills},
            "total_w": total_w, "evidence": evidence, "min_years": meta["min_years"]})
    return sorted(results, key=lambda r: r["score"], reverse=True)


def skill_gap_plan(missing: dict) -> pd.DataFrame:
    rows = []
    for skill, w in sorted(missing.items(), key=lambda x: -x[1]):
        priority = "High" if w >= 4 else "Medium" if w == 3 else "Low"
        weeks = {"High": 4, "Medium": 3, "Low": 2}[priority]
        cat = SKILL_TO_CAT.get(skill, "Programming")
        rows.append({"Skill": skill.title(), "Category": cat, "Priority": priority,
                     "Importance": w, "Est. weeks": weeks, "How to learn": RESOURCE_HINT[cat]})
    return pd.DataFrame(rows)


def ats_report(text: str, skills: list, info: dict) -> dict:
    low = text.lower()
    present = {k: bool(re.search(p, low)) for k, p in SECTIONS.items()}
    verbs = sum(1 for w in re.findall(r"[a-z]+", low) if w in ACTION_VERBS)
    metrics = len(re.findall(r"\d+\s*%|\$\s*\d+|\b\d+\s*(?:x|users|clients|hours|projects|teams?)\b", low))
    pts = {"Sections": 30 * sum(present.values()) / len(present),
           "Skills coverage": min(20, len(skills) * 1.4),
           "Action verbs": min(15, verbs * 2.5),
           "Quantified impact": min(15, metrics * 5),
           "Contact info": (5 if info["email"] != "Not found" else 0) + (5 if info["phone"] != "Not found" else 0),
           "Length": 10 if 250 <= info["words"] <= 900 else 5 if info["words"] > 120 else 0}
    tips = []
    for k, ok in present.items():
        if not ok:
            tips.append(f"Add a **{k}** section.")
    if verbs < 4:
        tips.append("Start bullet points with strong action verbs (built, automated, optimised).")
    if metrics < 2:
        tips.append("Quantify your impact with numbers, e.g. 'reduced load time by 30%'.")
    if info["words"] < 250:
        tips.append("Resume looks short. Add projects, internships or achievements.")
    if info["words"] > 900:
        tips.append("Resume is long. Keep it to 1 to 2 pages.")
    return {"score": round(sum(pts.values())), "parts": pts, "sections": present, "tips": tips}


# --------------------------------------------------------------------------
# CHARTS
# --------------------------------------------------------------------------
THEME = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8E8F5"))


def gauge(value, title):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#7C5CFF"},
               "steps": [{"range": [0, 40], "color": "#3b1d2e"}, {"range": [40, 70], "color": "#3b3a1d"},
                         {"range": [70, 100], "color": "#1d3b2c"}]}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10), **THEME)
    return fig


def radar(skills, role_skills):
    cats = [c for c in SKILL_DB if any(SKILL_TO_CAT.get(s) == c for s in role_skills)]
    need, have = [], []
    for c in cats:
        rs = {s: w for s, w in role_skills.items() if SKILL_TO_CAT.get(s) == c}
        need.append(100)
        have.append(100 * sum(w for s, w in rs.items() if s in skills) / sum(rs.values()))
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=need + need[:1], theta=cats + cats[:1], name="Required",
                                  line=dict(color="#FF5C8A", dash="dash")))
    fig.add_trace(go.Scatterpolar(r=have + have[:1], theta=cats + cats[:1], name="You", fill="toself",
                                  line=dict(color="#7C5CFF")))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], showticklabels=False)),
                      height=380, margin=dict(l=40, r=40, t=30, b=30), **THEME)
    return fig


def hbar(x, y, color, title, height=380):
    fig = go.Figure(go.Bar(x=x, y=y, orientation="h", marker_color=color,
                           text=[f"{v:.1f}" for v in x], textposition="outside"))
    fig.update_layout(title=title, height=height, yaxis=dict(autorange="reversed"),
                      margin=dict(l=10, r=40, t=50, b=10), **THEME)
    return fig


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
CSS = """
<style>
.stApp{background:radial-gradient(circle at 15% 10%,#1b1740 0%,#0d0b1f 45%,#08070f 100%);}
.hero{padding:34px 30px;border-radius:22px;margin-bottom:18px;
 background:linear-gradient(135deg,#7C5CFF 0%,#FF5C8A 60%,#FFB86B 100%);color:white;
 box-shadow:0 12px 40px rgba(124,92,255,.35);}
.hero h1{margin:0;font-size:2.3rem;font-weight:800;}
.hero p{margin:6px 0 0;opacity:.92;font-size:1.05rem;}
.card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);
 border-radius:16px;padding:16px 18px;backdrop-filter:blur(8px);margin-bottom:10px;}
.chip{display:inline-block;padding:4px 11px;margin:3px;border-radius:999px;font-size:.82rem;font-weight:600;}
.ok{background:rgba(46,204,113,.18);color:#58e39a;border:1px solid #2ecc7155;}
.bad{background:rgba(255,92,138,.16);color:#ff8fae;border:1px solid #ff5c8a55;}
.neu{background:rgba(124,92,255,.2);color:#b9a8ff;border:1px solid #7c5cff66;}
.big{font-size:2rem;font-weight:800;}
[data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stSidebarCollapsedControl"]{display:none;}
.brand{font-size:1.5rem;font-weight:800;background:linear-gradient(90deg,#b9a8ff,#ff8fae);
 -webkit-background-clip:text;-webkit-text-fill-color:transparent;padding-top:6px;}
div[role="radiogroup"]{gap:8px;flex-wrap:wrap;}
div[role="radiogroup"] label{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);
 padding:7px 16px;border-radius:999px;cursor:pointer;transition:.2s;}
div[role="radiogroup"] label:hover{border-color:#7c5cff;}
div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#7C5CFF,#FF5C8A);border-color:transparent;}
div[role="radiogroup"] label > div:first-child{display:none;}
.feat{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:18px;
 padding:22px;height:100%;min-height:170px;transition:.25s;}
.feat:hover{transform:translateY(-4px);border-color:#7c5cff;box-shadow:0 10px 30px rgba(124,92,255,.25);}
.feat h3{margin:8px 0 6px;font-size:1.1rem;}
.feat p{margin:0;opacity:.8;font-size:.92rem;}
.stat{text-align:center;padding:14px;border-radius:16px;background:rgba(255,255,255,.05);
 border:1px solid rgba(255,255,255,.1);}
.stat b{font-size:2rem;background:linear-gradient(90deg,#b9a8ff,#ff8fae);
 -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.step{padding:16px;border-left:3px solid #7C5CFF;background:rgba(255,255,255,.04);border-radius:0 14px 14px 0;}
div[data-testid="stMetric"]{background:rgba(255,255,255,.05);border-radius:14px;padding:10px 14px;
 border:1px solid rgba(255,255,255,.08);}
</style>
"""


def chips(items, cls):
    return "".join(f"<span class='chip {cls}'>{i}</span>" for i in items) or "<i>None</i>"


def analyse(text):
    skills = extract_skills(text)
    info = extract_info(text)
    return skills, info, score_roles(text, skills, info["experience_years"]), ats_report(text, skills, info)


def page_analyzer():
    c1, c2 = st.columns([2, 1])
    with c1:
        up = st.file_uploader("Upload resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
    with c2:
        st.write("")
        st.write("")
        st.button("Try a sample resume", **STRETCH,
                  on_click=lambda: st.session_state.update(resume_input=SAMPLE_RESUME))
    st.session_state.setdefault("resume_input", "")
    pasted = st.text_area("...or paste resume text", key="resume_input", height=140)
    text = read_file(up) if up else pasted
    if not text.strip():
        st.info("Upload or paste a resume to begin.")
        return
    st.session_state["resume"] = text

    with st.spinner("Analysing your resume with AI..."):
        skills, info, results, ats = analyse(text)
    best = results[0]

    m = st.columns(4)
    m[0].metric("Best role", best["role"])
    m[1].metric("Match score", f"{best['score']}%")
    m[2].metric("ATS score", f"{ats['score']}/100")
    m[3].metric("Skills found", len(skills))

    t1, t2, t3, t4, t5 = st.tabs(["Role recommendations", "Explainable AI", "Skill gap analyzer",
                                  "ATS & resume quality", "Extracted profile"])
    with t1:
        top = results[:8]
        st.plotly_chart(hbar([r["score"] for r in top], [r["role"] for r in top], "#7C5CFF",
                             "Top job role matches (score out of 100)"), **STRETCH)
        for r in results[:3]:
            st.markdown(f"<div class='card'><b>{r['role']}</b> &nbsp; <span class='big'>{r['score']}%</span>"
                        f"<br>{chips(r['matched'], 'ok')}</div>", unsafe_allow_html=True)
        df = pd.DataFrame([{k: r[k] for k in ("role", "score", "skill_pts", "text_pts", "exp_pts")} for r in results])
        st.download_button("Download full ranking (CSV)", df.to_csv(index=False), "role_ranking.csv")

    with t2:
        role = st.selectbox("Explain the score for:", [r["role"] for r in results], key="xai_role")
        r = next(x for x in results if x["role"] == role)
        st.caption("Every point of the score is traceable. Score = skills (60) + text similarity (25) + experience (15).")
        a, b = st.columns(2)
        fig = go.Figure(go.Bar(x=["Skills match", "Text similarity (TF-IDF)", "Experience fit"],
                               y=[r["skill_pts"], r["text_pts"], r["exp_pts"]],
                               marker_color=["#7C5CFF", "#FF5C8A", "#FFB86B"],
                               text=[r["skill_pts"], r["text_pts"], r["exp_pts"]], textposition="outside"))
        fig.update_layout(title="Score breakdown (points)", height=340, **THEME)
        a.plotly_chart(fig, **STRETCH)
        b.plotly_chart(gauge(r["score"], "Final match"), **STRETCH)
        contrib = {s: round(60 * w / r["total_w"], 1) for s, w in r["matched"].items()}
        lost = {s: -round(60 * w / r["total_w"], 1) for s, w in r["missing"].items()}
        allc = {**contrib, **lost}
        if allc:
            order = sorted(allc, key=lambda k: allc[k], reverse=True)
            fig2 = go.Figure(go.Bar(x=[allc[k] for k in order], y=[k.title() for k in order], orientation="h",
                                    marker_color=["#2ecc71" if allc[k] > 0 else "#ff5c8a" for k in order]))
            fig2.update_layout(title="Why this score? Points gained (green) vs points lost (red)",
                               height=max(300, 28 * len(order)), yaxis=dict(autorange="reversed"), **THEME)
            st.plotly_chart(fig2, **STRETCH)
        st.markdown("**Resume keywords that drove text similarity**")
        st.markdown(chips([f"{t} ({v})" for t, v in r["evidence"]], "neu"), unsafe_allow_html=True)
        exp_msg = ("meets" if info["experience_years"] >= r["min_years"] else "is below")
        st.success(f"Explanation: you matched **{len(r['matched'])}** of **{len(r['matched']) + len(r['missing'])}** "
                   f"key skills for {role}. Your detected experience ({info['experience_years']} yr) "
                   f"{exp_msg} the typical {r['min_years']} yr requirement.")

    with t3:
        role = st.selectbox("Target role:", [r["role"] for r in results], key="gap_role")
        r = next(x for x in results if x["role"] == role)
        a, b = st.columns([1, 1])
        a.plotly_chart(radar(skills, ROLES[role]["skills"]), **STRETCH)
        with b:
            st.markdown("**Skills you have**")
            st.markdown(chips(r["matched"], "ok"), unsafe_allow_html=True)
            st.markdown("**Skills to learn**")
            st.markdown(chips(r["missing"], "bad"), unsafe_allow_html=True)
            cov = 100 * len(r["matched"]) / max(1, len(ROLES[role]["skills"]))
            st.progress(int(cov), text=f"Skill coverage: {cov:.0f}%")
        plan = skill_gap_plan(r["missing"])
        if plan.empty:
            st.balloons()
            st.success("No gaps. You cover every key skill for this role!")
        else:
            st.markdown("### Personalised learning roadmap")
            st.dataframe(plan, **STRETCH, hide_index=True)
            st.info(f"Estimated time to close all gaps: about **{plan['Est. weeks'].sum()} weeks** "
                    f"(about {plan['Est. weeks'].sum() / 4.3:.1f} months) at a steady pace.")
            st.download_button("Download roadmap (CSV)", plan.to_csv(index=False), "skill_gap_roadmap.csv")

    with t4:
        a, b = st.columns([1, 1])
        a.plotly_chart(gauge(ats["score"], "ATS readiness"), **STRETCH)
        b.plotly_chart(hbar(list(ats["parts"].values()), list(ats["parts"].keys()), "#FFB86B",
                            "Score parts", 300), **STRETCH)
        st.markdown("**Sections detected**")
        st.markdown(chips([k for k, v in ats["sections"].items() if v], "ok") +
                    chips([k for k, v in ats["sections"].items() if not v], "bad"), unsafe_allow_html=True)
        st.markdown("### Improvement tips")
        for tip in ats["tips"] or ["Great structure! Your resume is in good shape."]:
            st.markdown(f"- {tip}")

    with t5:
        c = st.columns(3)
        c[0].markdown(f"<div class='card'><b>Email</b><br>{info['email']}</div>", unsafe_allow_html=True)
        c[1].markdown(f"<div class='card'><b>Phone</b><br>{info['phone']}</div>", unsafe_allow_html=True)
        c[2].markdown(f"<div class='card'><b>Experience</b><br>{info['experience_years']} years</div>",
                      unsafe_allow_html=True)
        st.markdown(f"**Education:** {', '.join(info['education'])} &nbsp; | &nbsp; **Words:** {info['words']}")
        for cat in SKILL_DB:
            found = [s for s in skills if SKILL_TO_CAT.get(s) == cat]
            if found:
                st.markdown(f"**{cat}**")
                st.markdown(chips(found, "neu"), unsafe_allow_html=True)


def page_recruiter():
    st.markdown("Rank multiple candidates against a job description.")
    jd = st.text_area("Paste Job Description", height=160,
                      placeholder="e.g. We need a Python developer with Flask, SQL, Docker and REST API experience...")
    files = st.file_uploader("Upload candidate resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    min_score = st.slider("Shortlist threshold (%)", 0, 100, 60)
    if not (jd.strip() and files):
        st.info("Add a job description and at least one resume.")
        return
    jd_skills = extract_skills(jd)
    if not jd_skills:
        st.warning("No known skills detected in the job description.")
        return
    rows, texts = [], []
    for f in files:
        t = read_file(f)
        texts.append(clean(t))
        sk = extract_skills(t)
        info = extract_info(t)
        rows.append({"Candidate": f.name, "skills": sk, "exp": info["experience_years"],
                     "Email": info["email"]})
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    mat = vec.fit_transform([clean(jd)] + texts)
    sims = cosine_similarity(mat[0], mat[1:]).ravel()
    out = []
    for r, s in zip(rows, sims):
        matched = [x for x in jd_skills if x in r["skills"]]
        skill_pct = 100 * len(matched) / len(jd_skills)
        final = round(0.7 * skill_pct + 0.3 * min(100, s * 250), 1)
        out.append({"Candidate": r["Candidate"], "Score %": final, "Skill match %": round(skill_pct, 1),
                    "Text similarity %": round(min(100, s * 250), 1), "Experience (yr)": r["exp"],
                    "Matched skills": ", ".join(matched), "Missing skills": ", ".join(x for x in jd_skills if x not in matched),
                    "Email": r["Email"], "Decision": "Shortlist" if final >= min_score else "Reject"})
    df = pd.DataFrame(out).sort_values("Score %", ascending=False).reset_index(drop=True)
    st.markdown("**Skills required by this JD**")
    st.markdown(chips(jd_skills, "neu"), unsafe_allow_html=True)
    st.plotly_chart(hbar(df["Score %"], df["Candidate"], "#FF5C8A", "Candidate ranking",
                         max(260, 55 * len(df))), **STRETCH)
    st.dataframe(df, **STRETCH, hide_index=True)
    st.download_button("Download ranking (CSV)", df.to_csv(index=False), "candidate_ranking.csv")


def page_match():
    st.markdown("Check how well **your resume** fits a **specific job posting**.")
    jd = st.text_area("Paste Job Description", height=170, key="jd_single")
    text = st.session_state.get("resume", "")
    text = st.text_area("Your resume text", text, height=170)
    if not (jd.strip() and text.strip()):
        return
    need, have = extract_skills(jd), extract_skills(text)
    matched = [s for s in need if s in have]
    missing = [s for s in need if s not in have]
    pair = TfidfVectorizer(stop_words="english").fit_transform([clean(jd), clean(text)])
    sim = float(cosine_similarity(pair[0], pair[1])[0][0])
    pct = round(0.7 * 100 * len(matched) / max(1, len(need)) + 0.3 * min(100, sim * 250), 1)
    a, b = st.columns(2)
    a.plotly_chart(gauge(pct, "Resume vs JD match"), **STRETCH)
    with b:
        st.markdown("**Matched**")
        st.markdown(chips(matched, "ok"), unsafe_allow_html=True)
        st.markdown("**Add these keywords (if you truly have them)**")
        st.markdown(chips(missing, "bad"), unsafe_allow_html=True)


def page_explore():
    st.markdown("### Explore roles and their skill requirements")
    role = st.selectbox("Role", list(ROLES))
    meta = ROLES[role]
    st.write(f"**What they do:** {meta['desc'].capitalize()}.  \n**Typical experience:** {meta['min_years']}+ years")
    sk = sorted(meta["skills"].items(), key=lambda x: -x[1])
    st.plotly_chart(hbar([w for _, w in sk], [s.title() for s, _ in sk], "#7C5CFF",
                         "Skill importance (1 to 5)"), **STRETCH)


def go_to(page):
    st.session_state["nav"] = page


def page_home():
    st.markdown("<div class='hero' style='text-align:center;padding:64px 30px;'>"
                "<div style='font-size:4rem'>🧠</div>"
                "<h1 style='font-size:3.2rem'>Resume AI</h1>"
                "<p style='font-size:1.25rem'>Screen resumes, discover your best job role, understand every "
                "decision and close your skill gaps, powered by Python and Explainable AI.</p></div>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1, 1])
    mid.button("🚀  Get Started", on_click=go_to, args=("Resume Analyzer",),
               **STRETCH, type="primary")
    st.write("")
    s = st.columns(4)
    for col, (num, label) in zip(s, [(len(ROLES), "Job roles"), (len(SKILL_TO_CAT), "Skills tracked"),
                                     ("100%", "Explainable scores"), ("3", "File formats")]):
        col.markdown(f"<div class='stat'><b>{num}</b><br>{label}</div>", unsafe_allow_html=True)
    st.markdown("## ✨ What you can do")
    feats = [("🎯", "Role recommendation", "Hybrid AI ranks 14 job roles using weighted skills, TF-IDF similarity and experience."),
             ("🔍", "Explainable AI", "See exactly which skills and keywords added or removed points from your score."),
             ("📈", "Skill gap analyzer", "Radar chart, priorities and a weekly learning roadmap for your target role."),
             ("📝", "ATS resume score", "Check sections, action verbs, metrics and length with fix-it tips."),
             ("🏢", "Company portal", "Companies post required skills and roles; candidates see their match, reasons and gaps."),
             ("📄", "Resume vs JD match", "Find missing keywords for one specific job posting.")]
    for row in range(2):
        cols = st.columns(3)
        for col, (ic, t, d) in zip(cols, feats[row * 3:row * 3 + 3]):
            col.markdown(f"<div class='feat'><div style='font-size:2rem'>{ic}</div><h3>{t}</h3><p>{d}</p></div>",
                         unsafe_allow_html=True)
        st.write("")
    st.markdown("## ⚙️ How it works")
    h = st.columns(4)
    for col, (n, t, d) in zip(h, [("1", "Upload", "PDF, DOCX or pasted text"), ("2", "Extract", "NLP finds skills, education, experience"),
                                  ("3", "Score", "Hybrid model scores every role"), ("4", "Explain", "Get reasons, gaps and a roadmap")]):
        col.markdown(f"<div class='step'><b>Step {n}: {t}</b><br><span style='opacity:.8'>{d}</span></div>",
                     unsafe_allow_html=True)



# --------------------------------------------------------------------------
# COMPANY / CANDIDATE PORTAL
# --------------------------------------------------------------------------
def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:  # noqa
        st.warning(f"Could not save data: {e}")


def add_job(job):
    job = {**job, "id": uuid.uuid4().hex[:8], "posted": time.strftime("%Y-%m-%d")}
    save_json(JOBS_FILE, load_json(JOBS_FILE, []) + [job])


def score_job(resume_text, skills, exp_years, edu_list, job):
    """Score a CV against ONE company job. Total 100 = required 55 + preferred 15 + text 15 + exp 10 + edu 5."""
    req = [x.lower() for x in job["required"]]
    pref = [x.lower() for x in job.get("preferred", [])]
    req_m, pref_m = [x for x in req if x in skills], [x for x in pref if x in skills]
    req_pts = 55 * len(req_m) / len(req) if req else 55
    pref_pts = 15 * len(pref_m) / len(pref) if pref else 15
    doc = clean(" ".join([job["title"], job["description"]] + req + pref))
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    try:
        mat = vec.fit_transform([doc, clean(resume_text)])
        sim = float(cosine_similarity(mat[0], mat[1])[0][0])
        contrib = mat[0].multiply(mat[1]).toarray().ravel()
        terms = np.array(vec.get_feature_names_out())
        evidence = [(terms[j], round(float(contrib[j]) * 100, 1)) for j in np.argsort(contrib)[::-1][:6] if contrib[j] > 0]
    except ValueError:
        sim, evidence = 0.0, []
    text_pts = 15 * min(1.0, sim * 2.5)
    mn = job.get("min_years", 0)
    exp_pts = 10 if mn == 0 else 10 * min(1.0, (exp_years + 0.5) / (mn + 0.5))
    have, need = max([DEG_RANK.get(e, 0) for e in edu_list] + [0]), EDU_RANK.get(job.get("education", "Any"), 0)
    edu_pts = 5 if have >= need else 5 * have / need
    total = round(req_pts + pref_pts + text_pts + exp_pts + edu_pts, 1)
    verdict = ("Strong match: apply now" if total >= 75 else
               "Good match: close a few gaps first" if total >= 50 else "Low match: build skills first")
    return {"job": job, "score": total, "req_pts": round(req_pts, 1), "pref_pts": round(pref_pts, 1),
            "text_pts": round(text_pts, 1), "exp_pts": round(exp_pts, 1), "edu_pts": round(edu_pts, 1),
            "req_m": req_m, "req_x": [x for x in req if x not in req_m],
            "pref_m": pref_m, "pref_x": [x for x in pref if x not in pref_m],
            "evidence": evidence, "verdict": verdict}


def get_resume_text(prefix):
    c1, c2 = st.columns([2, 1])
    with c1:
        up = st.file_uploader("Upload your CV (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"], key=f"{prefix}_up")
    with c2:
        st.write("")
        st.write("")
        st.button("Try a sample CV", key=f"{prefix}_sample", **STRETCH,
                  on_click=lambda: st.session_state.update({f"{prefix}_text": SAMPLE_RESUME}))
    st.session_state.setdefault(f"{prefix}_text", "")
    pasted = st.text_area("...or paste CV text", key=f"{prefix}_text", height=130)
    return read_file(up) if up else pasted


def page_company():
    st.markdown("Companies: post a job with the skills you need. Candidates who upload a CV will instantly "
                "see how well they fit, why, and what to learn.")
    t1, t2 = st.tabs(["➕ Post a job", "📋 My postings & applicants"])
    options = sorted(SKILL_TO_CAT)
    with t1:
        a, b = st.columns(2)
        company = a.text_input("Company name")
        title = b.text_input("Job role / title")
        a, b, c = st.columns(3)
        location = a.text_input("Location", "Bangalore")
        job_type = b.selectbox("Job type", ["Full-time", "Internship", "Part-time", "Contract", "Remote"])
        salary = c.text_input("Salary / stipend", "")
        a, b = st.columns(2)
        min_years = a.number_input("Minimum experience (years)", 0, 20, 0)
        education = b.selectbox("Minimum education", EDU_LEVELS, index=2)
        desc = st.text_area("Job description and responsibilities", key="job_desc", height=130)
        st.button("✨ Auto-detect skills from description",
                  on_click=lambda: st.session_state.update(req_skills=extract_skills(st.session_state.get("job_desc", ""))))
        req = st.multiselect("Required skills (must have)", options, key="req_skills")
        pref = st.multiselect("Preferred skills (nice to have)", options, key="pref_skills")
        custom = st.text_input("Other required skills not in the list (comma separated)")
        if st.button("🚀 Publish job", type="primary"):
            req_all = list(dict.fromkeys(req + [x.strip().lower() for x in custom.split(",") if x.strip()]))
            if not (company.strip() and title.strip() and req_all):
                st.error("Please enter company name, job title and at least one required skill.")
            else:
                add_job({"company": company.strip(), "title": title.strip(), "location": location,
                         "job_type": job_type, "salary": salary, "min_years": int(min_years),
                         "education": education, "description": desc, "required": req_all,
                         "preferred": [x for x in pref if x not in req_all]})
                st.success(f"Published **{title}** at **{company}**. Candidates can now match their CVs to it.")
                st.balloons()
    with t2:
        jobs = load_json(JOBS_FILE, [])
        apps = load_json(APPS_FILE, [])
        if not jobs:
            st.info("No jobs yet. Post one in the first tab, or load demo jobs from the Candidate Portal.")
        for j in jobs:
            mine = sorted([x for x in apps if x["job_id"] == j["id"]], key=lambda x: -x["score"])
            with st.expander(f"{j['title']} · {j['company']} · {len(mine)} applicant(s)"):
                st.markdown(f"📍 {j['location']} · {j['job_type']} · 💰 {j.get('salary') or 'Not disclosed'} · "
                            f"🎓 {j['education']} · ⏱ {j['min_years']}+ yrs")
                st.markdown("**Required**")
                st.markdown(chips(j["required"], "ok"), unsafe_allow_html=True)
                st.markdown("**Preferred**")
                st.markdown(chips(j.get("preferred", []), "neu"), unsafe_allow_html=True)
                if mine:
                    df = pd.DataFrame([{"Name": x["name"], "Email": x["email"], "Score %": x["score"],
                                        "Experience (yr)": x["exp"], "Matched required": ", ".join(x["req_m"]),
                                        "Missing required": ", ".join(x["req_x"])} for x in mine])
                    st.dataframe(df, **STRETCH, hide_index=True)
                    st.download_button("Download applicants (CSV)", df.to_csv(index=False),
                                       f"applicants_{j['id']}.csv", key=f"dl_{j['id']}")
                else:
                    st.caption("No applicants yet.")
                if st.button("🗑 Delete this job", key=f"del_{j['id']}"):
                    save_json(JOBS_FILE, [x for x in jobs if x["id"] != j["id"]])
                    st.rerun()


def page_candidate():
    st.markdown("Upload your CV and see how it matches **real company requirements**, with a clear explanation.")
    jobs = load_json(JOBS_FILE, [])
    if not jobs:
        st.info("No company has posted a job yet.")
        if st.button("Load demo company jobs"):
            for dj in DEMO_JOBS:
                add_job(dj)
            st.rerun()
        return
    text = get_resume_text("cand")
    a, b = st.columns(2)
    name, email = a.text_input("Your name"), b.text_input("Your email")
    if not text.strip():
        st.info(f"{len(jobs)} job(s) available. Upload or paste your CV to see your match.")
        return
    extra = {x for j in jobs for x in j["required"] + j.get("preferred", [])}
    skills = extract_skills(text, extra)
    info = extract_info(text)
    if not name.strip():
        name = text.strip().splitlines()[0][:40]
    results = sorted((score_job(text, skills, info["experience_years"], info["education"], j) for j in jobs),
                     key=lambda r: -r["score"])
    st.markdown("### Your matches with company jobs")
    st.dataframe(pd.DataFrame([{"Company": r["job"]["company"], "Role": r["job"]["title"], "Score %": r["score"],
                                "Required skills": f"{len(r['req_m'])}/{len(r['job']['required'])}",
                                "Verdict": r["verdict"]} for r in results]), **STRETCH, hide_index=True)
    labels = [f"{r['job']['title']} · {r['job']['company']} ({r['score']}%)" for r in results]
    r = results[labels.index(st.selectbox("Open a job for a detailed explanation", labels))]
    j = r["job"]
    st.markdown(f"<div class='card'><b>{j['title']}</b> at <b>{j['company']}</b><br>📍 {j['location']} · "
                f"{j['job_type']} · 💰 {j.get('salary') or 'Not disclosed'} · 🎓 {j['education']} · "
                f"⏱ {j['min_years']}+ yrs<br><i>{j['description']}</i></div>", unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Why this score? (Explainable AI)", "Skill gap & roadmap", "Apply"])
    with t1:
        c1, c2 = st.columns(2)
        parts = {"Required skills (55)": r["req_pts"], "Preferred skills (15)": r["pref_pts"],
                 "Text similarity (15)": r["text_pts"], "Experience (10)": r["exp_pts"], "Education (5)": r["edu_pts"]}
        fig = go.Figure(go.Bar(x=list(parts), y=list(parts.values()), text=list(parts.values()), textposition="outside",
                               marker_color=["#7C5CFF", "#b9a8ff", "#FF5C8A", "#FFB86B", "#58e39a"]))
        fig.update_layout(title="Score breakdown (points)", height=340, **THEME)
        c1.plotly_chart(fig, **STRETCH)
        c2.plotly_chart(gauge(r["score"], "Match with company"), **STRETCH)
        n_req, n_pref = max(1, len(j["required"])), max(1, len(j.get("preferred", [])))
        pts = {**{k: 55 / n_req for k in r["req_m"]}, **{k + " (preferred)": 15 / n_pref for k in r["pref_m"]},
               **{k: -55 / n_req for k in r["req_x"]}, **{k + " (preferred)": -15 / n_pref for k in r["pref_x"]}}
        if pts:
            order = sorted(pts, key=pts.get, reverse=True)
            f2 = go.Figure(go.Bar(x=[round(pts[k], 1) for k in order], y=[k.title() for k in order], orientation="h",
                                  marker_color=["#2ecc71" if pts[k] > 0 else "#ff5c8a" for k in order]))
            f2.update_layout(title="Points gained (green) vs lost (red)", height=max(280, 28 * len(order)),
                             yaxis=dict(autorange="reversed"), **THEME)
            st.plotly_chart(f2, **STRETCH)
        st.markdown("**CV keywords that matched this job description**")
        st.markdown(chips([f"{t} ({v})" for t, v in r["evidence"]], "neu"), unsafe_allow_html=True)
        st.success(f"**{r['verdict']}.** You have {len(r['req_m'])} of {len(j['required'])} required skills and "
                   f"{len(r['pref_m'])} of {len(j.get('preferred', []))} preferred skills. Your detected experience is "
                   f"{info['experience_years']} yr (company asks {j['min_years']}+).")
    with t2:
        st.markdown("**You have**")
        st.markdown(chips(r["req_m"] + r["pref_m"], "ok"), unsafe_allow_html=True)
        st.markdown("**Company still needs**")
        st.markdown(chips(r["req_x"] + r["pref_x"], "bad"), unsafe_allow_html=True)
        miss = {**{k: 4 for k in r["req_x"]}, **{k: 2 for k in r["pref_x"]}}
        plan = skill_gap_plan(miss)
        if plan.empty:
            st.success("You cover everything this company asked for!")
        else:
            st.dataframe(plan, **STRETCH, hide_index=True)
            st.info(f"Estimated time to become a strong fit: about **{plan['Est. weeks'].sum()} weeks**.")
            st.download_button("Download roadmap (CSV)", plan.to_csv(index=False), "company_gap_roadmap.csv")
    with t3:
        st.write(f"Apply to **{j['title']}** at **{j['company']}** with a score of **{r['score']}%**?")
        if st.button("✅ Submit my application", type="primary"):
            apps = load_json(APPS_FILE, [])
            key = (email or name).strip().lower()
            if any(x["job_id"] == j["id"] and (x["email"] or x["name"]).strip().lower() == key for x in apps):
                st.warning("You already applied to this job.")
            else:
                apps.append({"job_id": j["id"], "name": name, "email": email or info["email"], "score": r["score"],
                             "exp": info["experience_years"], "req_m": r["req_m"], "req_x": r["req_x"],
                             "time": time.strftime("%Y-%m-%d %H:%M")})
                save_json(APPS_FILE, apps)
                st.success("Application submitted. The company can now see your ranked profile.")


NAV_ITEMS = {"Home": "🏠 Home", "Resume Analyzer": "📊 Analyzer", "Candidate Portal": "🎓 Candidate Portal",
             "Company Portal": "🏢 Company Portal", "Resume vs Job Description": "📄 Resume vs JD",
             "Recruiter Mode": "👥 Recruiter", "Explore Roles": "🧭 Explore Roles"}
PAGES = {"Home": page_home, "Resume Analyzer": page_analyzer, "Candidate Portal": page_candidate,
         "Company Portal": page_company, "Resume vs Job Description": page_match,
         "Recruiter Mode": page_recruiter, "Explore Roles": page_explore}


def main():
    st.set_page_config(page_title="Resume AI", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("nav", "Home")
    brand, nav = st.columns([1, 4])
    brand.markdown("<div class='brand'>🧠 Resume AI</div>", unsafe_allow_html=True)
    with nav:
        page = st.radio("Menu", list(NAV_ITEMS), key="nav", horizontal=True,
                        format_func=lambda k: NAV_ITEMS[k], label_visibility="collapsed")
    st.divider()
    if page != "Home":
        st.markdown(f"<div class='hero' style='padding:20px 28px'><h1 style='font-size:1.6rem'>{NAV_ITEMS[page]}</h1>"
                    "<p style='margin:2px 0 0'>AI resume screening, Explainable AI and Skill Gap Analysis</p></div>",
                    unsafe_allow_html=True)
    PAGES[page]()


# --------------------------------------------------------------------------
# DESKTOP LAUNCHER WINDOW  (python app.py)
# --------------------------------------------------------------------------
def launcher_window():
    """Small desktop window that starts the Streamlit server and opens the browser."""
    port = "8501"
    url = f"http://localhost:{port}"

    def start_server():
        return subprocess.Popen([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__),
                                 "--server.port", port, "--server.headless", "true"])

    try:
        import tkinter as tk
    except Exception:
        proc = start_server()
        webbrowser.open(url)
        proc.wait()
        return

    proc = {"p": None}
    root = tk.Tk()
    root.title("Resume AI")
    root.geometry("460x330")
    root.configure(bg="#0d0b1f")
    root.resizable(False, False)
    tk.Label(root, text="🧠", font=("Segoe UI Emoji", 46), bg="#0d0b1f", fg="white").pack(pady=(24, 0))
    tk.Label(root, text="Resume AI", font=("Segoe UI", 26, "bold"), bg="#0d0b1f", fg="#b9a8ff").pack()
    tk.Label(root, text="Resume Screening  |  Job Role Recommendation\nExplainable AI  |  Skill Gap Analyzer",
             font=("Segoe UI", 10), bg="#0d0b1f", fg="#E8E8F5").pack(pady=8)
    status = tk.Label(root, text="Ready to launch", bg="#0d0b1f", fg="#58e39a", font=("Segoe UI", 10))

    def launch():
        if proc["p"] is None:
            proc["p"] = start_server()
        status.config(text=f"Running at {url}")
        root.after(2500, lambda: webbrowser.open(url))

    def quit_app():
        if proc["p"]:
            proc["p"].terminate()
        root.destroy()

    tk.Button(root, text="Launch Application", command=launch, bg="#7C5CFF", fg="white",
              font=("Segoe UI", 12, "bold"), relief="flat", padx=24, pady=8).pack(pady=8)
    status.pack()
    tk.Button(root, text="Quit", command=quit_app, bg="#2a2650", fg="white", relief="flat", padx=14).pack(pady=8)
    root.protocol("WM_DELETE_WINDOW", quit_app)
    root.mainloop()


def _inside_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if _inside_streamlit():
    main()
elif __name__ == "__main__":
    launcher_window()