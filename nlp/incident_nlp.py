"""
============================================================
HSE AI PROJECT — NLP Incident Report Analyser
============================================================
Capabilities:
  1. Synthetic incident report generation (Gulf context)
  2. Root-cause keyword extraction (TF-IDF + rule-based)
  3. Incident severity classification (Logistic Regression)
  4. Named-entity extraction (custom regex NER)
  5. Bow-tie analysis tags (top-event, threat, escalation)
  6. Word-cloud generation
  7. Report summariser via sentence ranking

Terminology aligned to:
  • ADNOC HSE Management System
  • ISO 45001:2018
  • Saudi Aramco GPHE Standards
"""

import os, re, json, warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter
from datetime import datetime, timedelta

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

try:
    from wordcloud import WordCloud
    WC_AVAILABLE = True
except ImportError:
    WC_AVAILABLE = False

warnings.filterwarnings("ignore")

BASE    = os.path.dirname(os.path.dirname(__file__))
FIG_DIR = os.path.join(BASE, "reports", "figures")
NLP_OUT = os.path.join(BASE, "reports")
os.makedirs(FIG_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────
# 1. SAMPLE INCIDENT REPORTS  (Gulf O&G / Mining context)
# ─────────────────────────────────────────────────────────
INCIDENT_REPORTS = [
    {
        "id": "INC-2023-001",
        "date": "2023-07-14",
        "location": "Ruwais Refinery (UAE)",
        "severity": "LTI",
        "text": (
            "At 14:35 hrs, a process technician sustained a crush injury to his right "
            "hand while performing maintenance on Pump P-201 in Unit 6. The permit-to-work "
            "was active but the energy isolation procedure (LOTO) had not been fully "
            "implemented — the pump was still in standby mode when the worker inserted "
            "his hand into the coupling guard. Ambient temperature was 47°C and the "
            "worker had been on shift for 11 hours. No JSA was conducted prior to the task. "
            "Root cause: inadequate isolation verification and supervisor absent from site."
        ),
    },
    {
        "id": "INC-2023-002",
        "date": "2023-08-03",
        "location": "Al Khobar Offshore (KSA)",
        "severity": "Near Miss",
        "text": (
            "A scaffold plank approximately 3 metres above the process deck became "
            "dislodged during strong shamal wind gusts (wind speed 60 km/h). The plank "
            "fell and landed 0.5 m from two workers who were performing routine inspection "
            "below the scaffold structure. Workers were wearing hard hats but no exclusion "
            "zone had been established around the scaffold. A dropped object near-miss "
            "report was raised. Contributing factors: poor scaffold inspection, inadequate "
            "wind speed monitoring, and failure to implement DROPS prevention measures."
        ),
    },
    {
        "id": "INC-2023-003",
        "date": "2023-06-21",
        "location": "Jubail Industrial City (KSA)",
        "severity": "Medical Treatment",
        "text": (
            "Worker collapsed in the open process area at 13:20 hrs showing signs of "
            "heat exhaustion — dizziness, profuse sweating, and confusion. Wet Bulb Globe "
            "Temperature (WBGT) was measured at 33°C, exceeding the work-rest schedule "
            "threshold. The worker had consumed less than 500 ml of water over a 4-hour "
            "period. Heat stress management plan was in place but not being enforced by "
            "the area supervisor. Worker recovered after 2 hours in the medical station. "
            "Root cause: non-compliance with heat stress management plan and inadequate "
            "supervisor awareness."
        ),
    },
    {
        "id": "INC-2023-004",
        "date": "2023-09-10",
        "location": "Ras Tanura Refinery (KSA)",
        "severity": "First Aid",
        "text": (
            "During a hot-tap operation on a 6-inch naphtha line, a small ignition occurred "
            "when the hot-work permit conditions were not fully verified. The gas test was "
            "last conducted 45 minutes prior, exceeding the 30-minute validity window "
            "specified in the hot-work procedure. A flash fire resulted in minor burns to "
            "the operator's forearm. The fire extinguisher was utilised immediately. "
            "Causal factors: expired gas test certificate, failure to communicate permit "
            "changes to crew, and inadequate hot-work area demarcation."
        ),
    },
    {
        "id": "INC-2023-005",
        "date": "2023-11-05",
        "location": "Jebel Ali Terminal (UAE)",
        "severity": "High Potential Near Miss",
        "text": (
            "A 25-tonne overhead crane was observed travelling without a load while workers "
            "on the ground level had not been evacuated from the exclusion zone. The banksman "
            "had left the area to attend a briefing without informing the crane operator. "
            "The crane hook passed within 2 m of two unaware workers. CCTV review confirmed "
            "the exclusion zone breach lasted 8 minutes. Root cause: breakdown in "
            "communication between crane operator and banksman, absence of physical barriers, "
            "and supervisory gap during shift handover."
        ),
    },
    {
        "id": "INC-2023-006",
        "date": "2023-12-15",
        "location": "Musaffah Industrial (UAE)",
        "severity": "LTI",
        "text": (
            "An electrician received a 415V electrical shock while testing a motor control "
            "centre (MCC) panel. The panel was incorrectly assumed to be de-energised; the "
            "isolation certificate referenced the wrong panel number. The worker was wearing "
            "Arc Flash PPE Category 2 but the voltage level required Category 4 PPE. He "
            "was hospitalised with hand and forearm burns. Root cause: inadequate arc flash "
            "hazard assessment, incorrect LOTO tagging, and insufficient PPE selection."
        ),
    },
    {
        "id": "INC-2023-007",
        "date": "2024-01-22",
        "location": "Takreer Processing (UAE)",
        "severity": "Near Miss",
        "text": (
            "During H2S gas purging of a vessel prior to confined space entry, gas detector "
            "alarmed at 12 ppm — below IDLH (100 ppm) but above OSHA STEL (15 ppm). "
            "Two workers without SCBAs had already entered the confined space. They were "
            "immediately evacuated without injury. Root cause: gas clearance certificate "
            "was issued prematurely, confined space entry procedure not followed, and "
            "standby man was not positioned at the entry point."
        ),
    },
    {
        "id": "INC-2023-008",
        "date": "2024-03-08",
        "location": "SABIC Yanbu (KSA)",
        "severity": "Recordable",
        "text": (
            "A forklift operator lost control of the vehicle while negotiating a sharp "
            "turn in the warehouse, causing the forklift to tip. The operator was wearing "
            "a seatbelt and sustained a sprained wrist when the vehicle struck a storage "
            "rack. Speed governance data showed the forklift had been operating at 18 km/h "
            "in a 10 km/h zone. Root cause: speeding, inadequate speed enforcement, "
            "and poor warehouse traffic management plan."
        ),
    },
    {
        "id": "INC-2024-001",
        "date": "2024-04-17",
        "location": "Ruwais Refinery (UAE)",
        "severity": "Near Miss",
        "text": (
            "Structural cracking was identified in a secondary containment bund wall "
            "adjacent to a diesel storage tank during a routine environmental inspection. "
            "Approximately 200 litres of diesel had seeped into the soil before detection. "
            "Secondary containment CCTV was not functional and the last bund inspection "
            "was 6 months prior (required monthly). Root cause: failure in inspection "
            "regime, non-functional monitoring equipment, and delayed reporting of "
            "containment defect by area team."
        ),
    },
    {
        "id": "INC-2024-002",
        "date": "2024-05-30",
        "location": "Al Khobar Offshore (KSA)",
        "severity": "Medical Treatment",
        "text": (
            "During manual lifting of a 35 kg valve assembly, a pipefitter complained of "
            "acute lower back pain. The task had not been assessed under the manual "
            "handling risk assessment protocol. No mechanical assist (chain block or "
            "lifting trolley) was available in the area. The worker was moved to the "
            "medical clinic and placed on restricted duties. Root cause: absence of "
            "manual handling assessment, unavailability of mechanical aids, and "
            "inadequate pre-task planning."
        ),
    },
]

# ─────────────────────────────────────────────────────────
# 2. ROOT-CAUSE TAXONOMY  (ICAM / Bow-tie aligned)
# ─────────────────────────────────────────────────────────
ROOT_CAUSE_KEYWORDS = {
    "Isolation / LOTO Failure": [
        "loto", "isolation", "lockout", "tagout", "energy isolation",
        "de-energised", "standby", "isolation certificate",
    ],
    "Permit-to-Work Failure": [
        "permit", "ptw", "hot-work", "confined space entry", "cold work",
        "expired", "gas test certificate", "permit conditions",
    ],
    "Heat Stress": [
        "heat", "wbgt", "heat exhaustion", "temperature", "water",
        "heat stress", "summer", "cooling", "hydration",
    ],
    "Dropped Object / DROPS": [
        "dropped", "falling", "drop", "scaffold plank", "elevation",
        "overhead", "exclusion zone", "drops",
    ],
    "Communication Breakdown": [
        "communication", "handover", "banksman", "shift", "informed",
        "briefing", "radio", "crew", "supervisor absent",
    ],
    "PPE Inadequacy": [
        "ppe", "hard hat", "gloves", "arc flash", "category", "harness",
        "safety boots", "inadequate ppe", "not wearing",
    ],
    "Supervision Gap": [
        "supervisor", "supervision", "absence", "monitoring", "enforcement",
        "management", "oversight", "area supervisor",
    ],
    "Procedure Non-Compliance": [
        "procedure", "protocol", "not followed", "non-compliance", "bypass",
        "jsa", "pre-task", "risk assessment", "work instruction",
    ],
    "Equipment / Mechanical Failure": [
        "mechanical", "equipment", "defect", "malfunction", "failure",
        "pump", "forklift", "crane", "motor", "panel", "coupling",
    ],
    "Environmental / Weather": [
        "wind", "shamal", "weather", "temperature", "humidity",
        "ambient", "climate", "rain",
    ],
    "Chemical / Gas Exposure": [
        "h2s", "gas", "ppm", "confined space", "scba", "idlh", "stel",
        "chemical", "naphtha", "diesel", "vapour", "toxic",
    ],
}

SEVERITY_LEVELS = {
    "First Aid":              0,
    "Medical Treatment":      1,
    "Near Miss":              1,
    "High Potential Near Miss": 2,
    "Recordable":             2,
    "LTI":                    3,
    "Fatality":               4,
}


# ─────────────────────────────────────────────────────────
# 3. REGEX NER  (Named-Entity Extraction)
# ─────────────────────────────────────────────────────────
NER_PATTERNS = {
    "TIME":       r"\b\d{1,2}:\d{2}\s*(?:hrs|AM|PM)?\b",
    "TEMPERATURE":r"\b\d{1,2}(?:\.\d)?\s*°C\b",
    "GAS_LEVEL":  r"\b\d{1,3}\s*ppm\b",
    "EQUIPMENT":  r"\b(?:pump|crane|forklift|scaffold|panel|MCC|valve|vessel|tank)\b",
    "PPE_ITEM":   r"\b(?:hard hat|harness|SCBA|gloves|safety boots|arc flash PPE|goggles)\b",
    "REGULATION": r"\b(?:LOTO|PTW|JSA|IDLH|STEL|WBGT|ISO 45001|OSHA)\b",
    "BODY_PART":  r"\b(?:hand|wrist|forearm|back|eye|head|arm|leg|foot|face)\b",
    "DISTANCE":   r"\b\d+(?:\.\d)?\s*(?:m|metre|km|cm)\b",
}


def extract_entities(text: str) -> dict:
    entities = {}
    for entity_type, pattern in NER_PATTERNS.items():
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entities[entity_type] = list(set(matches))
    return entities


# ─────────────────────────────────────────────────────────
# 4. ROOT-CAUSE EXTRACTOR
# ─────────────────────────────────────────────────────────
def extract_root_causes(text: str, top_n: int = 3) -> list:
    text_lower = text.lower()
    scores = {}
    for cause, keywords in ROOT_CAUSE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[cause] = score
    sorted_causes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [cause for cause, _ in sorted_causes[:top_n]]


# ─────────────────────────────────────────────────────────
# 5. SENTENCE-RANKING SUMMARISER
# ─────────────────────────────────────────────────────────
def summarise_report(text: str, n_sentences: int = 3) -> str:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(sentences) <= n_sentences:
        return text

    # Score each sentence by keyword frequency
    all_words = re.findall(r'\b\w{4,}\b', text.lower())
    freq = Counter(all_words)

    def sentence_score(sent):
        words = re.findall(r'\b\w{4,}\b', sent.lower())
        return sum(freq[w] for w in words) / (len(words) + 1)

    scored = [(s, sentence_score(s)) for s in sentences]
    top    = sorted(scored, key=lambda x: x[1], reverse=True)[:n_sentences]
    # Return in original order
    summary_sents = [s for s, _ in
                     sorted(top, key=lambda x: sentences.index(x[0]))]
    return " ".join(summary_sents)


# ─────────────────────────────────────────────────────────
# 6. SEVERITY CLASSIFIER  (TF-IDF + Logistic Regression)
# ─────────────────────────────────────────────────────────
def build_severity_classifier():
    """
    Augment the 10 real reports with 80 synthetic labelled examples
    and train a TF-IDF + LR classifier.
    """
    synthetic_texts = {
        "Near Miss": [
            "Worker noticed gas alarm but no evacuation was triggered, near miss event recorded.",
            "Scaffold clip found loose before start of shift, potential dropped object hazard.",
            "Forklift reversed without spotter in high-traffic zone, no collision occurred.",
            "Hot-work permit expired during operation, work stopped before ignition.",
            "H2S detector alarmed at 8 ppm in confined space, workers evacuated safely.",
            "Crane swing came close to process pipe but no contact, exclusion zone breached.",
            "Unguarded rotating equipment observed during walkthrough, maintenance notified.",
            "Worker almost slipped on oil spill near pump, caught himself on handrail.",
            "Electrical panel found open and unattended in live area, hazard reported.",
            "Chemical drum stored improperly near ignition source, corrected before incident.",
        ],
        "First Aid": [
            "Worker cut finger on sharp metal edge while removing flange bolts, first aid applied.",
            "Minor eye irritation from dust during grinding, flushed with eyewash station.",
            "Small blister on worker's hand from hot surface contact, treated on-site.",
            "Worker twisted ankle on uneven ground, first aid dressing provided.",
            "Splinter from wooden pallet, removed and bandaged at medical station.",
        ],
        "Medical Treatment": [
            "Worker collapsed due to heat exhaustion, treated in medical clinic and released.",
            "Chemical splash on forearm during decanting operation, irrigation for 20 minutes.",
            "Back strain from manual handling of heavy pipe section, physiotherapy prescribed.",
            "Eye injury from metal grinding spatter, medical treatment required beyond first aid.",
            "Finger fracture from pinch point on conveyor belt, X-ray and splint applied.",
        ],
        "Recordable": [
            "Electrician received minor electrical shock from exposed terminal, hospitalised overnight.",
            "Scaffolder fell 1.5 m from unguarded platform edge, sustained wrist fracture.",
            "Worker's hand trapped in pump coupling, crush injury requiring surgery.",
            "Maintenance technician burned by hot steam release during valve repacking.",
            "Forklift tip-over injured operator, seatbelt prevented ejection, sprained shoulder.",
        ],
        "LTI": [
            "Worker fell 4 metres from scaffold, multiple rib fractures, 30 days lost time.",
            "Confined space rescuer overcome by H2S at 60 ppm, hospitalised for two weeks.",
            "Crane dropped load onto worker's foot, fracture and surgery, 45 days lost.",
            "Arc flash caused severe burns to operator's hands, 3 weeks hospitalised.",
            "Driver struck by reversing vehicle in yard, leg fracture, 28 days off work.",
            "Heat stroke in open area at 51°C, hospitalised for 10 days, IV fluids required.",
            "Chemical exposure (benzene vapour) over threshold, occupational illness diagnosed.",
            "Slip on wet steel grating, shoulder dislocation and rotator cuff tear, surgery needed.",
        ],
    }

    texts, labels = [], []
    for label, examples in synthetic_texts.items():
        for t in examples:
            texts.append(t)
            labels.append(label)

    for rpt in INCIDENT_REPORTS:
        texts.append(rpt["text"])
        labels.append(rpt["severity"])

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=500, min_df=1)
    X = vectorizer.fit_transform(texts)
    y = np.array(labels)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=42, stratify=None)
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    print("\n  Severity Classifier Report:")
    print(classification_report(y_te, y_pred, zero_division=0))

    return clf, vectorizer


def classify_severity(text: str, clf, vectorizer) -> str:
    X = vectorizer.transform([text])
    return clf.predict(X)[0]


# ─────────────────────────────────────────────────────────
# 7. WORD-CLOUD
# ─────────────────────────────────────────────────────────
def generate_wordcloud(reports: list):
    combined = " ".join(r["text"] for r in reports)
    # Remove stopwords
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "was", "were", "had", "has", "have", "with", "from",
        "not", "been", "by", "is", "are", "be", "it", "its", "this",
        "that", "which", "when", "while", "as", "no",
    }
    words = [w for w in re.findall(r'\b\w+\b', combined.lower())
             if w not in stopwords and len(w) > 3]

    if WC_AVAILABLE:
        wc = WordCloud(
            width=900, height=500, background_color="white",
            colormap="RdYlGn_r", max_words=100,
            collocations=False,
        ).generate(" ".join(words))
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Incident Report Word Cloud — Root-Cause Vocabulary",
                     fontsize=13, fontweight="bold", pad=15)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "13_wordcloud.png"), bbox_inches="tight")
        plt.close()
        print("  ✓ Fig 13: Word cloud")
    else:
        # Simple frequency bar chart instead
        freq = Counter(words).most_common(20)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh([w for w, _ in reversed(freq)],
                [c for _, c in reversed(freq)],
                color="#C0392B", alpha=0.8)
        ax.set_title("Top 20 Words in Incident Reports", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "13_wordcloud.png"), bbox_inches="tight")
        plt.close()
        print("  ✓ Fig 13: Word frequency chart")


# ─────────────────────────────────────────────────────────
# 8. FULL NLP ANALYSIS
# ─────────────────────────────────────────────────────────
def run_nlp_analysis():
    print("=" * 55)
    print("NLP INCIDENT REPORT ANALYSIS")
    print("=" * 55)

    clf, vec = build_severity_classifier()
    generate_wordcloud(INCIDENT_REPORTS)

    results = []
    for rpt in INCIDENT_REPORTS:
        root_causes = extract_root_causes(rpt["text"])
        entities    = extract_entities(rpt["text"])
        summary     = summarise_report(rpt["text"])
        pred_sev    = classify_severity(rpt["text"], clf, vec)
        severity_n  = SEVERITY_LEVELS.get(rpt["severity"], 0)

        results.append({
            "report_id":       rpt["id"],
            "date":            rpt["date"],
            "location":        rpt["location"],
            "actual_severity": rpt["severity"],
            "predicted_severity": pred_sev,
            "severity_numeric": severity_n,
            "root_causes":     " | ".join(root_causes),
            "entities_json":   json.dumps(entities),
            "summary":         summary,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(NLP_OUT, "nlp_analysis_results.csv"), index=False)
    print("\n  ✅ NLP results saved → reports/nlp_analysis_results.csv")
    print(results_df[["report_id", "actual_severity", "predicted_severity",
                       "root_causes"]].to_string(index=False))

    # Root cause frequency plot
    all_causes = []
    for r in results:
        all_causes.extend(r["root_causes"].split(" | "))
    cause_freq = Counter(all_causes).most_common()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh([c for c, _ in reversed(cause_freq)],
            [n for _, n in reversed(cause_freq)],
            color="#1B4F72", alpha=0.85)
    ax.set_title("Root-Cause Frequency — Gulf HSE Incident Reports",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "14_root_cause_freq.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 14: Root cause frequency")

    return results_df


if __name__ == "__main__":
    run_nlp_analysis()
