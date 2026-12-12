# -*- coding: utf-8 -*-
"""
================================================================================
AEGIS | Clinical Emergency Triage & Decision Support Knowledge-Based System
Course: New Trends in Information Systems (IS438) - Damietta University
Faculty of Computers & AI
Dual-Mode Engine: Multi-Cycle Forward-Chaining & Modus Ponens + Neo4j Graph
================================================================================
"""

import os
import html
import json
import datetime
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from inference_engine import MedicalTriageEngine, ESI_METADATA

# Page configuration - Sidebar completely collapsed & removed
st.set_page_config(
    page_title="Medical Triage & Emergency KBS",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# BILINGUAL LOCALIZATION DICTIONARIES
# ==============================================================================
PATIENTS_AR = {
    "P01": {"name": "خالد منصور", "gender": "ذكر", "complaint": "ألم ضاغط شديد بالصدر يمتد للذراع الأيسر مع تعرق بارد"},
    "P02": {"name": "سلمى حسن", "gender": "أنثى", "complaint": "التهاب بسيط بالحلق واحتقان أنفي وتكسير خفيف بالجسم لمدة يومين"},
    "P03": {"name": "طارق السيد", "gender": "ذكر", "complaint": "حمى مرتفعة وقشعريرة وضيق تنفس وتشوش بالوعي"},
    "P04": {"name": "نورهان عادل", "gender": "أنثى", "complaint": "تورم مفاجئ بالحلق وطفح جلدي عام بعد تناول مأكولات بحرية"},
    "P05": {"name": "يوسف إبراهيم", "gender": "ذكر", "complaint": "ألم موضعي أسفل يمين البطن مع ارتفاع حرارة وغثيان"},
    "P06": {"name": "أمينة فتحي", "gender": "أنثى", "complaint": "صداع نصفي نابض مع زغللة بصرية وغثيان خفيف"},
    "P07": {"name": "عمر نبيل", "gender": "ذكر", "complaint": "أزمة أزيز صدري حادة وضيق تنفس لم يستجب للبخاخ المنزلي"},
}

ESI_AR = {
    "ESI-1": "المستوى 1 (إنعاش فوري) — حالة حرجة مهددة للحياة تتطلب تدخلاً طبياً عاجلاً وفورياً بغرفة الإنعاش.",
    "ESI-2": "المستوى 2 (طوارئ عاجلة) — حالة عالية الخطورة أو اضطراب حاد في العلامات الحيوية (أقصى انتظار 10 دقائق).",
    "ESI-3": "المستوى 3 (حالة مستعجلة) — تحتاج إلى فحوصات تشخيصية متعددة وتقييم سريري عاجل (أقصى انتظار 30 دقيقة).",
    "ESI-4": "المستوى 4 (أقل استعجالاً) — حالة مستقرة مناسبة لمسار الفحص السريع (أقصى انتظار 60 دقيقة).",
    "ESI-5": "المستوى 5 (غير طارئة) — حالة مستقرة تماماً توجَّه للكشف الاعتيادي بالعيادات الخارجية (أقصى انتظار 120 دقيقة).",
}

COND_AR = {
    "COND01": "متلازمة الشريان التاجي الحادة / اشتباه احتشاء عضلة القلب (STEMI)",
    "COND02": "اشتباه سكتة دماغية حادة أو نوبة نقص تروية عابرة",
    "COND03": "صدمة حساسية حادة (تأق) مهددة لمجرى التنفس",
    "COND04": "اشتباه التهاب سحائي بكتيري حاد",
    "COND05": "إنتان حاد / صدمة إنتانية مصحوبة باضطراب دوراني",
    "COND06": "حماض كيتوني سكري حاد (ارتفاع السكر والكيتون)",
    "COND07": "أزمة ارتفاع ضغط دم حرج مع إصابة أعضاء هدفية",
    "COND08": "أزمة ربو شعبي حادة مصحوبة بضيق تنفسي شديد",
    "COND09": "اشتباه التهاب حاد في الزائدة الدودية",
    "COND10": "التهاب رئوي حاد مكتسب بالمجتمع",
    "COND11": "نزلة معوية حادة مع خطورة جفاف واضطراب شوارد",
    "COND12": "نوبة صداع نصفي حادة دون علامات عصبية بؤرية",
    "COND13": "عدوى فيروسية بسيطة بالجهاز التنفسي العلوي",
}

COND_NAME_MAP_AR = {
    "Acute Coronary Syndrome (STEMI Risk)": "متلازمة الشريان التاجي الحادة / اشتباه احتشاء عضلة القلب",
    "Acute Ischemic Stroke / TIA": "اشتباه سكتة دماغية حادة أو نوبة نقص تروية عابرة",
    "Severe Anaphylaxis Shock": "صدمة حساسية حادة (تأق) مهددة لمجرى التنفس",
    "Anaphylaxis (Airway Compromise)": "صدمة حساسية حادة (تأق) مهددة لمجرى التنفس",
    "Acute Bacterial Meningitis": "اشتباه التهاب سحائي بكتيري حاد",
    "Severe Sepsis / Septic Shock": "إنتان حاد / صدمة إنتانية مصحوبة باضطراب دوراني",
    "Sepsis / Systemic Infection": "إنتان حاد / عدوى جهازية",
    "Diabetic Ketoacidosis (DKA)": "حماض كيتوني سكري حاد (ارتفاع السكر والكيتون)",
    "Hypertensive Emergency": "أزمة ارتفاع ضغط دم حرج مع إصابة أعضاء هدفية",
    "Severe Asthma Exacerbation": "أزمة ربو شعبي حادة مصحوبة بضيق تنفسي شديد",
    "Acute Appendicitis": "اشتباه التهاب حاد في الزائدة الدودية",
    "Community-Acquired Pneumonia": "التهاب رئوي حاد مكتسب بالمجتمع",
    "Acute Gastroenteritis": "نزلة معوية حادة مع خطورة جفاف واضطراب شوارد",
    "Acute Migraine Attack": "نوبة صداع نصفي حادة دون علامات عصبية بؤرية",
    "Mild Viral URI": "عدوى فيروسية بسيطة بالجهاز التنفسي العلوي",
}

SYM_AR = {
    "SYM01": "ألم ضاغط شديد خلف عظمة القص بالصدر",
    "SYM02": "ألم مشع إلى الذراع الأيسر أو الفك السفلي",
    "SYM03": "ضيق تنفس حاد وصعوبة في الشهيق",
    "SYM04": "اعوجاج مفاجئ بعضلات الوجه أو ضعف طرفي",
    "SYM05": "ثقل مفاجئ في النطق أو تلعثم وتشتت ذهني",
    "SYM06": "تيبس حاد بالرقبة مصحوب بحساسية مفرطة للضوء",
    "SYM07": "وذمة بالحلق وصعوبة بالغة بالبلع مع صرير تنفسي",
    "SYM08": "ألم موضعي متزايد بالحفرة الحرقفية اليمنى للبطن",
    "SYM09": "حمى مرتفعة ومستمرة تفوق 38.5 درجة مئوية",
    "SYM10": "أزيز صدري مسموع مصحوب بزفير مجهد",
    "SYM11": "صداع مفاجئ وشديد يشبه ضربة الرعد",
    "SYM12": "صداع نابض نصفي مصحوب بأورة بصرية وغثيان",
    "SYM13": "سعال منتج لبلغم صديدي",
    "SYM14": "قيء وإسهال متكرر مستمر",
    "SYM15": "التهاب موضعي بالحلق مصحوب باحتقان أنفي",
    "SYM16": "ارتفاع طفيف في درجة حرارة الجسم",
    "SYM17": "طفح جلدي شروي معمّم وحكة شديدة",
    "SYM18": "دوخة دورانية شديدة أو نوبة شبه إغماء",
    "SYM19": "عطش شديد وجفاف اللسان مع رائحة أسيتون",
    "SYM20": "اضطراب حاد وتشوش في مجال الإبصار",
    "SYM21": "تعرق غزير وبارد مع شحوب بالبشرة",
    "SYM22": "قشعريرة واضطراب بمستوى الوعي والتنبه",
    "SYM23": "آلام عامة بالعضلات وخمول بدني عام",
    "SYM24": "ألم بطني ارتدادي حاد عند رفع اليد بالفحص",
}

RISK_AR = {
    "RF01": "ارتفاع ضغط الدم المزمن",
    "RF02": "مرض السكري من النوع الثاني",
    "RF03": "قصور الشريان التاجي المزمن",
    "RF04": "الربو الشعبي / الانسداد الرئوي المزمن",
    "RF05": "ضعف الجهاز المناعي",
    "RF06": "العلاج بمضادات التخثر (سيولة الدم)",
    "RF07": "تاريخ تحسسي حاد مسبق",
    "RF08": "العمر أكبر من أو يساوي 65 سنة",
}

DISPOSITION_AR = {
    "Immediate Life-Saving Intervention (Resuscitation Bay)": "تدخل فوري لإنقاذ الحياة (غرفة الإنعاش والطوارئ الحرجة)",
    "Urgent Emergency Care (High-Risk / Red-Flag Alert)": "رعاية طوارئ عاجلة (حالة عالية الخطورة / تنبيه أحمر)",
    "Emergency Department Priority Assessment": "تقييم ذو أولوية بقسم الطوارئ وفحوصات عاجلة",
    "ER Fast Track / Urgent Care Assessment": "مسار الفحص السريع بقسم الطوارئ / رعاية عاجلة",
    "Routine Outpatient Clinic Consultation": "استشارة روتينية بالعيادات الخارجية",
}

DEPT_AR = {
    "Cardiology / Cath Lab": "قسم القلب / وحدة القسطرة والعناية المركزة",
    "Neurology / Stroke Unit": "قسم المخ والأعصاب / وحدة السكتة الدماغية",
    "Resuscitation Bay / Allergy": "غرفة الإنعاش / وحدة الحساسية والحرجة",
    "Infectious Disease / ICU": "قسم الأمراض المعدية / العناية المركزة",
    "Critical Care / Sepsis Team": "وحدة الحالات الحرجة / فريق علاج الإنتان",
    "Endocrinology / Acute Care": "قسم الغدد الصماء / الرعاية الحادة",
    "Emergency Acute Care": "قسم طب الطوارئ / الرعاية الحادة",
    "Pulmonary Emergency": "طوارئ الأمراض الصدرية والرئوية",
    "Emergency Medicine": "قسم طب الطوارئ",
    "Respiratory / Pulmonology": "قسم الصدرية والجهاز التنفسي",
    "General Surgery": "قسم الجراحة العامة",
    "Internal Medicine": "قسم الباطنة العامة",
    "Outpatient Clinic": "العيادات الخارجية",
    "Outpatient / Fast Track": "العيادات الخارجية / الفحص السريع",
}

BODY_SYSTEM_AR = {
    "Cardiovascular": "القلب والأوعية الدموية",
    "Neurological": "الجهاز العصبي",
    "Respiratory": "الجهاز التنفسي",
    "Gastrointestinal": "الجهاز الهضمي",
    "Systemic": "جهازي / عام",
    "Immunological": "المناعة والحساسية",
    "Endocrine": "الغدد الصماء والتمثيل الغذائي",
}

TIMEFRAME_AR = {
    "Immediate (0 min)": "فوري الآن (0 دقيقة)",
    "Immediate (< 5 min)": "فوري (< 5 دقائق)",
    "Immediate (< 10 min)": "فوري (< 10 دقائق)",
    "Immediate (< 15 min)": "فوري (< 15 دقيقة)",
    "Within 15 min": "خلال 15 دقيقة",
    "Within 30 min": "خلال 30 دقيقة",
    "Within 60 min": "خلال 60 دقيقة",
    "Stat": "عاجل وفوري (Stat)",
    "Strict Prohibition": "حظر طبي صارم",
    "Clinical Caution": "تحذير سريري حذر",
    "Routine Clinic": "عيادة روتينية",
}

PROTOCOLS_AR = {
    "PROT01": "تخطيط قلب كهربائي فوري بـ 12 اتجاهاً خلال 10 دقائق وفتح خط وريدي",
    "PROT02": "فحص تروبونين قلبي عاجل، وتعداد دم كامل، ووظائف كلى، وأشعة سينية على الصدر",
    "PROT03": "يمنع منعاً باتاً خروج المريض للعيادات الخارجية أو تأخير رسم القلب لانتظار كشف الاستقبال",
    "PROT04": "تفعيل فريق كود السكتة الدماغية فوراً وعمل أشعة مقطعية عاجلة على المخ دون صبغة",
    "PROT05": "يمنع إعطاء سوائل فموية أو طعام أو مضادات تجلط قبل نفي النزيف الدماغي بالأشعة المقطعية",
    "PROT06": "تجهيز حقن إبينفرين (أدرينالين) عضلياً 0.3-0.5 مجم، وأكسجين عالي التدفق، وحقيبة مجرى التنفس",
    "PROT07": "بدء عزل تنفسي فوري، وسحب عينات دم للمزرعة، وبدء مضادات حيوية وريدية عاجلة واسعة المجال",
    "PROT08": "بدء حزمة الإنتان الأولى: قياس اللاكتات، ومزارع الدم، ومحاليل وريدية بلورية، ومضادات حيوية واسعة المجال",
    "PROT09": "فحص سكر الدم والكيتون الشعيري وغازات الدم، وبدء محاليل ملحية وريدية سريعة لتعويض الجفاف",
    "PROT10": "إعادة قياس الضغط بالذراعين، وفحص قاع العين، ورسم قلب، ووظائف كلى، وفحص تروبونين",
    "PROT11": "جلسات استنشاق موسعة للشعب الهوائية (فنتولين + أتروفنت) ومراقبة مستمرة لتشبع الأكسجين",
    "PROT12": "إبقاء المريض صائماً تماماً (NPO)، وصورة دم كاملة، وCRP، واستشارة جراحة عامة عاجلة وموجات فوق صوتية / أشعة مقطعية على البطن",
    "PROT13": "يمنع إعطاء مسكنات فموية أو ملينات قبل تقييم جراح الطوارئ لتجنب إخفاء الأعراض أو انفجار الزائدة",
    "PROT14": "عمل أشعة سينية على الصدر، وقياس تشبع الأكسجين، ومزارع بلغم ودم في حال وجود حمى",
    "PROT15": "علاج تعويض السوائل فموياً أو وريدياً وتقييم شوارد المصل ووظائف الكلى",
    "PROT16": "تقييم المريض في غرفة هادئة ومظلمة وإعطاء بروتوكول علاج الصداع النصفي غير الأفيوني الموجه",
    "PROT17": "إرشادات رعاية داعمة بالعيادات الخارجية، وتناول السوائل، وتعليمات علامات الخطورة للعودة فوراً",
}

# ==============================================================================
# PHYSIOLOGICAL VITALS EVALUATOR
# ==============================================================================
def eval_vital_status(param: str, value: float, is_ar: bool = False) -> tuple[str, str, str]:
    if param == "hr":
        if value < 50 or value > 125:
            return ("حرج", "#b91c1c", "#fef2f2") if is_ar else ("Critical", "#b91c1c", "#fef2f2")
        elif value < 60:
            return ("تباطؤ نبض", "#d97706", "#fffbeb") if is_ar else ("Brady", "#d97706", "#fffbeb")
        elif value > 100:
            return ("تسارع نبض", "#d97706", "#fffbeb") if is_ar else ("Tachy", "#d97706", "#fffbeb")
        return ("طبيعي", "#059669", "#ecfdf5") if is_ar else ("Normal", "#059669", "#ecfdf5")
    elif param == "bp":
        if value >= 180 or value < 90:
            return ("أزمة ضغط", "#b91c1c", "#fef2f2") if is_ar else ("Crisis", "#b91c1c", "#fef2f2")
        elif value >= 140:
            return ("مرحلة 2", "#ea580c", "#fff7ed") if is_ar else ("Stage 2", "#ea580c", "#fff7ed")
        elif value >= 120:
            return ("مرتفع", "#d97706", "#fffbeb") if is_ar else ("Elevated", "#d97706", "#fffbeb")
        return ("طبيعي", "#059669", "#ecfdf5") if is_ar else ("Normal", "#059669", "#ecfdf5")
    elif param == "spo2":
        if value < 90:
            return ("نقص أكسجين حاد", "#b91c1c", "#fef2f2") if is_ar else ("Hypoxic", "#b91c1c", "#fef2f2")
        elif value <= 94:
            return ("أكسجين منخفض", "#ea580c", "#fff7ed") if is_ar else ("Low O2", "#ea580c", "#fff7ed")
        return ("مثالي", "#059669", "#ecfdf5") if is_ar else ("Optimal", "#059669", "#ecfdf5")
    elif param == "temp":
        if value >= 38.5 or value < 35.5:
            return ("حمى شديدة", "#b91c1c", "#fef2f2") if is_ar else ("Fever", "#b91c1c", "#fef2f2")
        elif value > 37.5:
            return ("ارتفاع طفيف", "#d97706", "#fffbeb") if is_ar else ("Warm", "#d97706", "#fffbeb")
        return ("طبيعي", "#059669", "#ecfdf5") if is_ar else ("Normal", "#059669", "#ecfdf5")
    elif param == "rr":
        if value > 26 or value < 10:
            return ("ضيق تنفس حاد", "#b91c1c", "#fef2f2") if is_ar else ("Distress", "#b91c1c", "#fef2f2")
        elif value > 20:
            return ("تسارع تنفس", "#d97706", "#fffbeb") if is_ar else ("Tachypnea", "#d97706", "#fffbeb")
        return ("طبيعي", "#059669", "#ecfdf5") if is_ar else ("Normal", "#059669", "#ecfdf5")
    return ("طبيعي", "#059669", "#ecfdf5") if is_ar else ("Normal", "#059669", "#ecfdf5")

# ==============================================================================
# APP STATE: LANGUAGE & ACTIVE PATIENT
# ==============================================================================
if "lang" not in st.session_state:
    st.session_state.lang = "English"

is_ar = (st.session_state.lang == "العربية")
dir_attr = "rtl" if is_ar else "ltr"
font_family = "var(--font-ar)" if is_ar else "var(--font-ui)"

# ==============================================================================
# CLINICAL STYLING (SIDEBAR 100% REMOVED + PURE CSS CROSS)
# ==============================================================================
THEME_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Cairo:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
    --canvas: #f8fafc;
    --surface: #ffffff;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --brand-blue: #2563eb;
    --brand-blue-soft: #eff6ff;
    --brand-blue-border: #bfdbfe;
    
    --esi1: #dc2626;
    --esi2: #ea580c;
    --esi3: #d97706;
    --esi4: #059669;
    --esi5: #2563eb;
    
    --font-ui: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-ar: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
    --font-mono: 'JetBrains Mono', Consolas, monospace;
}}

/* COMPLETE AND TOTAL SIDEBAR REMOVAL */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
section[data-testid="stSidebar"],
button[data-testid="baseButton-headerNoPadding"],
div[data-testid="collapsedControl"] {{
    display: none !important;
}}

/* Base Page Layout */
html, body, [class*="css"], .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main, .main .block-container {{
    font-family: {font_family} !important;
    background-color: var(--canvas) !important;
    color: var(--text-primary) !important;
    direction: {dir_attr} !important;
}}

.main .block-container {{
    max-width: 100% !important;
    padding: 1.25rem 2rem 3rem 2rem !important;
}}

/* Top Navigation Bar with Inline Controls */
.top-nav {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 1rem;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}}
.brand-group {{
    display: flex;
    align-items: center;
    gap: 12px;
}}

/* PURE CSS WHITE MEDICAL CROSS (Immune to HTML sanitization) */
.brand-icon {{
    width: 38px;
    height: 38px;
    border-radius: 8px;
    background: #2563eb;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    position: relative;
}}
.brand-icon-cross {{
    position: relative;
    width: 18px;
    height: 18px;
    display: block;
}}
.brand-icon-cross::before, .brand-icon-cross::after {{
    content: "";
    position: absolute;
    background: #ffffff;
    border-radius: 2px;
}}
.brand-icon-cross::before {{
    top: 0;
    left: 7px;
    width: 4px;
    height: 18px;
}}
.brand-icon-cross::after {{
    top: 7px;
    left: 0;
    width: 18px;
    height: 4px;
}}

.brand-name {{
    font-size: 16px;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.2;
}}
.brand-desc {{
    font-size: 11.5px;
    color: var(--text-muted);
    margin-top: 2px;
}}

/* Knowledge Graph Mode Badge */
.kg-mode-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 600;
    background: #f1f5f9;
    border: 1px solid var(--border);
    color: var(--text-secondary);
    margin-top: 4px;
    width: fit-content;
}}
.dot-indicator {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #10b981;
}}

/* Patient Demographic Card */
.patient-card {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 1rem;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}}
.patient-meta-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
}}
.patient-user {{
    display: flex;
    align-items: center;
    gap: 12px;
}}
.patient-avatar {{
    width: 42px;
    height: 42px;
    border-radius: 50%;
    background: #eff6ff;
    border: 1.5px solid #bfdbfe;
    color: #2563eb;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 14px;
    flex-shrink: 0;
}}
.patient-title-text {{
    font-size: 17px;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
}}
.patient-sub-text {{
    font-size: 12px;
    color: var(--text-muted);
    margin-top: 2px;
}}
.complaint-quote {{
    font-size: 12.5px;
    color: var(--text-secondary);
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    max-width: 480px;
}}

/* Vitals Ribbon */
.vitals-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px;
    margin-top: 12px;
}}
.vital-item {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.vital-title {{
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--text-muted);
    letter-spacing: 0.3px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
}}
.vital-value {{
    font-family: var(--font-mono);
    font-size: 18px;
    font-weight: 800;
    color: var(--text-primary);
    margin: 3px 0;
}}
.vital-tag {{
    font-size: 10px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    width: fit-content;
    white-space: nowrap;
}}

/* Triage Disposition Hero Banner */
.triage-banner {{
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 1.25rem;
    border: 1px solid var(--border);
    background: #ffffff;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}}
.triage-tier-left {{
    display: flex;
    align-items: center;
    gap: 14px;
}}
.esi-badge-lg {{
    font-family: var(--font-mono);
    font-size: 22px;
    font-weight: 900;
    padding: 6px 14px;
    border-radius: 8px;
    color: #ffffff;
    white-space: nowrap;
    flex-shrink: 0;
}}
.esi-1-bg {{ background: var(--esi1); }}
.esi-2-bg {{ background: var(--esi2); }}
.esi-3-bg {{ background: var(--esi3); }}
.esi-4-bg {{ background: var(--esi4); }}
.esi-5-bg {{ background: var(--esi5); }}

.triage-headline {{
    font-size: 18px;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
}}
.triage-subtext {{
    font-size: 13px;
    color: var(--text-secondary);
    margin-top: 3px;
}}

.triage-wait-box {{
    text-align: inherit;
    min-width: 140px;
}}
.triage-wait-label {{
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--text-muted);
}}
.triage-wait-val {{
    font-family: var(--font-mono);
    font-size: 18px;
    font-weight: 800;
    color: var(--text-primary);
}}

/* Alert Strip */
.alert-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    width: 100%;
}}
.alert-chip-crit {{
    background: #fef2f2;
    border: 1px solid #fecaca;
    color: #991b1b;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
}}
.alert-chip-ok {{
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    color: #065f46;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
}}

/* Tabs Styling */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px !important;
    border-bottom: 1px solid var(--border) !important;
    background: transparent !important;
}}
.stTabs [data-baseweb="tab"] {{
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 8px 14px !important;
    border-radius: 6px !important;
    color: var(--text-muted) !important;
    background: transparent !important;
    white-space: nowrap !important;
}}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{
    color: var(--brand-blue) !important;
    background: var(--brand-blue-soft) !important;
    border: 1px solid var(--brand-blue-border) !important;
}}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* Clean Custom Table */
.pro-table-wrapper {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow-x: auto;
    margin: 12px 0 18px 0;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}}
.pro-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    text-align: inherit;
}}
.pro-table th {{
    background: #f1f5f9;
    color: var(--text-muted);
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
}}
.pro-table td {{
    padding: 11px 14px;
    border-bottom: 1px solid #f1f5f9;
    color: var(--text-secondary);
    vertical-align: middle;
}}
.pro-table tr:last-child td {{
    border-bottom: none;
}}
.pro-table tr:hover td {{
    background: #f8fafc;
}}

/* Clinical Order Cards */
.card-flat {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
}}
.order-contra {{
    border-left: 4px solid #dc2626;
    background: #fffafa;
}}
.order-action {{
    border-left: 4px solid #ea580c;
    background: #fffcf9;
}}
.order-diag {{
    border-left: 4px solid #2563eb;
    background: #f9fbff;
}}
[data-testid="stExpander"] .stMarkdown p {{
    color: #0f172a !important;
}}
[data-testid="InputInstructions"] {{
    display: none !important;
}}
</style>
"""

st.html(THEME_CSS)

def esc(val: object) -> str:
    return html.escape(str(val))

# ==============================================================================
# ENGINE SINGLETON & DATA LOADER
# ==============================================================================
@st.cache_resource
def get_triage_engine():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    return MedicalTriageEngine(
        uri=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        user=os.environ.get("NEO4J_USER", "neo4j"),
        password=os.environ.get("NEO4J_PASSWORD", "password123"),
        data_dir=data_dir,
    )

engine = get_triage_engine()
patients_map = engine.get_patients()
all_symptoms = engine.get_all_symptoms()
all_risks = engine.get_all_risk_factors()
patient_ids = list(patients_map.keys())

if "walkin_patients" not in st.session_state:
    st.session_state["walkin_patients"] = {}
if "active_pid" not in st.session_state:
    st.session_state["active_pid"] = patient_ids[0] if patient_ids else "P01"

all_patient_ids = patient_ids + list(st.session_state["walkin_patients"].keys())
if st.session_state["active_pid"] not in all_patient_ids:
    st.session_state["active_pid"] = all_patient_ids[0]

# Reverse symptom & risk name to Arabic lookup maps
SYM_NAME_TO_AR = {s["name"]: SYM_AR.get(sid, s["name"]) for sid, s in all_symptoms.items()}
RISK_NAME_TO_AR = {r["name"]: RISK_AR.get(rid, r["name"]) for rid, r in all_risks.items()}

AR_TO_EN_WORDS = {
    "أحمد": "Ahmed", "احمد": "Ahmed", "محمد": "Mohamed", "محمود": "Mahmoud",
    "نيهال": "Nehal", "نهال": "Nehal", "سارة": "Sara", "ساره": "Sara",
    "علي": "Ali", "خالد": "Khaled", "عمر": "Omar", "يوسف": "Youssef",
    "طارق": "Tarek", "كريم": "Kareem", "نورهان": "Nourhan", "سلمى": "Salma",
    "أمينة": "Amina", "امينة": "Amina", "امينه": "Amina", "حسن": "Hassan",
    "إبراهيم": "Ibrahim", "ابراهيم": "Ibrahim", "السيد": "El-Sayed",
    "فتحي": "Fathy", "نبيل": "Nabil", "عادل": "Adel", "منصور": "Mansour",
    "مصطفى": "Mostafa", "عبدالله": "Abdullah", "عبدالرحمن": "Abdelrahman",
    "فاطمة": "Fatma", "فاطمه": "Fatma", "مريم": "Mariam", "نور": "Nour",
    "هدى": "Hoda", "منى": "Mona", "ياسمين": "Yasmine", "آية": "Aya", "اية": "Aya",
}
AR_CHAR_MAP = {
    "ا": "a", "أ": "a", "إ": "e", "آ": "a", "ب": "b", "ت": "t", "ث": "th",
    "ج": "g", "ح": "h", "خ": "kh", "د": "d", "ذ": "z", "ر": "r", "ز": "z",
    "س": "s", "ش": "sh", "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "ع": "a",
    "غ": "gh", "ف": "f", "ق": "k", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ة": "a", "و": "o", "ي": "y", "ى": "a", "ئ": "e", "ؤ": "o", "ء": "",
}

def arabic_to_english_name(text: str) -> str:
    import re
    if not re.search(r"[\u0600-\u06FF]", text):
        return text
    out_words = []
    for word in text.strip().split():
        if word in AR_TO_EN_WORDS:
            out_words.append(AR_TO_EN_WORDS[word])
        else:
            translit = "".join(AR_CHAR_MAP.get(ch, ch) for ch in word)
            out_words.append(translit.capitalize() if translit else word)
    return " ".join(out_words)

def get_patient_display_name(pid: str, rec: dict, is_ar_mode: bool) -> str:
    if is_ar_mode:
        return PATIENTS_AR.get(pid, {}).get("name") or rec.get("name_ar") or rec.get("name", pid)
    raw_en = rec.get("name", pid)
    return arabic_to_english_name(raw_en)

def translate_cycle_ar(cycle_str: str) -> str:
    if cycle_str.startswith("Cycle "):
        return f"الدورة {cycle_str.split(' ', 1)[1]}"
    return cycle_str

def translate_rule_consequence_ar(text: str) -> str:
    import re
    exact_map = {
        "Assert HasRiskFactor(RF08: Age >= 65 Years) into Working Memory": "إثبات عامل خطورة (RF08: العمر ≥ 65 سنة) في الذاكرة العاملة",
        "Assert VitalAlert(SpO2, ESI-1 Critical Hypoxemia)": "إطلاق تنبيه حيوي حرج (نقص أكسجين حاد — ESI-1)",
        "Assert VitalAlert(SpO2, ESI-2 Emergent Hypoxia)": "إطلاق تنبيه حيوي (نقص أكسجين طارئ — ESI-2)",
        "Assert VitalAlert(SystolicBP, ESI-1 Shock Risk)": "إطلاق تنبيه حيوي حرج (هبوط ضغط / خطر صدمة — ESI-1)",
        "Assert VitalAlert(SystolicBP, ESI-2 Hypertensive Crisis)": "إطلاق تنبيه حيوي (أزمة ارتفاع ضغط دم — ESI-2)",
        "Assert VitalAlert(HeartRate, ESI-2 Arrhythmia Risk)": "إطلاق تنبيه حيوي (اضطراب حاد بمعدل النبض — ESI-2)",
        "Assert VitalAlert(SIRS, ESI-2 Sepsis Screen)": "إطلاق تنبيه حيوي (اشتباه التهاب جهازي SIRS — ESI-2)",
        "Assert VitalAlert(RespRate, ESI-2 Tachypnea)": "إطلاق تنبيه حيوي (تسارع شديد في التنفس — ESI-2)",
        "Assert BlockOutpatient & RequireMinESI(ESI-2)": "منع الخروج للعيادات الخارجية وفرض حد أدنى ESI-2",
        "Escalate minimum triage tier to ESI-2": "تصعيد الحد الأدنى لمستوى الفرز إلى ESI-2",
    }
    if text in exact_map:
        return exact_map[text]

    m = re.match(r"^Escalate patient minimum urgency floor to (ESI-\d)$", text)
    if m:
        return f"رفع الحد الأدنى لأولوية المريض إلى {m.group(1)}"

    m = re.match(r"^Derive RedFlagDetected\((.+)\) -> Escalate triage & block outpatient discharge$", text)
    if m:
        sname = SYM_NAME_TO_AR.get(m.group(1), m.group(1))
        return f"استنتاج علامة خطورة ({sname}) ← تصعيد الفرز ومنع العيادات الخارجية"

    m = re.match(r"^Activate hypothesis CandidateCondition\((.+)\) in Working Memory$", text)
    if m:
        cname = COND_NAME_MAP_AR.get(m.group(1), m.group(1))
        return f"تفعيل فرضية تشخيص مرشح ({cname}) في الذاكرة العاملة"

    m = re.match(r"^Amplify (.+) likelihood by \+(\d+) pts due to (.+)$", text)
    if m:
        cname = COND_NAME_MAP_AR.get(m.group(1), m.group(1))
        rname = RISK_NAME_TO_AR.get(m.group(3), m.group(3))
        return f"رفع احتمالية ({cname}) بمقدار +{m.group(2)} نقطة بسبب ({rname})"

    m = re.match(r"^Derive ScoredCondition\((.+) = (\d+%), (ESI-\d)\)$", text)
    if m:
        cname = COND_NAME_MAP_AR.get(m.group(1), m.group(1))
        return f"حساب درجة التشخيص ({cname} = {m.group(2)}، {m.group(3)})"

    m = re.match(r"^Suspect (.+) \[(ESI-\d)\] -> RequireMinESI\((ESI-\d)\)$", text)
    if m:
        cname = COND_NAME_MAP_AR.get(m.group(1), m.group(1))
        return f"اشتباه قوي بـ ({cname}) [{m.group(2)}] ← فرض حد أدنى {m.group(3)}"

    return text

@st.dialog("تسجيل مريض جديد في الطوارئ" if is_ar else "Register New Emergency Patient", width="large")
def open_add_patient_dialog():
    with st.form("add_patient_dialog_form", clear_on_submit=False):
        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns([1.15, 1.15, 0.65, 0.65])
        with r1_c1:
            new_name_en = st.text_input(
                "الاسم بالإنجليزية" if is_ar else "Patient Name (English)",
                value="",
                placeholder="مثال: Sara Ali" if is_ar else "e.g. Sara Ali",
            )
        with r1_c2:
            new_name_ar = st.text_input(
                "الاسم بالعربية (اختياري)" if is_ar else "Name in Arabic (Optional)",
                value="",
                placeholder="مثال: سارة علي" if is_ar else "e.g. سارة علي",
            )
        with r1_c3:
            new_age = st.number_input(
                "العمر" if is_ar else "Age",
                min_value=1,
                max_value=110,
                value=None,
                step=1,
                placeholder="35",
            )
        with r1_c4:
            new_gender = st.selectbox(
                "الجنس" if is_ar else "Gender",
                options=["Male", "Female"],
                index=None,
                placeholder="اختر" if is_ar else "Select",
                format_func=lambda g: ("ذكر" if g == "Male" else "أنثى") if is_ar else g,
            )

        new_complaint = st.text_input(
            "الشكوى الرئيسية" if is_ar else "Chief Complaint",
            value="",
            placeholder="مثال: ألم حاد بالصدر مع ضيق تنفس (اختياري)" if is_ar else "e.g. Chest pain with shortness of breath (optional)",
        )

        st.markdown(f"**{'العلامات الحيوية' if is_ar else 'Vital Signs'}**")
        v_c1, v_c2, v_c3 = st.columns(3)
        with v_c1:
            new_hr = st.number_input(
                "معدل النبض (bpm)" if is_ar else "Heart Rate (bpm)",
                min_value=20, max_value=220, value=None, step=1,
                placeholder="مثال: 85" if is_ar else "e.g. 85",
            )
            new_spo2 = st.number_input(
                "نسبة الأكسجين (%)" if is_ar else "SpO2 (%)",
                min_value=50, max_value=100, value=None, step=1,
                placeholder="مثال: 98" if is_ar else "e.g. 98",
            )
        with v_c2:
            new_bp_sys = st.number_input(
                "الضغط الانقباضي (mmHg)" if is_ar else "Systolic BP (mmHg)",
                min_value=50, max_value=260, value=None, step=1,
                placeholder="مثال: 120" if is_ar else "e.g. 120",
            )
            new_temp = st.number_input(
                "درجة الحرارة (°C)" if is_ar else "Temperature (°C)",
                min_value=34.0, max_value=43.0, value=None, step=0.1,
                placeholder="مثال: 37.0" if is_ar else "e.g. 37.0",
            )
        with v_c3:
            new_bp_dia = st.number_input(
                "الضغط الانبساطي (mmHg)" if is_ar else "Diastolic BP (mmHg)",
                min_value=30, max_value=160, value=None, step=1,
                placeholder="مثال: 80" if is_ar else "e.g. 80",
            )
            new_rr = st.number_input(
                "معدل التنفس (/min)" if is_ar else "Resp Rate (/min)",
                min_value=8, max_value=50, value=None, step=1,
                placeholder="مثال: 16" if is_ar else "e.g. 16",
            )

        new_syms = st.multiselect(
            "الأعراض الظاهرة" if is_ar else "Presenting Symptoms",
            options=list(all_symptoms.keys()),
            default=[],
            placeholder="اختر الأعراض..." if is_ar else "Select symptoms...",
            format_func=lambda sid: (
                f"{sid} — {SYM_AR.get(sid, all_symptoms[sid]['name'])} {'[علامة خطورة]' if all_symptoms[sid]['is_red_flag'] else ''}"
                if is_ar
                else f"{sid} — {all_symptoms[sid]['name']} {'[RED FLAG]' if all_symptoms[sid]['is_red_flag'] else ''}"
            ),
        )
        new_risks = st.multiselect(
            "عوامل الخطورة والأمراض المزمنة (اختياري)" if is_ar else "Risk Factors / Comorbidities (Optional)",
            options=list(all_risks.keys()),
            default=[],
            placeholder="اختر عوامل الخطورة..." if is_ar else "Select risk factors...",
            format_func=lambda rid: (
                f"{rid} — {RISK_AR.get(rid, all_risks[rid]['name'])}"
                if is_ar
                else f"{rid} — {all_risks[rid]['name']}"
            ),
        )

        submitted = st.form_submit_button(
            "حفظ وإضافة المريض" if is_ar else "Save & Register Patient",
            type="primary",
            use_container_width=True,
        )
        if submitted:
            missing = []
            if not new_name_en.strip() and not new_name_ar.strip():
                missing.append("الاسم بالإنجليزية" if is_ar else "Patient Name (English)")
            if new_age is None:
                missing.append("العمر" if is_ar else "Age")
            if new_gender is None:
                missing.append("الجنس" if is_ar else "Gender")
            if any(v is None for v in (new_hr, new_bp_sys, new_bp_dia, new_spo2, new_temp, new_rr)):
                missing.append("جميع العلامات الحيوية" if is_ar else "all Vital Signs")
            if not new_syms:
                missing.append("عرض واحد على الأقل" if is_ar else "at least 1 Symptom")

            if missing:
                st.error(
                    f"يرجى إدخال: {', '.join(missing)}"
                    if is_ar
                    else f"Please provide: {', '.join(missing)}"
                )
            else:
                final_en = arabic_to_english_name(new_name_en.strip() or new_name_ar.strip())
                final_ar = new_name_ar.strip()
                new_pid = engine.register_patient(
                    name=final_en,
                    name_ar=final_ar,
                    age=int(new_age),
                    gender=new_gender,
                    vitals={
                        "hr_bpm": int(new_hr),
                        "bp_sys": int(new_bp_sys),
                        "bp_dia": int(new_bp_dia),
                        "spo2_pct": int(new_spo2),
                        "temp_c": float(new_temp),
                        "rr_bpm": int(new_rr),
                    },
                    symptom_ids=new_syms,
                    risk_ids=new_risks,
                    chief_complaint=new_complaint.strip(),
                )
                disp = final_ar or final_en if is_ar else final_en
                st.session_state["pending_select_pid"] = new_pid
                st.session_state["patient_added_msg"] = (
                    f"تم تسجيل المريض ({new_pid} — {disp}) بنجاح وإضافته إلى القائمة!"
                    if is_ar
                    else f"Patient ({new_pid} — {disp}) registered and selected!"
                )
                st.rerun()


# ==============================================================================
# 1. TOP BAR: TITLE, KNOWLEDGE GRAPH STATUS, PATIENT SELECTOR & LANGUAGE TOGGLE
# ==============================================================================
col_brand, col_patient, col_add, col_lang = st.columns([1.55, 1.2, 0.55, 0.7], gap="small")

with col_brand:
    app_title = "نظام الفرز الطبي وتحديد أولويات الطوارئ" if is_ar else "Medical Triage & Emergency KBS"
    app_desc = "نظام دعم اتخاذ القرار السريري • IS438" if is_ar else "Clinical Decision Support System • IS438"
    
    kg_label = (
        ("قاعدة المعرفة: متصل مع Neo4j (Live)" if is_ar else "Knowledge Graph: Neo4j Bolt Live")
        if engine.mode == "LIVE_NEO4J"
        else ("قاعدة المعرفة: وضع الملفات المحلي (CSV)" if is_ar else "Knowledge Graph: Local Mode (CSV)")
    )
    
    st.html(
        f"""
        <div class="brand-group">
            <div class="brand-icon"><span class="brand-icon-cross"></span></div>
            <div>
                <div class="brand-name">{esc(app_title)}</div>
                <div class="brand-desc">{esc(app_desc)}</div>
                <div class="kg-mode-badge"><span class="dot-indicator"></span> {esc(kg_label)}</div>
            </div>
        </div>
        """
    )

def _format_patient_option(pid: str) -> str:
    if pid in st.session_state["walkin_patients"]:
        w = st.session_state["walkin_patients"][pid]
        w_tag = "حالة محاكاة مخصصة" if is_ar else "Walk-In Custom Case"
        return f"{pid} — {w['record']['name']} ({w_tag})"
    if is_ar:
        return f"{pid} — {PATIENTS_AR.get(pid, {}).get('name', patients_map[pid]['name'])}"
    return f"{pid} — {patients_map[pid]['name']}"

with col_patient:
    if "pending_select_pid" in st.session_state:
        st.session_state["selected_pid"] = st.session_state.pop("pending_select_pid")

    patient_label = "اختر سجل المريض" if is_ar else "Select Patient Record"
    selected_pid = st.selectbox(
        patient_label,
        options=all_patient_ids,
        key="selected_pid",
        format_func=lambda pid: (
            f"{pid} — {st.session_state['walkin_patients'][pid]['record']['name']}"
            if pid in st.session_state["walkin_patients"]
            else f"{pid} — {get_patient_display_name(pid, patients_map[pid], is_ar)}"
        ),
        label_visibility="collapsed",
    )
    st.session_state["active_pid"] = selected_pid

with col_add:
    if st.button("+ مريض جديد" if is_ar else "+ New Patient", use_container_width=True):
        open_add_patient_dialog()

with col_lang:
    lang_choice = st.segmented_control(
        "Language",
        options=["English", "العربية"],
        default=st.session_state.lang,
        label_visibility="collapsed",
    )
    if lang_choice and lang_choice != st.session_state.lang:
        st.session_state.lang = lang_choice
        st.rerun()

if "patient_added_msg" in st.session_state:
    st.success(st.session_state.pop("patient_added_msg"))

if selected_pid in st.session_state["walkin_patients"]:
    w_entry = st.session_state["walkin_patients"][selected_pid]
    pat_rec = w_entry["record"]
    pat_syms = list(w_entry["symptoms"])
    pat_risks = list(w_entry["risks"])
    trace = engine.evaluate_custom_case(
        patient_id=selected_pid,
        patient_name=pat_rec["name"],
        age=int(pat_rec["age"]),
        vitals=pat_rec,
        symptom_ids=pat_syms,
        risk_ids=pat_risks,
    )
else:
    pat_rec, pat_syms, pat_risks = engine.get_patient_case(selected_pid)
    trace = engine.evaluate_patient(selected_pid)

esi_color = ESI_METADATA[trace.triage_level]["color"]
esi_cls = f"esi-{trace.triage_level.split('-')[-1]}-bg"

# ==============================================================================
# 2. PATIENT EMR HEADER & VITALS RIBBON
# ==============================================================================
if selected_pid in st.session_state["walkin_patients"]:
    p_name = get_patient_display_name(selected_pid, pat_rec, is_ar)
    p_gender = ("ذكر" if pat_rec["gender"] in ("M", "Male", "ذكر") else "أنثى") if is_ar else pat_rec["gender"]
    p_complaint = pat_rec["chief_complaint"]
else:
    p_name = get_patient_display_name(selected_pid, pat_rec, is_ar)
    p_gender = PATIENTS_AR.get(selected_pid, {}).get("gender", "ذكر" if pat_rec["gender"] in ("M", "Male") else "أنثى") if is_ar else pat_rec["gender"]
    p_complaint = PATIENTS_AR.get(selected_pid, {}).get("complaint", pat_rec["chief_complaint"]) if is_ar else pat_rec["chief_complaint"]
p_initials = "".join([part[0] for part in pat_rec["name"].split()[:2]]).upper() or "PT"

# Physiological Vitals evaluation
hr_tag, hr_c, hr_bg = eval_vital_status("hr", float(pat_rec["hr_bpm"]), is_ar)
bp_tag, bp_c, bp_bg = eval_vital_status("bp", float(pat_rec["bp_sys"]), is_ar)
spo2_tag, spo2_c, spo2_bg = eval_vital_status("spo2", float(pat_rec["spo2_pct"]), is_ar)
temp_tag, temp_c, temp_bg = eval_vital_status("temp", float(pat_rec["temp_c"]), is_ar)
rr_tag, rr_c, rr_bg = eval_vital_status("rr", float(pat_rec["rr_bpm"]), is_ar)

lbl_mrn = "رقم الملف" if is_ar else "MRN"
lbl_age = "العمر" if is_ar else "Age"
lbl_sex = "الجنس" if is_ar else "Sex"
lbl_syms = "الأعراض" if is_ar else "Symptoms"
lbl_risks = "الأمراض المزمنة" if is_ar else "Comorbidities"
lbl_complaint = "الشكوى الرئيسية" if is_ar else "Chief Complaint"
lbl_years = "سنة" if is_ar else "yrs"

st.html(
    f"""
    <div class="patient-card">
        <div class="patient-meta-row">
            <div class="patient-user">
                <div class="patient-avatar">{p_initials}</div>
                <div>
                    <h2 class="patient-title-text">{esc(p_name)}</h2>
                    <div class="patient-sub-text">
                        {lbl_mrn}: <strong>#{esc(selected_pid)}</strong> &nbsp;•&nbsp; 
                        {lbl_age}: <strong>{esc(pat_rec["age"])} {lbl_years}</strong> &nbsp;•&nbsp; 
                        {lbl_sex}: <strong>{esc(p_gender)}</strong> &nbsp;•&nbsp; 
                        {lbl_syms}: <strong>{len(pat_syms)}</strong> &nbsp;•&nbsp; 
                        {lbl_risks}: <strong>{len(pat_risks)}</strong>
                    </div>
                </div>
            </div>
            <div class="complaint-quote">
                <strong>{lbl_complaint}:</strong> "{esc(p_complaint)}"
            </div>
        </div>
        
        <div class="vitals-grid">
            <div class="vital-item">
                <div class="vital-title"><span>{'معدل النبض' if is_ar else 'Heart Rate'}</span> <span class="vital-tag" style="background:{hr_bg};color:{hr_c};">{hr_tag}</span></div>
                <div class="vital-value">{esc(pat_rec["hr_bpm"])} <span style="font-size:11px;color:#64748b;">bpm</span></div>
            </div>
            <div class="vital-item">
                <div class="vital-title"><span>{'ضغط الدم' if is_ar else 'BP'}</span> <span class="vital-tag" style="background:{bp_bg};color:{bp_c};">{bp_tag}</span></div>
                <div class="vital-value">{esc(pat_rec["bp_sys"])}/{esc(pat_rec["bp_dia"])} <span style="font-size:11px;color:#64748b;">mmHg</span></div>
            </div>
            <div class="vital-item">
                <div class="vital-title"><span>{'الأكسجين' if is_ar else 'SpO2'}</span> <span class="vital-tag" style="background:{spo2_bg};color:{spo2_c};">{spo2_tag}</span></div>
                <div class="vital-value">{esc(pat_rec["spo2_pct"])}%</div>
            </div>
            <div class="vital-item">
                <div class="vital-title"><span>{'الحرارة' if is_ar else 'Temp'}</span> <span class="vital-tag" style="background:{temp_bg};color:{temp_c};">{temp_tag}</span></div>
                <div class="vital-value">{esc(pat_rec["temp_c"])}°C</div>
            </div>
            <div class="vital-item">
                <div class="vital-title"><span>{'التنفس' if is_ar else 'Resp Rate'}</span> <span class="vital-tag" style="background:{rr_bg};color:{rr_c};">{rr_tag}</span></div>
                <div class="vital-value">{esc(pat_rec["rr_bpm"])} <span style="font-size:11px;color:#64748b;">/min</span></div>
            </div>
        </div>
    </div>
    """
)

# ==============================================================================
# 3. TRIAGE VERDICT HERO BANNER
# ==============================================================================
alerts_html = []
for va in trace.vital_alerts:
    val_txt = f"{'مؤشر حيوي حرج' if is_ar else 'Vital'}: {esc(va['parameter'])} ({esc(va['threshold'])})"
    alerts_html.append(f'<span class="alert-chip-crit">{val_txt}</span>')
for rfa in trace.red_flag_alerts:
    rfa_name = SYM_AR.get(rfa["symptom_id"], rfa["symptom_name"]) if is_ar else rfa["symptom_name"]
    rfa_txt = f"{'علامة خطورة حمراء' if is_ar else 'Red Flag'}: {esc(rfa_name)}"
    alerts_html.append(f'<span class="alert-chip-crit">{rfa_txt}</span>')
if not alerts_html:
    ok_txt = 'العلامات الحيوية مستقرة • لا توجد مؤشرات خطورة طارئة' if is_ar else 'Vitals Stable • No Emergency Red Flags Detected'
    alerts_html.append(f'<span class="alert-chip-ok">{ok_txt}</span>')

urgency_title = ESI_AR.get(trace.triage_level, trace.urgency_label) if is_ar else trace.urgency_label
disposition_display = DISPOSITION_AR.get(trace.disposition, trace.disposition) if is_ar else trace.disposition
routing_display = DEPT_AR.get(trace.recommended_department, trace.recommended_department) if is_ar else trace.recommended_department

lbl_disposition = "التوجيه السريري" if is_ar else "Disposition"
lbl_routing = "القسم المستهدف" if is_ar else "Target Routing"
lbl_wait = "أقصى وقت انتظار آمن" if is_ar else "Max Safe Wait Time"
lbl_min = "دقيقة" if is_ar else "min"

st.html(
    f"""
    <div class="triage-banner" style="border-left: 5px solid {esi_color};">
        <div class="triage-tier-left">
            <div class="esi-badge-lg {esi_cls}">{esc(trace.triage_level)}</div>
            <div>
                <h3 class="triage-headline">{esc(urgency_title)}</h3>
                <div class="triage-subtext">{lbl_disposition}: <strong>{esc(disposition_display)}</strong> &nbsp;•&nbsp; {lbl_routing}: <strong>{esc(routing_display)}</strong></div>
            </div>
        </div>
        <div class="triage-wait-box">
            <div class="triage-wait-label">{lbl_wait}</div>
            <div class="triage-wait-val" style="color:{esi_color};">{"≤ " if trace.max_wait_minutes > 0 else ""}{trace.max_wait_minutes} {lbl_min}</div>
        </div>
        <div class="alert-strip">
            {"".join(alerts_html)}
        </div>
    </div>
    """
)

# ==============================================================================
# 4. TABS NAVIGATION
# ==============================================================================
tab_titles = (
    ["التشخيص التفريقي", "البروتوكولات السريرية", "مسار الاستدلال", "شبكة المعرفة", "محاكي الحالات"]
    if is_ar
    else ["Differential Diagnosis", "Clinical Protocols", "Inference Trace", "Knowledge Graph", "Simulator"]
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(tab_titles)

# ------------------------------------------------------------------------------
# TAB 1: DIFFERENTIAL DIAGNOSIS
# ------------------------------------------------------------------------------
with tab1:
    h_diff = "الحالات المشتبه بها وقوة أدلة شبكة المعرفة" if is_ar else "Suspected Conditions & Graph Evidence Ranking"
    st.markdown(f"#### {h_diff}")

    if trace.suspected_conditions:
        th_code = "الرمز" if is_ar else "Code"
        th_cond = "الحالة المرضية / التشخيص" if is_ar else "Condition / Diagnosis"
        th_esi = "مستوى ESI" if is_ar else "ESI Tier"
        th_evid = "قوة الأدلة" if is_ar else "Evidence"
        th_syms = "الأعراض المتطابقة" if is_ar else "Matched Symptoms"
        th_dept = "القسم المستهدف" if is_ar else "Target Unit"

        rows_html = []
        for c in trace.suspected_conditions:
            cond_display = COND_AR.get(c["condition_id"], c["name"]) if is_ar else c["name"]
            matched_syms = [SYM_NAME_TO_AR.get(s, s) if is_ar else s for s in c.get("matched_symptoms", [])]
            dept_display = DEPT_AR.get(c["department"], c["department"]) if is_ar else c["department"]
            ev_pct = int(c["confidence_score"])
            
            bar_color = "#dc2626" if ev_pct >= 75 else ("#ea580c" if ev_pct >= 50 else "#2563eb")
            esi_b = f'<span class="vital-tag" style="background:#f1f5f9;color:#0f172a;font-weight:700;">{esc(c["triage_level"])}</span>'

            rows_html.append(
                f"""<tr>
                    <td style="font-family:var(--font-mono);font-weight:700;color:#2563eb;">{esc(c["condition_id"])}</td>
                    <td><strong>{esc(cond_display)}</strong></td>
                    <td>{esi_b}</td>
                    <td style="width:160px;">
                        <div style="display:flex;align-items:center;gap:8px;">
                            <span style="font-family:var(--font-mono);font-weight:700;width:38px;">{ev_pct}%</span>
                            <div style="flex-grow:1;background:#e2e8f0;border-radius:9999px;height:7px;overflow:hidden;">
                                <div style="width:{min(100, ev_pct)}%;background:{bar_color};height:100%;"></div>
                            </div>
                        </div>
                    </td>
                    <td style="font-size:12px;">{esc(", ".join(matched_syms))}</td>
                    <td style="font-size:12px;">{esc(dept_display)}</td>
                </tr>"""
            )

        st.html(
            f"""<div class="pro-table-wrapper">
                <table class="pro-table">
                    <thead><tr>
                        <th>{th_code}</th>
                        <th>{th_cond}</th>
                        <th>{th_esi}</th>
                        <th>{th_evid}</th>
                        <th>{th_syms}</th>
                        <th>{th_dept}</th>
                    </tr></thead>
                    <tbody>{"".join(rows_html)}</tbody>
                </table>
            </div>"""
        )
    else:
        st.info("لا توجد حالات متطابقة في قاعدة المعرفة لهذا المزيج من الأعراض." if is_ar else "No matching clinical conditions found for current symptom presentation.")

    st.markdown("---")
    st.markdown(f"#### {'تصنيف الأعراض المسجلة للمريض' if is_ar else 'Presented Symptoms Classification'}")
    
    col_rf, col_std = st.columns(2)
    with col_rf:
        st.markdown(f"##### {'علامات الخطورة الحمراء' if is_ar else 'Critical Red Flags'}")
        rfs = [s for s in trace.presented_symptoms if s["is_red_flag"]]
        if rfs:
            for s in rfs:
                s_name = SYM_AR.get(s["symptom_id"], s["name"]) if is_ar else s["name"]
                sys_display = BODY_SYSTEM_AR.get(s["body_system"], s["body_system"]) if is_ar else s["body_system"]
                lbl_sys = "الجهاز" if is_ar else "System"
                lbl_weight = "الوزن" if is_ar else "Weight"
                st.html(
                    f'<div class="card-flat" style="border-left:3.5px solid #dc2626;padding:8px 12px;margin-bottom:6px;">'
                    f'<div style="font-weight:700;color:#991b1b;font-size:13px;">{esc(s_name)}</div>'
                    f'<div style="font-size:11px;color:#64748b;">{esc(s["symptom_id"])} • {lbl_sys}: {esc(sys_display)} • {lbl_weight}: {s["severity_weight"]}/5</div>'
                    f'</div>'
                )
        else:
            st.caption("لا توجد علامات خطورة حمراء مسجلة." if is_ar else "No red-flag symptom triggers present.")

    with col_std:
        st.markdown(f"##### {'الأعراض الاعتيادية' if is_ar else 'Standard Symptoms'}")
        stds = [s for s in trace.presented_symptoms if not s["is_red_flag"]]
        if stds:
            for s in stds:
                s_name = SYM_AR.get(s["symptom_id"], s["name"]) if is_ar else s["name"]
                sys_display = BODY_SYSTEM_AR.get(s["body_system"], s["body_system"]) if is_ar else s["body_system"]
                lbl_sys = "الجهاز" if is_ar else "System"
                lbl_weight = "الوزن" if is_ar else "Weight"
                st.html(
                    f'<div class="card-flat" style="border-left:3.5px solid #059669;padding:8px 12px;margin-bottom:6px;">'
                    f'<div style="font-weight:700;color:#065f46;font-size:13px;">{esc(s_name)}</div>'
                    f'<div style="font-size:11px;color:#64748b;">{esc(s["symptom_id"])} • {lbl_sys}: {esc(sys_display)} • {lbl_weight}: {s["severity_weight"]}/5</div>'
                    f'</div>'
                )
        else:
            st.caption("لا توجد أعراض اعتيادية مسجلة." if is_ar else "No standard symptoms reported.")

# ------------------------------------------------------------------------------
# TAB 2: CLINICAL PROTOCOLS & ORDERS
# ------------------------------------------------------------------------------
with tab2:
    st.markdown(f"#### {'البروتوكولات الطبية المعتمدة والمحظورات السريرية' if is_ar else 'Clinical Standing Orders & Safety Prohibitions'}")

    if trace.protocols:
        contra = [p for p in trace.protocols if p["action_type"] == "CONTRAINDICATION"]
        actions = [p for p in trace.protocols if p["action_type"] == "IMMEDIATE_INTERVENTION"]
        diags = [p for p in trace.protocols if p["action_type"] == "DIAGNOSTIC_WORKUP"]

        if contra:
            st.markdown(f"##### {'محظورات سريرية صارمة (يمنع إعطاؤها)' if is_ar else 'Strict Contraindications (Do Not Administer)'}")
            for p in contra:
                c_name = COND_NAME_MAP_AR.get(p["condition_name"], p["condition_name"]) if is_ar else p["condition_name"]
                inst_text = PROTOCOLS_AR.get(p["protocol_id"], p["instruction"]) if is_ar else p["instruction"]
                time_lbl = TIMEFRAME_AR.get(p["timeframe"], p["timeframe"]) if is_ar else p["timeframe"]
                st.html(
                    f'<div class="card-flat order-contra">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<strong style="color:#b91c1c;font-size:13.5px;">{esc(inst_text)}</strong>'
                    f'<span style="font-family:var(--font-mono);font-size:11px;background:#fee2e2;color:#991b1b;padding:2px 6px;border-radius:4px;">{esc(p["protocol_id"])}</span>'
                    f'</div>'
                    f'<div style="font-size:12px;color:#7f1d1d;margin-top:3px;">{"الحالة المرتبطة" if is_ar else "Condition"}: <strong>{esc(c_name)}</strong> • {esc(time_lbl)}</div>'
                    f'</div>'
                )

        if actions:
            st.markdown(f"##### {'تدخلات سريرية فورية عند السرير' if is_ar else 'Immediate Bedside Interventions'}")
            for p in actions:
                c_name = COND_NAME_MAP_AR.get(p["condition_name"], p["condition_name"]) if is_ar else p["condition_name"]
                inst_text = PROTOCOLS_AR.get(p["protocol_id"], p["instruction"]) if is_ar else p["instruction"]
                time_lbl = TIMEFRAME_AR.get(p["timeframe"], p["timeframe"]) if is_ar else p["timeframe"]
                st.html(
                    f'<div class="card-flat order-action">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<strong style="color:#9a3412;font-size:13.5px;">{esc(inst_text)}</strong>'
                    f'<span style="font-family:var(--font-mono);font-size:11px;background:#ffedd5;color:#9a3412;padding:2px 6px;border-radius:4px;">{esc(time_lbl)}</span>'
                    f'</div>'
                    f'<div style="font-size:12px;color:#7c2d12;margin-top:3px;">{"الحالة" if is_ar else "Condition"}: <strong>{esc(c_name)}</strong> • {esc(p["protocol_id"])}</div>'
                    f'</div>'
                )

        if diags:
            st.markdown(f"##### {'فحوصات تشخيصية وتحاليل معملية' if is_ar else 'Diagnostic Workups & Laboratory Assays'}")
            for p in diags:
                c_name = COND_NAME_MAP_AR.get(p["condition_name"], p["condition_name"]) if is_ar else p["condition_name"]
                inst_text = PROTOCOLS_AR.get(p["protocol_id"], p["instruction"]) if is_ar else p["instruction"]
                time_lbl = TIMEFRAME_AR.get(p["timeframe"], p["timeframe"]) if is_ar else p["timeframe"]
                st.html(
                    f'<div class="card-flat order-diag">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<strong style="color:#1e40af;font-size:13.5px;">{esc(inst_text)}</strong>'
                    f'<span style="font-family:var(--font-mono);font-size:11px;background:#eff6ff;color:#1e40af;padding:2px 6px;border-radius:4px;">{esc(time_lbl)}</span>'
                    f'</div>'
                    f'<div style="font-size:12px;color:#475569;margin-top:3px;">{"المؤشر السريري" if is_ar else "Indication"}: <strong>{esc(c_name)}</strong> • {esc(p["protocol_id"])}</div>'
                    f'</div>'
                )
    else:
        st.info("رعاية داعمة قياسية في العيادة الخارجية. لا توجد بروتوكولات طوارئ مطلوبة." if is_ar else "Standard outpatient supportive care. No emergency protocols required.")

# ------------------------------------------------------------------------------
# TAB 3: INFERENCE TRACE (XAI)
# ------------------------------------------------------------------------------
with tab3:
    st.markdown(f"#### {'مسار التدقيق لمحرك الاستدلال الأمامي المنطقي' if is_ar else 'Deductive Forward-Chaining Audit Trail'}")

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("دورات التنفيذ" if is_ar else "Execution Cycles", f"{trace.inference_cycles}", "وصول لحالة الاستقرار" if is_ar else "Saturation Reached")
    col_m2.metric("حقائق الذاكرة العاملة" if is_ar else "Working Memory Facts", f"{trace.working_memory_size}", "قواعد أساسية ومستنتجة" if is_ar else "Base + Derived")
    col_m3.metric("القواعد المفعلة" if is_ar else "Fired Rules", f"{len(trace.fired_rules)}", "استدلال منطقي" if is_ar else "Modus Ponens")

    st.markdown(f"##### {'النتائج المنطقية للتدقيق السريري' if is_ar else 'Clinical Audit Rationale'}")
    th_m = "معيار التقييم" if is_ar else "Evaluation Metric"
    th_f = "النتيجة السريرية" if is_ar else "Clinical Reasoning Finding"
    th_s = "الحالة" if is_ar else "Status"

    aud_rows = []
    for a in trace.audit_summary:
        m_txt = a["metric"]
        f_txt = a["finding"]
        s_txt = a["status"]
        if is_ar:
            if m_txt == "Triage Decision":
                m_txt = "قرار الفرز النهائي"
                f_txt = f"يتطلب تدخلاً طبياً عاجلاً وفورياً ({urgency_title}) بعد {trace.inference_cycles} دورات استدلال." if "URGENT" in f_txt else f"رعاية عادية مناسبة للعيادات الخارجية بعد {trace.inference_cycles} دورات استدلال."
            elif m_txt == "Red-Flag Symptoms":
                m_txt = "علامات الخطورة الحمراء"
                f_txt = f"استنتج محرك الاستدلال علامات خطورة حمراء لـ {len(trace.red_flag_alerts)} عرض(أعراض). تم منع الخروج للعيادات الخارجية." if len(trace.red_flag_alerts) > 0 else "لم يتم رصد أي علامات خطورة حمراء."
            elif m_txt == "Vital Signs Status":
                m_txt = "حالة المؤشرات الحيوية"
                f_txt = "تم استنتاج عدم استقرار فسيولوجي في المؤشرات الحيوية للمريض." if "instability" in f_txt.lower() else "العلامات الحيوية ضمن الحدود الآمنة المستقرة."
            elif m_txt == "Primary Differential":
                m_txt = "التشخيص الأولي المرجّح"
                top_name = COND_AR.get(trace.suspected_conditions[0]["condition_id"], trace.suspected_conditions[0]["name"]) if trace.suspected_conditions else ""
                top_dept = DEPT_AR.get(trace.recommended_department, trace.recommended_department)
                f_txt = f"التشخيص الأكثر ترجيحاً: {top_name} (أدلة {trace.suspected_conditions[0]['confidence_score']:.0f}%) -> التوجيه إلى {top_dept}."
        
        aud_rows.append(
            f"""<tr>
                <td style="font-weight:700;">{esc(m_txt)}</td>
                <td>{esc(f_txt)}</td>
                <td><span class="vital-tag" style="background:#f1f5f9;color:#0f172a;">{esc(s_txt)}</span></td>
            </tr>"""
        )

    st.html(
        f"""<div class="pro-table-wrapper">
            <table class="pro-table">
                <thead><tr><th>{th_m}</th><th>{th_f}</th><th>{th_s}</th></tr></thead>
                <tbody>{"".join(aud_rows)}</tbody>
            </table>
        </div>"""
    )

    st.markdown(f"##### {'سجل القواعد الصورية التي تم تنفيذها' if is_ar else 'Production Rules Evaluated'}")
    th_r = "معرف القاعدة" if is_ar else "Rule ID"
    th_cy = "الدورة" if is_ar else "Cycle"
    th_if = "المقدمة المنطقية (IF)" if is_ar else "Premise (IF)"
    th_then = "النتيجة المستنتجة (THEN)" if is_ar else "Consequence (THEN)"

    rules_rows = []
    for r in trace.fired_rules:
        cycle_disp = translate_cycle_ar(r.get("cycle", "Cycle 1")) if is_ar else r.get("cycle", "Cycle 1")
        cons_disp = translate_rule_consequence_ar(r["consequence"]) if is_ar else r["consequence"]
        rules_rows.append(
            f"""<tr>
                <td style="font-family:var(--font-mono);font-weight:700;color:#2563eb;">{esc(r["rule_id"])}</td>
                <td><span class="vital-tag" style="background:#eff6ff;color:#1d4ed8;">{esc(cycle_disp)}</span></td>
                <td><code style="font-family:var(--font-mono);font-size:11.5px;color:#0f172a;background:#f1f5f9;padding:2px 6px;border-radius:4px;">{esc(r["formal_logic"])}</code></td>
                <td style="font-weight:600;">{esc(cons_disp)}</td>
            </tr>"""
        )

    st.html(
        f"""<div class="pro-table-wrapper">
            <table class="pro-table">
                <thead><tr><th>{th_r}</th><th>{th_cy}</th><th>{th_if}</th><th>{th_then}</th></tr></thead>
                <tbody>{"".join(rules_rows)}</tbody>
            </table>
        </div>"""
    )

def render_triage_knowledge_graph(
    target_trace,
    target_pid: str,
    target_name: str,
    target_rec: dict,
    ar_mode: bool,
    key_prefix: str = "main",
    height_px: int = 560,
):
    """Render interactive 360-deg free-drag PyVis Knowledge Graph for any patient trace."""
    p_lbl = "المريض" if ar_mode else "Patient"
    rf_lbl = "عرض خطورة" if ar_mode else "Red-Flag Symptom"
    std_lbl = "عرض اعتيادي" if ar_mode else "Standard Symptom"
    risk_lbl = "عامل خطورة" if ar_mode else "Risk Factor"
    cond_lbl = "حالة مرضية" if ar_mode else "Condition"
    proto_lbl = "بروتوكول علاجي" if ar_mode else "Clinical Protocol"

    kg_ctrl1, kg_ctrl2, kg_ctrl3 = st.columns(3)
    with kg_ctrl1:
        kg_show_edges = st.checkbox("إظهار مسميات العلاقات" if ar_mode else "Show Edge Labels", value=True, key=f"{key_prefix}_kg_edge_lbls")
    with kg_ctrl2:
        kg_show_protos = st.checkbox("إظهار طبقة البروتوكولات" if ar_mode else "Include Clinical Protocols", value=(key_prefix == "sim"), key=f"{key_prefix}_kg_protos")
    with kg_ctrl3:
        kg_physics = st.checkbox("تنافر تلقائي لفك التشابك" if ar_mode else "Auto-Repulsion Physics", value=False, key=f"{key_prefix}_kg_physics")

    proto_legend_html = f'<span><span style="color:#0284c7;">■</span> <strong>{proto_lbl}</strong></span>' if kg_show_protos else ""
    st.html(
        f"""
        <div style="display:flex;flex-wrap:wrap;gap:14px;font-size:12px;background:#ffffff;border:1px solid #e2e8f0;padding:8px 14px;border-radius:6px;margin-bottom:10px;align-items:center;">
            <span><span style="color:#2563eb;">●</span> <strong>{p_lbl}</strong></span>
            <span><span style="color:#dc2626;">●</span> <strong>{rf_lbl}</strong></span>
            <span><span style="color:#059669;">●</span> <strong>{std_lbl}</strong></span>
            <span><span style="color:#d97706;">▲</span> <strong>{risk_lbl}</strong></span>
            <span><span style="color:#7c3aed;">■</span> <strong>{cond_lbl}</strong></span>
            {proto_legend_html}
        </div>
        """
    )

    try:
        from pyvis.network import Network

        net = Network(height=f"{height_px}px", width="100%", bgcolor="#fcfdff", font_color="#0f172a")
        physics_cfg = (
            """
            "physics": {
              "enabled": true,
              "solver": "repulsion",
              "repulsion": {
                "nodeDistance": 250,
                "centralGravity": 0.08,
                "springLength": 230,
                "springConstant": 0.03,
                "damping": 0.25
              },
              "stabilization": { "enabled": true, "iterations": 120 }
            }
            """
            if kg_physics
            else '"physics": { "enabled": false }'
        )

        net.set_options(f"""
        {{
          "layout": {{
            "improvedLayout": false,
            "hierarchical": {{ "enabled": false }}
          }},
          {physics_cfg},
          "interaction": {{
            "dragNodes": true,
            "zoomView": true,
            "dragView": true,
            "hover": true,
            "multiselect": true,
            "tooltipDelay": 100
          }},
          "nodes": {{
            "borderWidth": 2,
            "borderWidthSelected": 3,
            "shadow": {{
              "enabled": true,
              "color": "rgba(15, 23, 42, 0.08)",
              "size": 8,
              "x": 0,
              "y": 2
            }}
          }},
          "edges": {{
            "smooth": {{
              "type": "curvedCW",
              "roundness": 0.16
            }},
            "arrows": {{ "to": {{ "enabled": true, "scaleFactor": 0.7 }} }},
            "font": {{
              "size": 10,
              "face": "JetBrains Mono, Cairo, sans-serif",
              "color": "#475569",
              "background": "#fcfdff",
              "strokeWidth": 0,
              "align": "middle"
            }},
            "selectionWidth": 2.5
          }}
        }}
        """)

        def _cy(idx: int, total: int, step: int = 105) -> int:
            return int((idx - (total - 1) / 2.0) * step)

        x_pat = -480
        x_mid = -150
        x_cond = 210
        x_proto = 560

        p_node = f"pat_{target_pid}"
        net.add_node(
            p_node,
            label=f"{target_name}\n({target_pid})",
            title=f"Patient: {target_name} | HR: {target_rec['hr_bpm']} | SpO2: {target_rec['spo2_pct']}%",
            x=x_pat,
            y=0,
            color={"background": "#2563eb", "border": "#1d4ed8"},
            size=26,
            shape="dot",
            font={"color": "#0f172a", "size": 13, "bold": True},
        )

        edge_font = {"color": "#1e293b", "size": 10, "background": "#fcfdff", "strokeWidth": 2, "strokeColor": "#fcfdff"}

        mid_nodes = [("SYM", s) for s in target_trace.presented_symptoms] + [("RISK", rf) for rf in target_trace.active_risk_factors]
        for idx, (kind, obj) in enumerate(mid_nodes):
            y_pos = _cy(idx, len(mid_nodes), step=105)
            if kind == "SYM":
                s = obj
                s_node = f"sym_{s['symptom_id']}"
                s_col = "#dc2626" if s["is_red_flag"] else "#059669"
                s_label = SYM_AR.get(s["symptom_id"], s["name"]) if ar_mode else s["name"]
                edge_lbl = ("يعاني من" if ar_mode else "PRESENTS") if kg_show_edges else ""
                net.add_node(
                    s_node,
                    label=s_label,
                    title=f"{s['body_system']} | Red Flag: {s['is_red_flag']} | Weight: {s['severity_weight']}/5",
                    x=x_mid,
                    y=y_pos,
                    color={"background": s_col, "border": s_col},
                    size=18,
                    shape="dot",
                    font={"color": s_col, "size": 11, "bold": s["is_red_flag"]},
                )
                net.add_edge(p_node, s_node, label=edge_lbl, title="PRESENTS_SYMPTOM", color=s_col, width=2, font=edge_font)
            else:
                rf = obj
                r_node = f"rf_{rf['risk_id']}"
                r_label = RISK_AR.get(rf["risk_id"], rf["name"]) if ar_mode else rf["name"]
                edge_lbl = ("عامل خطورة" if ar_mode else "HAS_RISK") if kg_show_edges else ""
                net.add_node(
                    r_node,
                    label=r_label,
                    title=rf["escalation_note"],
                    x=x_mid,
                    y=y_pos,
                    color={"background": "#d97706", "border": "#b45309"},
                    size=18,
                    shape="triangle",
                    font={"color": "#b45309", "size": 11},
                )
                net.add_edge(p_node, r_node, label=edge_lbl, title="HAS_RISK_FACTOR", color="#d97706", width=1.8, dashes=True, font=edge_font)

        top_conds = target_trace.suspected_conditions[:4]
        for idx, c in enumerate(top_conds):
            c_node = f"cond_{c['condition_id']}"
            c_label = COND_AR.get(c["condition_id"], c["name"]) if ar_mode else c["name"]
            net.add_node(
                c_node,
                label=f"{c_label}\n[{c['triage_level']} • {c['confidence_score']:.0f}%]",
                title=c["clinical_summary"],
                x=x_cond,
                y=_cy(idx, len(top_conds), step=135),
                color={"background": "#7c3aed", "border": "#5b21b6"},
                size=22,
                shape="box",
                margin=10,
                shapeProperties={"borderRadius": 8},
                font={"color": "#ffffff", "size": 11, "bold": True},
            )
            ind_lbl = ("يشير إلى" if ar_mode else "INDICATES") if kg_show_edges else ""
            for s in target_trace.presented_symptoms:
                if s["name"] in c["matched_symptoms"]:
                    net.add_edge(f"sym_{s['symptom_id']}", c_node, label=ind_lbl, title="INDICATES", color="#7c3aed", width=1.6, font=edge_font)
            for esc_item in target_trace.risk_escalations:
                if esc_item["condition_id"] == c["condition_id"]:
                    esc_lbl = (f"يضاعف +{esc_item['points']}" if ar_mode else f"ESCALATES +{esc_item['points']}") if kg_show_edges else ""
                    net.add_edge(f"rf_{esc_item['risk_id']}", c_node, label=esc_lbl, title=esc_item["rationale"], color="#d97706", width=1.8, dashes=True, font=edge_font)

        if kg_show_protos and target_trace.protocols:
            cond_name_to_id = {c["name"]: c["condition_id"] for c in top_conds}
            shown_protos = target_trace.protocols[:5]
            for idx, p in enumerate(shown_protos):
                p_id_node = f"proto_{p['protocol_id']}"
                is_contra = p["action_type"] == "CONTRAINDICATION"
                p_col = "#dc2626" if is_contra else "#0284c7"
                p_bg = "#fef2f2" if is_contra else "#f0f9ff"
                p_fg = "#991b1b" if is_contra else "#0c4a6e"
                raw_instr = PROTOCOLS_AR.get(p["protocol_id"], p["instruction"]) if ar_mode else p["instruction"]
                short_instr = raw_instr[:38] + ("..." if len(raw_instr) > 38 else "")
                net.add_node(
                    p_id_node,
                    label=f"{p['protocol_id']}\n{short_instr}",
                    title=raw_instr,
                    x=x_proto,
                    y=_cy(idx, len(shown_protos), step=115),
                    color={"background": p_bg, "border": p_col},
                    shape="box",
                    margin=8,
                    shapeProperties={"borderRadius": 8},
                    font={"color": p_fg, "size": 10.5, "bold": is_contra},
                )
                parent_cid = cond_name_to_id.get(p["condition_name"])
                if parent_cid:
                    plbl = (("ممنوع" if is_contra else "إجراء") if ar_mode else ("CONTRAINDICATED" if is_contra else "PROTOCOL")) if kg_show_edges else ""
                    net.add_edge(f"cond_{parent_cid}", p_id_node, label=plbl, title=p["action_type"], color=p_col, width=1.6, dashes=[4, 4] if is_contra else False, font=edge_font)

        graph_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"graph_triage_{key_prefix}.html")
        net.save_graph(graph_path)
        with open(graph_path, "r", encoding="utf-8") as f:
            gh = f.read()

        hint_txt = "اسحب أي عقدة بحرية 360°" if ar_mode else "Drag any node freely in 360°"
        fit_lbl = "توسيط" if ar_mode else "Fit View"
        rst_lbl = "إعادة الترتيب" if ar_mode else "Reset Layout"

        fit_js = f"""
<style>
  html, body {{
    background-color: #fcfdff !important;
    background-image: radial-gradient(rgba(15, 23, 42, 0.05) 1px, transparent 1px);
    background-size: 20px 20px;
    margin: 0;
    padding: 0;
    overflow: hidden;
    font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif;
  }}
  .kg-toolbar {{
    position: fixed;
    top: 10px;
    right: 10px;
    z-index: 999;
    display: flex;
    align-items: center;
    gap: 4px;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(6px);
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 4px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
  }}
  .kg-hint {{
    font-size: 11px;
    color: #64748b;
    padding: 0 8px;
    border-right: 1px solid #e2e8f0;
  }}
  .kg-btn {{
    border: 1px solid transparent;
    background: transparent;
    color: #334155;
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 6px;
    cursor: pointer;
  }}
  .kg-btn:hover {{ background: #eff6ff; color: #0284c7; }}
</style>
<div class="kg-toolbar">
  <span class="kg-hint">{hint_txt}</span>
  <button class="kg-btn" onclick="kgZoom(1.22)">+</button>
  <button class="kg-btn" onclick="kgZoom(0.82)">-</button>
  <button class="kg-btn" onclick="kgFit()">{fit_lbl}</button>
  <button class="kg-btn" onclick="kgReset()">{rst_lbl}</button>
</div>
<script>
var initialPositions = null;
function kgCapture(){{
  if(!initialPositions && typeof network!=="undefined" && network!==null){{
    initialPositions = network.getPositions();
  }}
}}
function kgFit(){{
  if(typeof network!=="undefined"&&network!==null){{
    var el=document.getElementById("mynetwork");
    if(el&&el.clientWidth>50&&el.clientHeight>50){{
      kgCapture();
      network.redraw();
      network.fit({{animation:{{duration:240,easingFunction:"easeInOutQuad"}}}});
    }}
  }}
}}
function kgZoom(f){{
  if(typeof network!=="undefined"&&network!==null){{
    network.moveTo({{scale: network.getScale()*f, animation:{{duration:180,easingFunction:"easeInOutQuad"}}}});
  }}
}}
function kgReset(){{
  if(typeof network!=="undefined"&&network!==null&&initialPositions){{
    Object.keys(initialPositions).forEach(function(id){{
      network.moveNode(id, initialPositions[id].x, initialPositions[id].y);
    }});
    setTimeout(kgFit, 60);
  }}
}}
(function(){{
  var c=setInterval(function(){{
    if(typeof network!=="undefined"&&network!==null){{
      clearInterval(c);
      kgFit();
      var el=document.getElementById("mynetwork");
      if(el&&typeof ResizeObserver!=="undefined"){{
        new ResizeObserver(function(){{ setTimeout(kgFit, 60); }}).observe(el);
      }}
      if(el&&typeof IntersectionObserver!=="undefined"){{
        new IntersectionObserver(function(entries){{
          if(entries[0]&&entries[0].isIntersecting){{ setTimeout(kgFit, 80); }}
        }}).observe(el);
      }}
      window.addEventListener("resize", function(){{ setTimeout(kgFit, 60); }});
    }}
  }}, 80);
}})();
</script>
"""
        gh = gh.replace("<body>", "<body>")
        gh = gh.replace("</body>", fit_js + "</body>")
        components.html(gh, height=height_px + 20)
    except Exception as e:
        st.warning(f"Unable to render graph: {e}")


def render_clinical_sbar_section(
    target_trace,
    target_pid: str,
    target_name: str,
    target_gender: str,
    target_age: int,
    target_complaint: str,
    target_rec: dict,
    ar_mode: bool,
    key_prefix: str = "main",
):
    """Render structured visual ISBAR handoff cards with one-click Copy, .txt download, and .json export."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    esi_col = ESI_METADATA[target_trace.triage_level]["color"]
    top_cond = target_trace.suspected_conditions[0] if target_trace.suspected_conditions else None
    top_cond_conf = top_cond["confidence_score"] if top_cond else 0.0

    hr_t, _, _ = eval_vital_status("hr", float(target_rec["hr_bpm"]), ar_mode)
    bp_t, _, _ = eval_vital_status("bp", float(target_rec["bp_sys"]), ar_mode)
    sp_t, _, _ = eval_vital_status("spo2", float(target_rec["spo2_pct"]), ar_mode)
    tp_t, _, _ = eval_vital_status("temp", float(target_rec["temp_c"]), ar_mode)
    rr_t, _, _ = eval_vital_status("rr", float(target_rec["rr_bpm"]), ar_mode)

    if ar_mode:
        syms_disp = [SYM_NAME_TO_AR.get(s["name"], s["name"]) for s in target_trace.presented_symptoms]
        risks_disp = [RISK_AR.get(rf["risk_id"], rf["name"]) for rf in target_trace.active_risk_factors]
        top_cond_disp = COND_AR.get(top_cond["condition_id"], top_cond["name"]) if top_cond else "تقييم سريري عام"
        dept_disp = DEPT_AR.get(target_trace.recommended_department, target_trace.recommended_department)
        disp_disp = DISPOSITION_AR.get(target_trace.disposition, target_trace.disposition)
        urg_disp = ESI_AR.get(target_trace.triage_level, target_trace.urgency_label)
        proto_items = [
            (
                p["protocol_id"],
                p["action_type"],
                TIMEFRAME_AR.get(p["timeframe"], p["timeframe"]),
                PROTOCOLS_AR.get(p["protocol_id"], p["instruction"]),
            )
            for p in target_trace.protocols
        ]
        proto_lines = [f"- [{tf}] {instr}" for _, _, tf, instr in proto_items] if proto_items else ["- استشارة روتينية بالعيادات الخارجية."]

        sbar_text = f"""================================================================================
تقرير التسليم السريري للحالات الطارئة (نموذج ISBAR) | نظام الفرز الذكي IS438
================================================================================
رقم الملف: {target_pid}
الاسم: {target_name} | العمر: {target_age} سنة | الجنس: {target_gender}
توقيت التسجيل: {now_str}

[I] التعريف بالحالة (IDENTIFICATION):
المريض {target_name}، يبلغ من العمر {target_age} سنة، بقسم الطوارئ.

[S] الموقف الحالي (SITUATION):
- تصنيف الفرز المعتمد: {target_trace.triage_level} ({urg_disp})
- أقصى وقت انتظار آمن: {target_trace.max_wait_minutes} دقيقة
- القسم الطبي المستهدف: {dept_disp}
- التوجيه السريري: {disp_disp}

[B] الخلفية المرضية (BACKGROUND):
- الشكوى الرئيسية: "{target_complaint}"
- الأعراض المسجلة ({len(syms_disp)}): {', '.join(syms_disp) if syms_disp else 'لا توجد أعراض محددة'}
- الأمراض المزمنة النشطة ({len(risks_disp)}): {', '.join(risks_disp) if risks_disp else 'لا توجد'}

[A] التقييم السريري والفسيولوجي (ASSESSMENT):
- العلامات الحيوية: النبض {target_rec['hr_bpm']} نبضة/دقيقة ({hr_t}) | الضغط {target_rec['bp_sys']}/{target_rec.get('bp_dia', 80)} ملم زئبق ({bp_t}) | الأكسجين {target_rec['spo2_pct']}% ({sp_t}) | الحرارة {target_rec['temp_c']} °C ({tp_t}) | التنفس {target_rec['rr_bpm']} /دقيقة ({rr_t})
- التشخيص المرجّح الأول: {top_cond_disp} (قوة الأدلة: {top_cond_conf:.0f}%)
- علامات الخطورة الحمراء: {len(target_trace.red_flag_alerts)} علامات مرصودة
- الاستدلال المنطقي: {target_trace.inference_cycles} دورات • {len(target_trace.fired_rules)} قاعدة صورية مفعّلة

[R] التوصيات والبروتوكولات الفورية (RECOMMENDATION):
{chr(10).join(proto_lines)}
================================================================================"""
    else:
        syms_disp = [s["name"] for s in target_trace.presented_symptoms]
        risks_disp = [rf["name"] for rf in target_trace.active_risk_factors]
        top_cond_disp = top_cond["name"] if top_cond else "General Vital-Sign Assessment"
        dept_disp = target_trace.recommended_department
        disp_disp = target_trace.disposition
        urg_disp = target_trace.urgency_label
        proto_items = [
            (p["protocol_id"], p["action_type"], p["timeframe"], p["instruction"])
            for p in target_trace.protocols
        ]
        proto_lines = [f"- [{at}] {instr} ({tf})" for _, at, tf, instr in proto_items] if proto_items else ["- Routine outpatient consultation."]

        sbar_text = f"""================================================================================
CLINICAL EMERGENCY TRIAGE SBAR NOTE | IS438 KNOWLEDGE-BASED SYSTEM
================================================================================
PATIENT ID: {target_pid}
NAME: {target_name} | AGE: {target_age} | GENDER: {target_gender}
RECORDED: {now_str}

[I] IDENTIFICATION:
{target_name}, {target_age}y {target_gender}, presenting for emergency triage.

[S] SITUATION:
- Assigned Triage: {target_trace.triage_level} ({urg_disp})
- Max Safe Wait: {target_trace.max_wait_minutes} minutes
- Target Unit: {dept_disp}
- Disposition: {disp_disp}

[B] BACKGROUND:
- Chief Complaint: "{target_complaint}"
- Reported Symptoms ({len(syms_disp)}): {', '.join(syms_disp) if syms_disp else 'None'}
- Active Comorbidities ({len(risks_disp)}): {', '.join(risks_disp) if risks_disp else 'None'}

[A] ASSESSMENT:
- Vitals: HR {target_rec['hr_bpm']} bpm ({hr_t}) | BP {target_rec['bp_sys']}/{target_rec.get('bp_dia', 80)} mmHg ({bp_t}) | SpO2 {target_rec['spo2_pct']}% ({sp_t}) | Temp {target_rec['temp_c']} °C ({tp_t}) | RR {target_rec['rr_bpm']}/min ({rr_t})
- Primary Suspected Diagnosis: {top_cond_disp} ({top_cond_conf:.0f}% evidence)
- Red Flags: {len(target_trace.red_flag_alerts)} detected
- Multi-Cycle Inference: {target_trace.inference_cycles} Cycles • {len(target_trace.fired_rules)} Rules Fired

[R] RECOMMENDATION & ORDERS:
{chr(10).join(proto_lines)}
================================================================================"""

    sbar_payload = {
        "resourceType": "ClinicalTriageISBAR",
        "recordedAt": now_str,
        "identification": {"patientId": target_pid, "name": target_name, "age": target_age, "gender": target_gender},
        "situation": {
            "esiLevel": target_trace.triage_level,
            "urgencyLabel": target_trace.urgency_label,
            "maxSafeWaitMinutes": target_trace.max_wait_minutes,
            "targetDepartment": target_trace.recommended_department,
            "disposition": target_trace.disposition,
        },
        "background": {
            "chiefComplaint": target_complaint,
            "symptoms": [s["symptom_id"] for s in target_trace.presented_symptoms],
            "riskFactors": [rf["risk_id"] for rf in target_trace.active_risk_factors],
        },
        "assessment": {
            "vitals": target_rec,
            "primaryCondition": top_cond,
            "redFlagCount": len(target_trace.red_flag_alerts),
            "inferenceCycles": target_trace.inference_cycles,
            "firedRulesCount": len(target_trace.fired_rules),
        },
        "recommendation": target_trace.protocols,
    }
    sbar_json = json.dumps(sbar_payload, ensure_ascii=False, indent=2)

    # Structured Visual ISBAR Cards
    sym_badges = "".join(
        f'<span style="display:inline-block;margin:2px 4px 2px 0;padding:2px 8px;border-radius:9999px;font-size:11px;font-weight:600;'
        f'background:{"#fef2f2" if s["is_red_flag"] else "#ecfdf5"};color:{"#b91c1c" if s["is_red_flag"] else "#047857"};'
        f'border:1px solid {"#fecaca" if s["is_red_flag"] else "#a7f3d0"};">{esc(SYM_AR.get(s["symptom_id"], s["name"]) if ar_mode else s["name"])}</span>'
        for s in target_trace.presented_symptoms
    ) or f'<span style="color:#64748b;font-size:12px;">{"لا توجد أعراض" if ar_mode else "No symptoms"}</span>'

    risk_badges = "".join(
        f'<span style="display:inline-block;margin:2px 4px 2px 0;padding:2px 8px;border-radius:9999px;font-size:11px;font-weight:600;'
        f'background:#fffbeb;color:#b45309;border:1px solid #fde68a;">{esc(RISK_AR.get(rf["risk_id"], rf["name"]) if ar_mode else rf["name"])}</span>'
        for rf in target_trace.active_risk_factors
    ) or f'<span style="color:#64748b;font-size:12px;">{"لا توجد عوامل خطورة" if ar_mode else "None"}</span>'

    rec_items_html = ""
    if proto_items:
        for pid_p, p_type, p_tf, p_instr in proto_items[:5]:
            is_c = p_type == "CONTRAINDICATION"
            is_a = p_type == "IMMEDIATE_INTERVENTION"
            b_bg = "#fee2e2" if is_c else ("#ffedd5" if is_a else "#dbeafe")
            b_fg = "#991b1b" if is_c else ("#9a3412" if is_a else "#1e40af")
            rec_items_html += (
                f'<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:6px 10px;'
                f'margin-bottom:5px;border-radius:6px;background:{"#fff5f5" if is_c else "#f8fafc"};border:1px solid {"#fecaca" if is_c else "#e2e8f0"};">'
                f'<span style="font-size:12px;color:#0f172a;font-weight:{"700" if is_c else "500"};">{esc(p_instr)}</span>'
                f'<span style="font-family:var(--font-mono);font-size:10px;background:{b_bg};color:{b_fg};padding:2px 7px;border-radius:4px;white-space:nowrap;">{esc(pid_p)} • {esc(p_tf)}</span>'
                f'</div>'
            )
    else:
        rec_items_html = f'<div style="color:#64748b;font-size:12px;">{"استشارة روتينية بالعيادات الخارجية." if ar_mode else "Routine outpatient clinic follow-up."}</div>'

    lbl_i = "[I] التعريف بالحالة" if ar_mode else "[I] IDENTIFICATION"
    lbl_s = "[S] الموقف والأولوية" if ar_mode else "[S] SITUATION"
    lbl_b = "[B] الخلفية المرضية" if ar_mode else "[B] BACKGROUND"
    lbl_a = "[A] التقييم الفسيولوجي والمنطقي" if ar_mode else "[A] ASSESSMENT"
    lbl_r = "[R] التوصيات والأوامر السريرية" if ar_mode else "[R] RECOMMENDATION"

    st.html(
        f"""
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:10px;margin-bottom:10px;">
            <div class="card-flat" style="border-top:3px solid #2563eb;margin-bottom:0;">
                <div style="font-size:11px;font-weight:800;color:#2563eb;letter-spacing:0.4px;margin-bottom:6px;">{lbl_i}</div>
                <div style="font-size:14px;font-weight:700;color:#0f172a;">{esc(target_name)} <span style="font-family:var(--font-mono);font-size:12px;color:#2563eb;">#{esc(target_pid)}</span></div>
                <div style="font-size:12px;color:#475569;margin-top:4px;">{esc(target_age)} {'سنة' if ar_mode else 'yrs'} • {esc(target_gender)} • <span style="font-family:var(--font-mono);">{esc(now_str)}</span></div>
            </div>
            <div class="card-flat" style="border-top:3px solid {esi_col};margin-bottom:0;">
                <div style="font-size:11px;font-weight:800;color:{esi_col};letter-spacing:0.4px;margin-bottom:6px;">{lbl_s}</div>
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                    <span style="background:{esi_col};color:#ffffff;font-family:var(--font-mono);font-weight:800;font-size:12px;padding:2px 8px;border-radius:6px;">{esc(target_trace.triage_level)}</span>
                    <strong style="font-size:13px;color:#0f172a;">{esc(dept_disp)}</strong>
                </div>
                <div style="font-size:12px;color:#475569;margin-top:4px;">{'الانتظار الآمن:' if ar_mode else 'Max Wait:'} <strong>{target_trace.max_wait_minutes} {'دقيقة' if ar_mode else 'min'}</strong> • {esc(disp_disp)}</div>
            </div>
            <div class="card-flat" style="border-top:3px solid #d97706;margin-bottom:0;">
                <div style="font-size:11px;font-weight:800;color:#b45309;letter-spacing:0.4px;margin-bottom:6px;">{lbl_b}</div>
                <div style="font-size:12px;color:#334155;font-style:italic;margin-bottom:6px;">"{esc(target_complaint)}"</div>
                <div style="margin-bottom:4px;">{sym_badges}</div>
                <div>{risk_badges}</div>
            </div>
            <div class="card-flat" style="border-top:3px solid #7c3aed;margin-bottom:0;">
                <div style="font-size:11px;font-weight:800;color:#6d28d9;letter-spacing:0.4px;margin-bottom:6px;">{lbl_a}</div>
                <div style="font-size:13px;font-weight:700;color:#0f172a;margin-bottom:4px;">{esc(top_cond_disp)} <span style="font-family:var(--font-mono);color:#6d28d9;">({top_cond_conf:.0f}%)</span></div>
                <div style="font-size:11.5px;color:#475569;margin-bottom:4px;">HR <strong>{target_rec['hr_bpm']}</strong> • BP <strong>{target_rec['bp_sys']}/{target_rec.get('bp_dia', 80)}</strong> • SpO2 <strong>{target_rec['spo2_pct']}%</strong> • Temp <strong>{target_rec['temp_c']}°C</strong> • RR <strong>{target_rec['rr_bpm']}</strong></div>
                <div style="font-size:11.5px;color:#64748b;">{'علامات الخطورة:' if ar_mode else 'Red Flags:'} <strong>{len(target_trace.red_flag_alerts)}</strong> • {'الاستدلال:' if ar_mode else 'Inference:'} <strong>{target_trace.inference_cycles}</strong> {'دورات /' if ar_mode else 'cycles /'} <strong>{len(target_trace.fired_rules)}</strong> {'قاعدة' if ar_mode else 'rules'}</div>
            </div>
        </div>
        <div class="card-flat" style="border-top:3px solid #0284c7;margin-bottom:10px;">
            <div style="font-size:11px;font-weight:800;color:#0369a1;letter-spacing:0.4px;margin-bottom:6px;">{lbl_r}</div>
            {rec_items_html}
        </div>
        """
    )

    # Action Bar: Copy + Download (.txt) + Export (.json)
    b_c1, b_c2, b_c3 = st.columns(3, gap="small")
    with b_c1:
        copy_lbl = "نسخ التقرير الطبي (Copy SBAR)" if ar_mode else "Copy SBAR Handoff Note"
        copied_lbl = "تم النسخ للحافظة ✓" if ar_mode else "Copied to Clipboard ✓"
        js_payload = json.dumps(sbar_text)
        copy_html = f"""
        <style>
          html, body {{ margin: 0; padding: 0; background: transparent; font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif; }}
          .copy-btn {{
            width: 100%;
            height: 38px;
            background: #ffffff;
            color: #0f172a;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            font-size: 13.5px;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            transition: all 0.15s ease;
          }}
          .copy-btn:hover {{ background: #eff6ff; border-color: #2563eb; color: #1d4ed8; }}
          .copy-btn.done {{ background: #ecfdf5; border-color: #059669; color: #047857; }}
        </style>
        <button id="cbtn" class="copy-btn" onclick="copySbar()">{html.escape(copy_lbl)}</button>
        <script>
          const sbarTxt = {js_payload};
          function copySbar() {{
            const btn = document.getElementById('cbtn');
            const doneText = {json.dumps(copied_lbl)};
            const origText = {json.dumps(copy_lbl)};
            const markDone = () => {{
              btn.textContent = doneText;
              btn.classList.add('done');
              setTimeout(() => {{ btn.textContent = origText; btn.classList.remove('done'); }}, 2200);
            }};
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              navigator.clipboard.writeText(sbarTxt).then(markDone).catch(fallbackCopy);
            }} else {{
              fallbackCopy();
            }}
            function fallbackCopy() {{
              const ta = document.createElement('textarea');
              ta.value = sbarTxt;
              document.body.appendChild(ta);
              ta.select();
              try {{ document.execCommand('copy'); markDone(); }} catch (e) {{}}
              document.body.removeChild(ta);
            }}
          }}
        </script>
        """
        components.html(copy_html, height=42)
    with b_c2:
        st.download_button(
            "تحميل التقرير النصي (.txt)" if ar_mode else "Download Note (.txt)",
            data=sbar_text,
            file_name=f"triage_sbar_{target_pid}.txt",
            mime="text/plain",
            use_container_width=True,
            key=f"{key_prefix}_sbar_txt_dl",
        )
    with b_c3:
        st.download_button(
            "تصدير سجل البيانات (.json)" if ar_mode else "Export Structured (.json)",
            data=sbar_json,
            file_name=f"triage_isbar_{target_pid}.json",
            mime="application/json",
            use_container_width=True,
            key=f"{key_prefix}_sbar_json_dl",
        )

    if st.checkbox("معاينة النص الخام القابل للتعديل" if ar_mode else "Show Raw Plain-Text Note", value=False, key=f"{key_prefix}_sbar_raw"):
        st.text_area(
            "نص التقرير الخام" if ar_mode else "Plain-Text SBAR",
            sbar_text,
            height=210,
            key=f"{key_prefix}_sbar_ta",
            label_visibility="collapsed",
        )



# ------------------------------------------------------------------------------
# TAB 4: KNOWLEDGE GRAPH (360° FREE DRAG + UNTANGLED EDGES + KARIM STYLE)
# ------------------------------------------------------------------------------
with tab4:
    st.markdown(f"#### {'المخطط الفرعي التفاعلي لشبكة المعرفة السريرية' if is_ar else 'Interactive Clinical Knowledge Graph Subgraph'}")
    render_triage_knowledge_graph(
        target_trace=trace,
        target_pid=selected_pid,
        target_name=(p_name if is_ar else pat_rec["name"]),
        target_rec=pat_rec,
        ar_mode=is_ar,
        key_prefix="main",
        height_px=580,
    )

# ------------------------------------------------------------------------------
# TAB 5: WALK-IN SIMULATOR (ANY CUSTOM PATIENT + TEXT LINKER + FULL PROMOTION)
# ------------------------------------------------------------------------------
with tab5:
    st.markdown(f"#### {'محاكي فرز الحالات الطارئة الجديد (تقييم أي حالة مخصصة)' if is_ar else 'Live Walk-In Triage Simulator (Evaluate Any Custom Case)'}")

    if "sim_initialized_pid" not in st.session_state:
        st.session_state["sim_initialized_pid"] = None
    if st.session_state["sim_initialized_pid"] != selected_pid:
        st.session_state["sim_initialized_pid"] = selected_pid
        st.session_state["sim_name"] = "حالة طوارئ جديدة" if is_ar else "Walk-In Patient"
        st.session_state["sim_gender"] = "M"
        st.session_state["sim_age"] = int(pat_rec["age"])
        st.session_state["sim_hr"] = int(pat_rec["hr_bpm"])
        st.session_state["sim_bp"] = int(pat_rec["bp_sys"])
        st.session_state["sim_spo2"] = int(pat_rec["spo2_pct"])
        st.session_state["sim_temp"] = float(pat_rec["temp_c"])
        st.session_state["sim_rr"] = int(pat_rec["rr_bpm"])
        st.session_state["sim_syms"] = list(pat_syms)
        st.session_state["sim_risks"] = list(pat_risks)
        st.session_state["sim_free_text"] = ""

    # Free-text complaint parser ("From Strings to Things")
    ft_col1, ft_col2 = st.columns([3.2, 1], vertical_alignment="bottom")
    with ft_col1:
        ft_label = (
            "اكتب شكوى المريض بحرية (عربي أو إنجليزي) لاستخراج الأعراض تلقائياً من قاعدة المعرفة"
            if is_ar
            else "Describe Patient Complaint in Free Text (Arabic/English) to Link KG Symptoms"
        )
        ft_placeholder = (
            "مثال: مريض عنده ألم ضاغط في الصدر يمتد للذراع الأيسر مع عرق بارد وضيق تنفس ومريض سكر..."
            if is_ar
            else "e.g., crushing chest pain radiating to left arm with cold sweat, dyspnea, and diabetes..."
        )
        free_text_val = st.text_input(ft_label, placeholder=ft_placeholder, key="sim_free_text")
    with ft_col2:
        extract_btn_lbl = "استخراج الأعراض من النص" if is_ar else "Extract from Text"
        if st.button(extract_btn_lbl, use_container_width=True):
            ex_syms, ex_risks = engine.extract_entities_from_text(free_text_val)
            st.session_state["sim_syms"] = ex_syms
            st.session_state["sim_risks"] = ex_risks
            if ex_syms or ex_risks:
                st.toast(
                    f"{'تم ربط' if is_ar else 'Linked'} {len(ex_syms)} {'أعراض و' if is_ar else 'symptoms &'} {len(ex_risks)} {'عوامل خطورة' if is_ar else 'risk factors'}"
                )
            else:
                st.warning("لم يتم العثور على كلمات مفتاحية مطابقة في قاعدة المعرفة؛ اختر الأعراض يدوياً أدناه." if is_ar else "No matching KG keywords found; please select symptoms manually below.")

    presets_en = ["Code STEMI", "Septic Shock", "Acute Asthma", "Appendicitis", "Mild URI"]
    presets_ar = ["جلطة قلبية حادة", "صدمة إنتانية", "أزمة ربو حادة", "التهاب الزائدة", "نزلة برد بسيطة"]
    preset_options = presets_ar if is_ar else presets_en

    preset_label = "أو اختر سيناريو سريري جاهزاً للتجربة السريعة:" if is_ar else "Or Load a Clinical Scenario Preset:"
    preset_choice = st.pills(
        preset_label,
        options=preset_options,
        default=None,
        key="sim_preset_pills",
    )

    if "last_applied_preset" not in st.session_state:
        st.session_state["last_applied_preset"] = None
    if preset_choice and preset_choice != st.session_state["last_applied_preset"]:
        st.session_state["last_applied_preset"] = preset_choice
        if preset_choice in ("Code STEMI", "جلطة قلبية حادة"):
            st.session_state["sim_age"], st.session_state["sim_hr"], st.session_state["sim_bp"], st.session_state["sim_spo2"], st.session_state["sim_temp"], st.session_state["sim_rr"] = 62, 118, 165, 93, 37.1, 24
            st.session_state["sim_syms"] = ["SYM01", "SYM02", "SYM03", "SYM21"]
            st.session_state["sim_risks"] = ["RF01", "RF02"]
        elif preset_choice in ("Septic Shock", "صدمة إنتانية"):
            st.session_state["sim_age"], st.session_state["sim_hr"], st.session_state["sim_bp"], st.session_state["sim_spo2"], st.session_state["sim_temp"], st.session_state["sim_rr"] = 71, 130, 84, 88, 39.6, 29
            st.session_state["sim_syms"] = ["SYM09", "SYM18", "SYM22"]
            st.session_state["sim_risks"] = ["RF02", "RF08"]
        elif preset_choice in ("Acute Asthma", "أزمة ربو حادة"):
            st.session_state["sim_age"], st.session_state["sim_hr"], st.session_state["sim_bp"], st.session_state["sim_spo2"], st.session_state["sim_temp"], st.session_state["sim_rr"] = 35, 112, 130, 91, 37.0, 26
            st.session_state["sim_syms"] = ["SYM03", "SYM10"]
            st.session_state["sim_risks"] = ["RF06"]
        elif preset_choice in ("Appendicitis", "التهاب الزائدة"):
            st.session_state["sim_age"], st.session_state["sim_hr"], st.session_state["sim_bp"], st.session_state["sim_spo2"], st.session_state["sim_temp"], st.session_state["sim_rr"] = 22, 92, 120, 99, 38.2, 18
            st.session_state["sim_syms"] = ["SYM08", "SYM24", "SYM09"]
            st.session_state["sim_risks"] = []
        elif preset_choice in ("Mild URI", "نزلة برد بسيطة"):
            st.session_state["sim_age"], st.session_state["sim_hr"], st.session_state["sim_bp"], st.session_state["sim_spo2"], st.session_state["sim_temp"], st.session_state["sim_rr"] = 26, 76, 116, 99, 37.2, 15
            st.session_state["sim_syms"] = ["SYM15", "SYM16", "SYM23"]
            st.session_state["sim_risks"] = []
        st.rerun()

    meta_c1, meta_c2, meta_c3 = st.columns([1.6, 0.8, 0.8])
    with meta_c1:
        sim_patient_name = st.text_input("اسم المريض" if is_ar else "Walk-In Patient Name", key="sim_name")
    with meta_c2:
        sim_gender = st.selectbox("الجنس" if is_ar else "Sex", options=["M", "F"], key="sim_gender")
    with meta_c3:
        sim_age = st.number_input("عمر المريض" if is_ar else "Patient Age", min_value=1, max_value=110, key="sim_age")

    s_col1, s_col2 = st.columns([1.3, 1])
    with s_col1:
        lbl_syms_input = "الأعراض الظاهرة" if is_ar else "Presenting Symptoms"
        sim_syms = st.multiselect(
            lbl_syms_input,
            options=list(all_symptoms.keys()),
            key="sim_syms",
            format_func=lambda sid: (
                f"{sid} — {SYM_AR.get(sid, all_symptoms[sid]['name'])} {'[علامة خطورة]' if all_symptoms[sid]['is_red_flag'] else ''}"
                if is_ar
                else f"{sid} — {all_symptoms[sid]['name']} {'[RED FLAG]' if all_symptoms[sid]['is_red_flag'] else ''}"
            ),
        )
        lbl_risks_input = "عوامل الخطورة والأمراض المزمنة" if is_ar else "Comorbidities / Risk Factors"
        sim_risks = st.multiselect(
            lbl_risks_input,
            options=list(all_risks.keys()),
            key="sim_risks",
            format_func=lambda rid: (
                f"{rid} — {RISK_AR.get(rid, all_risks[rid]['name'])}"
                if is_ar
                else f"{rid} — {all_risks[rid]['name']}"
            ),
        )
    with s_col2:
        v_sub1, v_sub2 = st.columns(2)
        with v_sub1:
            sim_spo2 = st.number_input("نسبة الأكسجين SpO2 %" if is_ar else "SpO2 %", min_value=50, max_value=100, key="sim_spo2")
            sim_bp = st.number_input("الضغط الانقباضي" if is_ar else "Systolic BP", min_value=50, max_value=260, key="sim_bp")
        with v_sub2:
            sim_hr = st.number_input("معدل النبض" if is_ar else "Heart Rate", min_value=20, max_value=220, key="sim_hr")
            sim_temp = st.number_input("الحرارة °C" if is_ar else "Temp °C", min_value=34.0, max_value=43.0, step=0.1, key="sim_temp")
        sim_rr = st.number_input("معدل التنفس /min" if is_ar else "Resp Rate (/min)", min_value=8, max_value=50, key="sim_rr")

    sim_trace = engine.evaluate_custom_case(
        patient_id="WALKIN-01",
        patient_name=sim_patient_name or ("حالة محاكاة جديدة" if is_ar else "Walk-In Simulated Patient"),
        age=int(sim_age),
        vitals={
            "hr_bpm": int(sim_hr),
            "bp_sys": int(sim_bp),
            "bp_dia": 80,
            "spo2_pct": int(sim_spo2),
            "temp_c": float(sim_temp),
            "rr_bpm": int(sim_rr),
        },
        symptom_ids=sim_syms,
        risk_ids=sim_risks,
    )

    sim_esi_col = ESI_METADATA[sim_trace.triage_level]["color"]
    sim_top = (
        COND_AR.get(sim_trace.suspected_conditions[0]["condition_id"], sim_trace.suspected_conditions[0]["name"])
        if (is_ar and sim_trace.suspected_conditions)
        else (sim_trace.suspected_conditions[0]["name"] if sim_trace.suspected_conditions else ("تقييم حسب العلامات الحيوية" if is_ar else "Vital-Sign / General Evaluation"))
    )
    sim_urgency_lbl = ESI_AR.get(sim_trace.triage_level, sim_trace.urgency_label) if is_ar else sim_trace.urgency_label
    sim_dept_lbl = DEPT_AR.get(sim_trace.recommended_department, sim_trace.recommended_department) if is_ar else sim_trace.recommended_department

    st.html(
        f"""
        <div class="triage-banner" style="border-left: 5px solid {sim_esi_col}; margin-top:14px;">
            <div class="triage-tier-left">
                <div class="esi-badge-lg esi-{sim_trace.triage_level.split('-')[-1]}-bg">{esc(sim_trace.triage_level)}</div>
                <div>
                    <h3 class="triage-headline">{'النتيجة المحاكاة' if is_ar else 'Simulated Disposition'}: {esc(sim_urgency_lbl)}</h3>
                    <div class="triage-subtext">{'التشخيص الأولي' if is_ar else 'Primary Condition'}: <strong>{esc(sim_top)}</strong> &nbsp;•&nbsp; {'القسم' if is_ar else 'Routing'}: <strong>{esc(sim_dept_lbl)}</strong></div>
                </div>
            </div>
            <div class="triage-wait-box">
                <div class="triage-wait-label">{'وقت الانتظار الأقصى' if is_ar else 'Target Wait'}</div>
                <div class="triage-wait-val" style="color:{sim_esi_col};">{sim_trace.max_wait_minutes} {'دقيقة' if is_ar else 'min'}</div>
            </div>
        </div>
        """
    )

    act_c1, act_c2 = st.columns([2.2, 1.4], vertical_alignment="center")
    with act_c1:
        st.caption(
            f"{'يتم تحديث التحليل والشبكة تلقائياً • دورات الاستدلال:' if is_ar else 'Live Auto-Updated • Inference:'} {sim_trace.inference_cycles} {'دورات •' if is_ar else 'cycles •'} {len(sim_trace.fired_rules)} {'قاعدة مفعّلة' if is_ar else 'rules fired'}"
        )
    with act_c2:
        pin_lbl = "تثبيت الحالة في القائمة العلوية" if is_ar else "Pin as WALKIN-01 in Top Bar"
        if st.button(pin_lbl, type="secondary", use_container_width=True):
            complaint_summary = free_text_val.strip() if free_text_val.strip() else (
                ", ".join([SYM_AR.get(sid, all_symptoms[sid]["name"]) if is_ar else all_symptoms[sid]["name"] for sid in sim_syms]) or ("تقييم طوارئ مباشر" if is_ar else "Walk-in triage assessment")
            )
            st.session_state["walkin_patients"]["WALKIN-01"] = {
                "record": {
                    "patient_id": "WALKIN-01",
                    "name": sim_patient_name.strip() or ("حالة محاكاة جديدة" if is_ar else "Walk-In Patient"),
                    "age": int(sim_age),
                    "gender": sim_gender,
                    "chief_complaint": complaint_summary,
                    "hr_bpm": int(sim_hr),
                    "bp_sys": int(sim_bp),
                    "bp_dia": 80,
                    "spo2_pct": int(sim_spo2),
                    "temp_c": float(sim_temp),
                    "rr_bpm": int(sim_rr),
                },
                "symptoms": list(sim_syms),
                "risks": list(sim_risks),
            }
            st.session_state["active_pid"] = "WALKIN-01"
            st.rerun()

    sim_exp_lbl = "التفاصيل السريرية الفورية: التشخيص التفريقي، البروتوكولات، القواعد المنطقية وتقرير ISBAR" if is_ar else "Structured Clinical Breakdown: Differential Diagnosis, Protocols, Rules & SBAR"
    with st.expander(sim_exp_lbl, expanded=True):
        sp_col1, sp_col2 = st.columns([1.15, 1], gap="medium")
        with sp_col1:
            st.markdown(f"##### {'الحالات المشتبه بها' if is_ar else 'Top Suspected Conditions'}")
            if sim_trace.suspected_conditions:
                sim_c_rows = []
                for c in sim_trace.suspected_conditions[:4]:
                    cname = COND_AR.get(c["condition_id"], c["name"]) if is_ar else c["name"]
                    ev_pct = int(c["confidence_score"])
                    bar_col = "#dc2626" if ev_pct >= 75 else ("#ea580c" if ev_pct >= 50 else "#2563eb")
                    sim_c_rows.append(
                        f"""<tr>
                            <td style="font-family:var(--font-mono);font-weight:700;color:#2563eb;">{esc(c['condition_id'])}</td>
                            <td><strong>{esc(cname)}</strong></td>
                            <td><span class="vital-tag" style="background:#f1f5f9;color:#0f172a;font-weight:700;">{esc(c['triage_level'])}</span></td>
                            <td style="width:120px;">
                                <div style="display:flex;align-items:center;gap:6px;">
                                    <span style="font-family:var(--font-mono);font-weight:700;font-size:11.5px;">{ev_pct}%</span>
                                    <div style="flex-grow:1;background:#e2e8f0;border-radius:9999px;height:6px;overflow:hidden;">
                                        <div style="width:{min(100, ev_pct)}%;background:{bar_col};height:100%;"></div>
                                    </div>
                                </div>
                            </td>
                        </tr>"""
                    )
                st.html(
                    f"""<div class="pro-table-wrapper"><table class="pro-table">
                        <thead><tr><th>{'الرمز' if is_ar else 'Code'}</th><th>{'الحالة' if is_ar else 'Condition'}</th><th>ESI</th><th>{'الأدلة' if is_ar else 'Score'}</th></tr></thead>
                        <tbody>{"".join(sim_c_rows)}</tbody>
                    </table></div>"""
                )
            else:
                st.info("لا توجد حالات مرضية متطابقة؛ يعتمد الفرز على العلامات الحيوية." if is_ar else "No direct condition match; triage determined by vital-sign rules.")

        with sp_col2:
            st.markdown(f"##### {'البروتوكولات والإجراءات الموصى بها' if is_ar else 'Recommended Clinical Orders'}")
            if sim_trace.protocols:
                for p in sim_trace.protocols[:4]:
                    is_contra = p["action_type"] == "CONTRAINDICATION"
                    is_act = p["action_type"] == "IMMEDIATE_INTERVENTION"
                    card_cls = "order-contra" if is_contra else ("order-action" if is_act else "order-diag")
                    badge_bg = "#fee2e2" if is_contra else ("#ffedd5" if is_act else "#dbeafe")
                    badge_fg = "#991b1b" if is_contra else ("#9a3412" if is_act else "#1e40af")
                    pinstr = PROTOCOLS_AR.get(p["protocol_id"], p["instruction"]) if is_ar else p["instruction"]
                    tframe = TIMEFRAME_AR.get(p["timeframe"], p["timeframe"]) if is_ar else p["timeframe"]
                    st.html(
                        f'<div class="card-flat {card_cls}" style="padding:8px 12px;margin-bottom:6px;">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
                        f'<strong style="font-size:12.5px;color:#0f172a;">{esc(pinstr)}</strong>'
                        f'<span style="font-family:var(--font-mono);font-size:10.5px;background:{badge_bg};color:{badge_fg};padding:2px 6px;border-radius:4px;white-space:nowrap;">{esc(p["protocol_id"])}</span>'
                        f'</div>'
                        f'<div style="font-size:11px;color:#64748b;margin-top:2px;">{esc(p["action_type"])} • {esc(tframe)}</div>'
                        f'</div>'
                    )
            else:
                st.caption("استشارة روتينية أو تقييم أولي بالاستقبال." if is_ar else "Routine outpatient evaluation.")

        st.markdown(f"##### {'سجل القواعد الصورية المفعّلة لهذه الحالة' if is_ar else 'Fired Inference Rules Trace'}")
        sim_rule_rows = []
        for r in sim_trace.fired_rules:
            sim_rule_rows.append(
                f"""<tr>
                    <td style="font-family:var(--font-mono);font-weight:700;color:#2563eb;white-space:nowrap;">{esc(r["rule_id"])}</td>
                    <td><span class="vital-tag" style="background:#eff6ff;color:#1d4ed8;white-space:nowrap;">{esc(r.get("cycle", "Cycle 1"))}</span></td>
                    <td><code style="font-family:var(--font-mono);font-size:11px;color:#0f172a;background:#f1f5f9;padding:2px 6px;border-radius:4px;">{esc(r["formal_logic"])}</code></td>
                    <td style="font-weight:600;font-size:12px;">{esc(r["consequence"])}</td>
                </tr>"""
            )
        if sim_rule_rows:
            st.html(
                f"""<div class="pro-table-wrapper"><table class="pro-table">
                    <thead><tr><th>{'القاعدة' if is_ar else 'Rule'}</th><th>{'الدورة' if is_ar else 'Cycle'}</th><th>{'الشرط المنطقي (IF)' if is_ar else 'Premise (IF)'}</th><th>{'النتيجة (THEN)' if is_ar else 'Consequence (THEN)'}</th></tr></thead>
                    <tbody>{"".join(sim_rule_rows)}</tbody>
                </table></div>"""
            )

        st.markdown(f"##### {'تقرير التسليم السريري لهذه الحالة (ISBAR)' if is_ar else 'Walk-In Clinical SBAR Handoff Record'}")
        sim_complaint_txt = free_text_val.strip() if free_text_val.strip() else (
            ", ".join([SYM_AR.get(sid, all_symptoms[sid]["name"]) if is_ar else all_symptoms[sid]["name"] for sid in sim_syms]) or ("تقييم طوارئ مباشر" if is_ar else "Walk-in emergency assessment")
        )
        sim_gender_disp = ("ذكر" if sim_gender in ("M", "ذكر") else "أنثى") if is_ar else sim_gender
        render_clinical_sbar_section(
            target_trace=sim_trace,
            target_pid="WALKIN-01",
            target_name=(sim_patient_name.strip() or ("حالة محاكاة جديدة" if is_ar else "Walk-In Patient")),
            target_gender=sim_gender_disp,
            target_age=int(sim_age),
            target_complaint=sim_complaint_txt,
            target_rec={
                "hr_bpm": int(sim_hr),
                "bp_sys": int(sim_bp),
                "bp_dia": 80,
                "spo2_pct": int(sim_spo2),
                "temp_c": float(sim_temp),
                "rr_bpm": int(sim_rr),
            },
            ar_mode=is_ar,
            key_prefix="sim",
        )

    st.markdown(f"##### {'شبكة المعرفة الحية لهذه الحالة (اسحب العقد بحرية 360°)' if is_ar else 'Live Simulated Knowledge Graph (Drag Nodes Freely 360°)'}")
    render_triage_knowledge_graph(
        target_trace=sim_trace,
        target_pid="WALKIN-01",
        target_name=(sim_patient_name.strip() or ("حالة محاكاة جديدة" if is_ar else "Walk-In Patient")),
        target_rec={
            "hr_bpm": int(sim_hr),
            "bp_sys": int(sim_bp),
            "spo2_pct": int(sim_spo2),
            "temp_c": float(sim_temp),
            "rr_bpm": int(sim_rr),
        },
        ar_mode=is_ar,
        key_prefix="sim",
        height_px=520,
    )

# ==============================================================================
# CLINICAL SBAR SUMMARY HANDOFF NOTE (MAIN ACTIVE PATIENT ACROSS TABS 1-4)
# ==============================================================================
st.markdown("---")
sbar_header = "تقرير التسليم السريري للمريض (نموذج ISBAR)" if is_ar else "Clinical SBAR Handoff Record (ISBAR Format)"
with st.expander(sbar_header, expanded=True):
    render_clinical_sbar_section(
        target_trace=trace,
        target_pid=selected_pid,
        target_name=p_name,
        target_gender=p_gender,
        target_age=int(pat_rec["age"]),
        target_complaint=p_complaint,
        target_rec=pat_rec,
        ar_mode=is_ar,
        key_prefix="main",
    )
