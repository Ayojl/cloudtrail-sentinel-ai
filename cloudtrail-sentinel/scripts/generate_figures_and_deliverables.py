"""Generate empirical figures, PDF report & PPTX presentation from real S8 metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinel.config import ARTIFACTS_DIR, DOCS_FIGURES_DIR
from sentinel.features import FEATURE_DESCRIPTIONS_FR


def generate_charts(report: dict, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})

    # 1. Recall per Scenario
    scens = report["scenario_comparison"]
    labels = ["SC1 : Escalade\nPrivilèges", "SC2 : Recon &\nPersistance Clés", "SC3 : Sabotage\nCloudTrail"]
    x = np.arange(len(labels))
    w = 0.20

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=180)
    b_vals = [s["baseline_window_recall"] for s in scens]
    if_vals = [s["isolation_forest_window_recall"] for s in scens]
    rf_vals = [s["random_forest_window_recall"] for s in scens]
    hy_vals = [s["hybrid_window_recall"] for s in scens]

    rects1 = ax.bar(x - 1.5 * w, b_vals, w, label="Baseline (Règles)", color="#475569")
    rects2 = ax.bar(x - 0.5 * w, if_vals, w, label="Isolation Forest (Non sup.)", color="#d97706")
    rects3 = ax.bar(x + 0.5 * w, rf_vals, w, label="Random Forest (Supervisé)", color="#2563eb")
    rects4 = ax.bar(x + 1.5 * w, hy_vals, w, label="Hybride (Consensus)", color="#059669")

    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Recall (fenêtres anormales détectées)")
    ax.set_title("Comparaison du Recall par Scénario IAM (Corpus de test indépendant)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.5)
    for rects in (rects1, rects2, rects3, rects4):
        for r in rects:
            h = r.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    p1 = out_dir / "01_scenario_recall_comparison.png"
    fig.savefig(p1)
    plt.close(fig)

    # 2. FPR per Identity
    fpr_rows = report["fpr_by_identity"]
    u_names = [r["identity_name"] for r in fpr_rows]
    ux = np.arange(len(u_names))
    uw = 0.26

    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=180)
    ax.bar(ux - uw, [r["baseline_fpr"] * 100 for r in fpr_rows], uw, label="Baseline (Règles)", color="#475569")
    rects_if = ax.bar(
        ux, [r["isolation_forest_fpr"] * 100 for r in fpr_rows], uw, label="Isolation Forest", color="#dc2626"
    )
    ax.bar(ux + uw, [r["random_forest_fpr"] * 100 for r in fpr_rows], uw, label="Random Forest", color="#2563eb")
    ax.set_ylabel("Taux de Faux Positifs — FPR (%)")
    ax.set_title("Faux Positifs par Identité IAM sur les Fenêtres Normales (S8)")
    ax.set_xticks(ux)
    ax.set_xticklabels(u_names, rotation=22, ha="right")
    ax.set_ylim(0, 48)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    for r in rects_if:
        h = r.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.1f}%",
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    p2 = out_dir / "02_fpr_by_identity.png"
    fig.savefig(p2)
    plt.close(fig)

    # 3. Mean Detection Latency per Scenario
    lat = report["latency_summary"]
    scen_keys = ["SC1_PRIVILEGE_ESCALATION", "SC2_RECON_PERSISTENCE", "SC3_DEFENSE_EVASION"]
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=180)
    lb = [lat["baseline"]["by_scenario_mean_sec"][k] or 0 for k in scen_keys]
    lif = [lat["isolation_forest"]["by_scenario_mean_sec"][k] or 0 for k in scen_keys]
    lrf = [lat["random_forest"]["by_scenario_mean_sec"][k] or 0 for k in scen_keys]

    r_lb = ax.bar(x - uw, lb, uw, label="Baseline (flux événementiel)", color="#475569")
    r_lif = ax.bar(x, lif, uw, label="Isolation Forest (clôture fenêtre 15m)", color="#d97706")
    r_lrf = ax.bar(x + uw, lrf, uw, label="Random Forest (clôture fenêtre 15m)", color="#2563eb")
    ax.set_ylabel("Délai moyen de détection Δt (secondes)")
    ax.set_title("Délai de Détection Moyen Δt par Scénario (plus bas = détection plus rapide)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1340)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    for rects in (r_lb, r_lif, r_lrf):
        for r in rects:
            h = r.get_height()
            ax.annotate(
                f"{h:.0f}s",
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    p3 = out_dir / "03_detection_latency_comparison.png"
    fig.savefig(p3)
    plt.close(fig)

    # 4. Random Forest Feature Importances
    imp_items = list(report["rf_feature_importances"].items())[:10][::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=180)
    f_codes = [k for k, _ in imp_items]
    f_vals = [v * 100 for _, v in imp_items]
    bars = ax.barh(f_codes, f_vals, color="#1d4ed8")
    ax.set_xlabel("Importance Gini pondérée (%)")
    ax.set_title("Top 10 des Variables Comportementales (pandas -> Random Forest)")
    ax.set_xlim(0, max(f_vals) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for b in bars:
        w_val = b.get_width()
        ax.annotate(
            f"{w_val:.1f}%",
            xy=(w_val, b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    p4 = out_dir / "04_rf_feature_importances.png"
    fig.savefig(p4)
    plt.close(fig)

    return {"recall": p1, "fpr": p2, "latency": p3, "importance": p4}


def generate_pdf_report(report: dict, charts: dict[str, Path], out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="PROJET 13 — CloudTrail Sentinel (Rapport Technique IA & Cloud)",
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#0f172a"), spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1e3a8a"), spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.8, leading=13.5, spaceAfter=6)
    title_st = ParagraphStyle("TitleSt", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#0f172a"), spaceAfter=10)
    sub_st = ParagraphStyle("SubSt", parent=styles["Normal"], fontSize=11, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=18)

    cs = report["corpus_summary"]
    gm = report["global_metrics"]

    story = []
    story.append(Spacer(1, 1.0 * cm))
    story.append(Paragraph("PROJET 13 — CloudTrail Sentinel", title_st))
    story.append(
        Paragraph(
            "Système hybride de détection d'anomalies comportementales et d'escalades de privilèges IAM "
            "sur journaux AWS CloudTrail JSON (Règles heuristiques · Isolation Forest · Random Forest)",
            sub_st,
        )
    )
    story.append(
        Paragraph(
            "<b>Pile technologique conforme :</b> Python 3 · pandas · Pydantic v2 · scikit-learn · FastAPI · Streamlit "
            "(100 % hors-ligne, aucun compte AWS payant requis).",
            body,
        )
    )
    story.append(Spacer(1, 0.3 * cm))

    # Section 1
    story.append(Paragraph("1. Objectif, Architecture et Feuille de Route (S1 à S9)", h1))
    story.append(
        Paragraph(
            "CloudTrail Sentinel répond strictement au cahier des charges du <b>Projet 13</b> : ingérer et valider "
            "des journaux d'audit AWS CloudTrail au format officiel JSON, agréger l'activité par identité IAM et par "
            f"fenêtre temporelle glissante/fixe de <b>{cs['window_minutes']} minutes</b> via <b>pandas</b>, puis comparer "
            "trois paradigmes de détection d'anomalies : une <b>Baseline de règles heuristiques</b> (S3), un modèle "
            "non supervisé <b>Isolation Forest</b> (S5) et un classifieur supervisé <b>Random Forest</b> (S5), exposés "
            "via une API REST <b>FastAPI</b> (S6) et un tableau de bord interactif <b>Streamlit</b> (S7/S9).",
            body,
        )
    )

    # Section 2
    story.append(Paragraph("2. Corpus de Laboratoire Annoté et 3 Scénarios Suspects (S1 & S2)", h1))
    story.append(
        Paragraph(
            "Afin d'éviter l'écueil méthodologique d'un jeu de données jouet trop petit pour l'apprentissage automatique, "
            "un générateur déterministe reproduit l'activité de <b>8 identités d'entreprise</b> (4 développeurs, "
            "1 administratrice IAM légitime effectuant des maintenances périodiques, 1 ingénieur SRE d'astreinte nocturne "
            "avec MFA, 1 rôle CI/CD Terraform et 1 rôle d'audit) sur deux périodes temporelles disjointes :",
            body,
        )
    )
    story.append(
        Paragraph(
            f"• <b>Corpus d'entraînement (12 jours)</b> : 1 277 événements (223 fenêtres, dont 12 anormales sur 9 séquences).<br/>"
            f"• <b>Corpus d'évaluation indépendant (10 jours ultérieurs)</b> : {cs['total_events']} événements agrégés en "
            f"<b>{cs['total_windows']} fenêtres</b> ({cs['normal_windows']} normales, {cs['anomalous_windows']} anormales "
            f"couvrant <b>{cs['total_attack_episodes']} épisodes d'attaque</b>, incluant des variantes furtives inédites).<br/>"
            "• <b>Garantie zéro fuite de labels</b> : les fichiers JSON CloudTrail ne contiennent aucun champ d'étiquette ; "
            "les annotations sont stockées dans des fichiers CSV externes et purgées par le validateur Pydantic.",
            body,
        )
    )
    story.append(Paragraph("Les 3 scénarios d'attaque IAM évalués (S1) :", h2))
    story.append(
        Paragraph(
            "1. <b>SC1 — Escalade de privilèges IAM</b> : attachement de politiques gérées administrateur "
            "(AdministratorAccess), injection inline wildcard (*), changement de version par défaut, plus une variante "
            "inédite hors-échantillon par chaîne indirecte <i>iam:PassRole + lambda:CreateFunction</i> sans joker '*'.<br/>"
            "2. <b>SC2 — Reconnaissance IAM & persistance par clés</b> : rafale d'énumération List*/Get* ponctuée d'erreurs "
            "AccessDenied (Fenêtre 1), suivie 17 minutes plus tard de CreateAccessKey/CreateLoginProfile sur un tiers (Fenêtre 2).<br/>"
            "3. <b>SC3 — Évasion CloudTrail & porte dérobée Cross-Account</b> : échecs ConsoleLogin, connexion sans MFA, "
            "StopLogging et ouverture d'AssumeRole vers un compte externe, incluant en test une variante furtive interne "
            "(1 seul appel de jour avec MFA depuis une IP d'entreprise).",
            body,
        )
    )

    # Section 3
    story.append(Paragraph("3. Ingénierie Comportementale pandas (S4) & Modèles IA (S3 / S5)", h1))
    story.append(
        Paragraph(
            "Chaque couple (identité, fenêtre de 15 min) est transformé par <b>pandas</b> en un vecteur numérique de "
            "<b>16 variables comportementales</b> : volume d'événements, diversité d'API, cadence par minute, ratios hors "
            "heures ouvrées / IP externe / absence de MFA, taux d'erreurs, échecs ConsoleLogin, compteurs de reconnaissance "
            "et d'écriture IAM, signaux sémantiques de politiques (admin/wildcard, écriture croisée inter-identités, "
            "confiance externe, sabotage CloudTrail, chaîne PassRole) et ratio de volume rapporté à la moyenne historique "
            "propre à chaque identité (calculée uniquement sur le train normal).",
            body,
        )
    )
    story.append(RLImage(str(charts["importance"]), width=16.0 * cm, height=8.3 * cm))
    story.append(Spacer(1, 0.3 * cm))

    story.append(PageBreak())

    # Section 4 — Quantitative Results
    story.append(Paragraph("4. Résultats Quantitatifs Hors-Échantillon (S5 & S8)", h1))
    tbl_data = [
        ["Approche évaluée", "Précision", "Recall (Fen.)", "F1-Score", "FPR Global", "ROC-AUC", "PR-AUC", "TP / FP / FN / TN"]
    ]
    for k in ("baseline", "isolation_forest", "random_forest", "hybrid"):
        m = gm[k]
        tbl_data.append(
            [
                m["label"],
                f"{m['precision']:.3f}",
                f"{m['recall']:.3f}",
                f"{m['f1']:.3f}",
                f"{m['fpr']:.3f}",
                f"{m['roc_auc']:.3f}",
                f"{m['pr_auc']:.3f}",
                f"{m['tp']} / {m['fp']} / {m['fn']} / {m['tn']}",
            ]
        )
    t_glob = Table(tbl_data, colWidths=[4.3 * cm, 1.6 * cm, 1.9 * cm, 1.6 * cm, 1.8 * cm, 1.6 * cm, 1.5 * cm, 2.7 * cm])
    t_glob.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(t_glob)
    story.append(Spacer(1, 0.35 * cm))
    story.append(RLImage(str(charts["recall"]), width=16.0 * cm, height=8.1 * cm))
    story.append(Spacer(1, 0.25 * cm))
    story.append(RLImage(str(charts["fpr"]), width=16.0 * cm, height=8.0 * cm))

    story.append(PageBreak())

    story.append(Paragraph("5. Analyse du Délai de Détection Δt et Post-Mortem des Erreurs (S8)", h1))
    story.append(RLImage(str(charts["latency"]), width=16.0 * cm, height=8.0 * cm))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "<b>Enseignements scientifiques majeurs (sans complaisance) :</b><br/>"
            "• <b>Compromis Précision vs Couverture comportementale</b> : La Baseline heuristique affiche <b>0 % de faux "
            "positifs</b> et détecte instantanément le sabotage CloudTrail (SC3 Δt = 0 s), mais son Recall global plafonne "
            "à <b>60,0 %</b> car elle est aveugle aux phases de reconnaissance pure (SC2 Fenêtre 1, décalant sa détection à "
            "<b>1 050 s</b> soit 17,5 min) ainsi qu'aux escalades indirectes <i>PassRole + Lambda</i> sans joker '*'.<br/>"
            "• <b>Forces et coût d'Isolation Forest (non supervisé)</b> : Sans aucun label d'attaque, Isolation Forest bondit "
            "à <b>86,7 % de Recall</b> et détecte 100 % des reconnaissances SC2 dès la première fenêtre (585 s). En "
            "contrepartie, il génère <b>9 faux positifs (FPR = 5,0 %)</b>, concentrés à 67 % sur l'administratrice légitime "
            "<b>alice.martin (FPR = 40,0 %)</b> lors de ses sprints planifiés de maintenance IAM : une rareté statistique "
            "n'est pas nécessairement malveillante.<br/>"
            "• <b>Preuve expérimentale du biais de distribution supervisé (Random Forest)</b> : Bien que la Random Forest "
            "atteigne F1 = 0,966, elle <b>rate l'épisode EV-SC3-04</b> (faux négatif : 1 seul appel UpdateAssumeRolePolicy "
            "exécuté de jour avec MFA depuis une IP interne), car à l'entraînement toutes les attaques SC3 provenaient d'IP "
            "externes sans MFA. Seule l'hybridation Règles + ML couvre les 12/12 épisodes.",
            body,
        )
    )

    story.append(Paragraph("6. Pourquoi les Données Simulées ne Prouvent PAS une Généralisation Cloud", h1))
    for lim in report["cloud_generalization_limits"]:
        story.append(Paragraph(f"• <b>{lim['id']} — {lim['title']}</b> : {lim['detail']}", body))

    story.append(Paragraph("7. Protocole de Démonstration pour la Soutenance (S9)", h1))
    story.append(
        Paragraph(
            "Dans le dashboard <b>Streamlit</b> (connecté à FastAPI) :<br/>"
            "1. Cliquer sur <b>1️⃣ Importer Activité Normale (95 évts)</b> : le validateur Pydantic accepte les 95 "
            "événements sur 8 identités ; Baseline, Random Forest et le score Hybride affichent <b>0 utilisateur en anomalie</b>.<br/>"
            "2. Cliquer sur <b>2️⃣ + Injecter Escalade Privilèges (SC1)</b> : la séquence compromise de <i>bob.dupont</i> "
            "s'ajoute au flux ; la chronologie affiche immédiatement le pic critique, les 3 scores convergent au-dessus du "
            "seuil et l'onglet Investigation expose les règles déclenchées (R01, R02), les écarts σ d'Isolation Forest et "
            "les variables dominantes de la Random Forest.",
            body,
        )
    )

    doc.build(story)


def generate_pptx_slides(report: dict, charts: dict[str, Path], out_pptx: Path, out_notes: Path) -> None:
    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    DARK = RGBColor(15, 23, 42)
    BLUE = RGBColor(30, 64, 175)
    MUTED = RGBColor(71, 85, 105)
    LIGHT_BG = RGBColor(248, 250, 252)

    def _header(slide, title: str, subtitle: str = "") -> None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = DARK
        bar.line.fill.background()
        tf = bar.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        if subtitle:
            p2 = tf.add_paragraph()
            p2.text = subtitle
            p2.font.size = Pt(12)
            p2.font.color.rgb = RGBColor(148, 163, 184)

    def _bullets(slide, items: list[str], left=0.6, top=1.35, width=12.1, height=5.6, font_pt=16) -> None:
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = box.text_frame
        tf.word_wrap = True
        for i, txt in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"• {txt}"
            p.font.size = Pt(font_pt)
            p.font.color.rgb = DARK
            p.space_after = Pt(10)

    gm = report["global_metrics"]
    cs = report["corpus_summary"]

    # Slide 1 — Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    box = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(4.5))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "PROJET 13 — CloudTrail Sentinel"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p2 = tf.add_paragraph()
    p2.text = "Détection d'anomalies IAM sur journaux AWS CloudTrail JSON\nBaseline Heuristique vs Isolation Forest vs Random Forest"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(147, 197, 253)
    p2.space_before = Pt(16)
    p3 = tf.add_paragraph()
    p3.text = "Stack : Python · pandas · Pydantic · scikit-learn · FastAPI · Streamlit (Sans compte AWS payant)"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(28)

    # Slide 2 — Problem & Architecture
    s2 = prs.slides.add_slide(blank)
    _header(s2, "1. Problématique & Architecture (Entrée → Sortie)", "De l'événement JSON brut aux indices d'investigation explicables")
    _bullets(
        s2,
        [
            "Problème : Les journaux AWS CloudTrail IAM mélangent des milliers d'actions normales (devs, CI/CD, audits) et des compromissions discrètes.",
            "Validation stricte (Pydantic v2) : contrôle du schéma officiel CloudTrail v1.09, déduplication eventID et purge anti-fuite de labels.",
            "Agrégation comportementale (pandas — S4) : regroupement par (identité IAM, fenêtre de 15 min) → 16 variables numériques.",
            "Triple moteur évalué (S3 & S5) : Baseline Règles (R01..R07) + Isolation Forest (non supervisé) + Random Forest (supervisé).",
            "Exposition (S6 & S7) : API REST FastAPI (/api/validate, /api/session/*, /api/evaluation) + Dashboard interactif Streamlit.",
        ],
    )

    # Slide 3 — S1 & S2 Corpus & 3 Scenarios
    s3 = prs.slides.add_slide(blank)
    _header(s3, "2. Corpus Annoté & 3 Scénarios IAM Suspects (S1 & S2)", "Séparation temporelle stricte Train (1 277 évts) / Test hors-échantillon (1 103 évts)")
    _bullets(
        s3,
        [
            "8 identités simulées réalistes : 4 développeurs, alice.martin (admin IAM légitime), frank.ops (SRE de nuit avec MFA), ci-terraform-deployer, sec-auditor-role.",
            "Scénario 1 — Escalade de privilèges : AdministratorAccess, inline wildcard '*', SetDefaultPolicyVersion + variante furtive inédite iam:PassRole + Lambda.",
            "Scénario 2 — Reconnaissance & Persistance : rafale d'énumération List*/Get* (+ erreurs AccessDenied) puis CreateAccessKey sur un tiers 17 min après.",
            "Scénario 3 — Évasion & Backdoor : brute-force ConsoleLogin, connexion sans MFA, StopLogging CloudTrail et relation AssumeRole externe (+ variante 1 appel interne).",
            "Zéro fuite de données : aucun champ label dans les fichiers JSON ; annotations isolées dans des CSV externes.",
        ],
    )

    # Slide 4 — S4 Feature Engineering & RF Importances
    s4 = prs.slides.add_slide(blank)
    _header(s4, "3. Extraction Comportementale pandas (S4)", "16 variables par (identité, fenêtre 15 min) et poids appris par Random Forest")
    _bullets(
        s4,
        [
            "Volumétrie & cadence : event_count, unique_event_names, events_per_minute, volume_vs_identity_baseline.",
            "Contexte d'accès : off_hours_ratio, external_ip_ratio, no_mfa_ratio, error_rate, failed_login_count.",
            "Sémantique sécurité IAM : iam_recon_count, iam_write_count, admin_or_wildcard_count, cross_identity_write_count, external_trust_count, logging_tamper_count, passrole_chain_count.",
        ],
        left=0.5, top=1.3, width=5.3, height=5.5, font_pt=14,
    )
    s4.shapes.add_picture(str(charts["importance"]), Inches(5.9), Inches(1.4), width=Inches(7.0))

    # Slide 5 — S5 Recall Comparison by Scenario
    s5 = prs.slides.add_slide(blank)
    _header(s5, "4. Comparaison par Scénario : Règles vs IF vs RF (S5)", f"Mesurée sur {cs['total_windows']} fenêtres hors-échantillon ({cs['total_attack_episodes']} épisodes)")
    s5.shapes.add_picture(str(charts["recall"]), Inches(0.6), Inches(1.4), width=Inches(7.4))
    _bullets(
        s5,
        [
            f"Baseline Règles : Précision 1.00, Recall {gm['baseline']['recall']:.2f} — aveugle à la recon pure (SC2) et à PassRole sans '*'.",
            f"Isolation Forest : Recall bondit à {gm['isolation_forest']['recall']:.2f} sans aucun label d'attaque (100% sur SC2 !).",
            f"Random Forest : F1 = {gm['random_forest']['f1']:.3f} (Recall {gm['random_forest']['recall']:.2f}), mais manque le cas furtif interne EV-SC3-04.",
            "Hybride (Règles ∪ ML) : 12/12 épisodes détectés grâce à la complémentarité signatures + comportement.",
        ],
        left=8.15, top=1.5, width=4.8, height=5.4, font_pt=14,
    )

    # Slide 6 — S8 FPR per Identity
    s6 = prs.slides.add_slide(blank)
    _header(s6, "5. Analyse des Faux Positifs par Identité IAM (S8)", "Pourquoi l'anomalie statistique non supervisée diffère de la malveillance")
    s6.shapes.add_picture(str(charts["fpr"]), Inches(0.6), Inches(1.4), width=Inches(7.4))
    _bullets(
        s6,
        [
            "Baseline & Random Forest : 0 faux positif (FPR = 0.0%) sur les 182 fenêtres normales.",
            "Isolation Forest : 9 faux positifs (FPR global = 5.0%), dont 6 concentrés sur alice.martin (FPR = 40%).",
            "Explication : tous les 3 jours, alice.martin réalise un sprint légitime de maintenance IAM (création de comptes de service + rotation de sa propre clé).",
            "Leçon IA : Isolation Forest mesure la rareté statistique, pas l'autorisation métier.",
        ],
        left=8.15, top=1.5, width=4.8, height=5.4, font_pt=14,
    )

    # Slide 7 — S8 Detection Latency
    s7 = prs.slides.add_slide(blank)
    _header(s7, "6. Délai de Détection Δt par Scénario (S8)", "Compromis fondamental : détection événementielle immédiate vs fenêtre d'agrégation 15 min")
    s7.shapes.add_picture(str(charts["latency"]), Inches(0.6), Inches(1.4), width=Inches(7.4))
    _bullets(
        s7,
        [
            "Sur actions critiques directes (SC1, SC3) : les règles détectent à l'événement près (0 à 53 s) contre ~500-580 s d'attente de clôture de fenêtre ML.",
            "Sur attaque multi-étapes avec reconnaissance (SC2) : Isolation Forest & Random Forest détectent dès la Fenêtre 1 (585 s) alors que la Baseline attend CreateAccessKey en Fenêtre 2 (1 050 s = 17,5 min) !",
        ],
        left=8.15, top=1.5, width=4.8, height=5.4, font_pt=14,
    )

    # Slide 8 — Critical Limits & Soutenance Demo
    s8 = prs.slides.add_slide(blank)
    _header(s8, "7. Limites de Généralisation Cloud & Démo Soutenance (S8 & S9)", "Analyse critique sans complaisance")
    _bullets(
        s8,
        [
            "Pourquoi les données simulées ne suffisent PAS à prouver une généralisation cloud :",
            "  1) Bruit réel AWS (Terraform, EKS, AutoScaling, SSO) beaucoup plus volatile → explosion du FPR non supervisé sans recalibrage.",
            "  2) Concept Drift : création continue de nouveaux rôles/comptes rendant un Random Forest statique rapidement obsolète (illustré par le faux négatif EV-SC3-04 !).",
            "  3) Attaque Low-and-Slow : espacer les appels de >15 min dilue l'agrégation temporelle.",
            "Démonstration Live Streamlit (S9) : Étape 1 Importer 00_normal_activity.json (0 alerte) → Étape 2 Injecter 01_sc1_privilege_escalation.json (pic critique bob.dupont + indices d'investigation).",
        ],
        font_pt=15,
    )

    prs.save(str(out_pptx))

    notes_md = f"""# Notes Orales de Soutenance — PROJET 13 : CloudTrail Sentinel

## Déroulement conseillé (10–12 minutes)
1. **Slide 1–2 (Contexte & Architecture)** : Rappeler l'objectif centré sur AWS CloudTrail IAM, la validation stricte Pydantic, l'agrégation pandas par fenêtre de 15 minutes et la comparaison Règles vs Isolation Forest vs Random Forest.
2. **Slide 3–4 (Données & Variables comportementales)** : Insister sur l'absence totale de fuite de labels (JSON purs, labels CSV séparés) et expliquer les 16 variables comportementales.
3. **Slide 5–7 (Résultats S8 hors-échantillon)** :
   - **Baseline** : Précision `1.000`, Recall `{gm['baseline']['recall']:.3f}`, FPR `0.000` — rapide sur signatures connues (`0s` sur SC3), aveugle à la reconnaissance SC2 (`1050s`) et à `PassRole`.
   - **Isolation Forest** : Recall `{gm['isolation_forest']['recall']:.3f}` sans aucun label d'attaque (`100%` sur SC2 dès `585s`), mais FPR `{gm['isolation_forest']['fpr']:.3f}` concentré sur l'admin légitime `alice.martin` (`40%`).
   - **Random Forest** : F1 `{gm['random_forest']['f1']:.3f}`, mais son unique faux négatif (`EV-SC3-04`, action interne de jour avec MFA) démontre concrètement le risque de sur-apprentissage du contexte simulé !
4. **Slide 8 + Démo Live Streamlit (`streamlit run dashboard/app.py`)** :
   - Cliquer sur **1️⃣ Importer Activité Normale** (`95` événements → `0` fausse alerte).
   - Cliquer sur **2️⃣ + Injecter Escalade Privilèges (SC1)** → montrer `bob.dupont` en critique, la chronologie, les 3 scores et les indices d'investigation.
"""
    out_notes.write_text(notes_md, encoding="utf-8")


def main() -> None:
    report = json.loads((ARTIFACTS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    charts = generate_charts(report, DOCS_FIGURES_DIR)
    print("Generated charts:", [p.name for p in charts.values()])

    pdf_path = ROOT / "report" / "PROJET13_CloudTrail_Sentinel_Rapport.pdf"
    generate_pdf_report(report, charts, pdf_path)
    print(f"Generated PDF report: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")

    pptx_path = ROOT / "presentation" / "PROJET13_CloudTrail_Sentinel_Soutenance.pptx"
    notes_path = ROOT / "presentation" / "NOTES_ORALES.md"
    generate_pptx_slides(report, charts, pptx_path, notes_path)
    print(f"Generated PPTX slides: {pptx_path} ({pptx_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
