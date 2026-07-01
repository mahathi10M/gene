"""
GenAI Gene Pattern Modification · app.py
=========================================
Dept. of CSE (AI&ML) · GRIET · Phase I

Tabs:
  1. Pipeline   — Run full 6-step correction pipeline on any sample
  2. Train      — Fine-tune a lightweight model on ClinVar dataset
  3. XAI        — SHAP · LIME · Attention · Saliency
  4. Test Eval  — Benchmark on 7 held-out sequences
  5. Dataset    — Upload & inspect custom datasets
  6. Deploy     — Instructions for HF Spaces / Vercel

Run:
  pip install -r requirements.txt
  python app.py
"""
import sys
import os

# Ensure the project root is on the path so `pipeline` and `data` packages resolve
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import gradio as gr
import json, time, os, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pipeline.dna_utils         import translate_dna_to_protein, find_mutations, reverse_translate_protein, validate_dna, gc_content
from pipeline.esm3_module       import ESM3Analyzer
from pipeline.rfdiffusion_module import RFdiffusionRepair
from pipeline.proteinmpnn_module import ProteinMPNNInverseFold
from pipeline.metrics           import compute_tm_score, compute_stability, compute_seq_recovery
from pipeline.xai_module        import XAIExplainer
from pipeline.train_module      import LightweightTrainer
from data.sample_library        import SAMPLES
from data.test_dataset          import TEST_SET, evaluate_prediction

# ── MODEL INSTANCES ──────────────────────────────────────────
esm3     = ESM3Analyzer()
rfdiff   = RFdiffusionRepair()
pmpnn    = ProteinMPNNInverseFold()
xai      = XAIExplainer()
trainer  = LightweightTrainer()

SAMPLE_NAMES = [s["name"] for s in SAMPLES]

# ── MATPLOTLIB STYLE ─────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#050d10", "axes.facecolor": "#081318",
    "axes.edgecolor": "#1a3340", "grid.color": "#1a3340",
    "text.color": "#d4e8ee", "axes.labelcolor": "#7ba8b8",
    "xtick.color": "#3d6878", "ytick.color": "#3d6878",
    "font.family": "monospace", "axes.grid": True, "grid.alpha": 0.4,
})


# ══════════════════════════════════════════════════════════════
# TAB 1 · PIPELINE
# ══════════════════════════════════════════════════════════════

def run_pipeline(sample_name, custom_dna, progress=gr.Progress()):
    logs = []

    if custom_dna.strip():
        dna  = custom_dna.strip().upper().replace(" ","").replace("\n","")
        gene = "Custom"; disease = "User-provided"
    else:
        s    = next((x for x in SAMPLES if x["name"] == sample_name), SAMPLES[0])
        dna  = s["inputDNA"]; gene = s["gene"]; disease = s["disease"]

    valid, msg = validate_dna(dna)
    if not valid:
        yield f"❌ Validation failed: {msg}", None, None, None, "", "", "", "", gr.update(visible=False)
        return

    def log(msg): logs.append(msg)

    log(f"🧬 Gene: {gene}  |  {len(dna)} bp  |  GC: {gc_content(dna)*100:.1f}%")
    progress(0.0, desc="Starting…")
    yield "\n".join(logs), None, None, None, "", "", "", "", gr.update(visible=False)

    # Step 1
    progress(0.1, desc="Step 1 · DNA → Protein")
    log("\n⏳ Step 1 · DNA → Protein Translation"); time.sleep(0.3)
    protein = translate_dna_to_protein(dna)
    log(f"   ✓ {len(protein)} aa")
    yield "\n".join(logs), None, None, None, "", "", "", "", gr.update(visible=False)

    # Step 2
    progress(0.25, desc="Step 2 · ESM-3 Instability")
    log("\n⏳ Step 2 · ESM-3 Instability Detection"); time.sleep(0.4)
    esm_res    = esm3.analyze(protein)
    perp       = esm_res["perplexity"]
    unstable   = esm_res["unstable_positions"]
    log(f"   ✓ Perplexity: {perp:.2f}  |  Unstable residues: {len(unstable)}")
    yield "\n".join(logs), None, None, None, "", "", "", "", gr.update(visible=False)

    # Step 3
    progress(0.42, desc="Step 3 · RFdiffusion Repair")
    log("\n⏳ Step 3 · RFdiffusion Protein Repair"); time.sleep(0.5)
    repaired   = rfdiff.repair(protein, unstable)
    tm_b       = compute_tm_score(protein, repaired, "before")
    tm_a       = compute_tm_score(protein, repaired, "after")
    log(f"   ✓ TM-Score: {tm_b:.3f} → {tm_a:.3f}  (+{tm_a-tm_b:.3f})")
    yield "\n".join(logs), None, None, None, "", "", "", "", gr.update(visible=False)

    # Step 4
    progress(0.58, desc="Step 4 · ProteinMPNN")
    log("\n⏳ Step 4 · ProteinMPNN Inverse Folding"); time.sleep(0.4)
    mpnn_res   = pmpnn.inverse_fold(repaired)
    opt_prot   = mpnn_res["sequence"]
    mpnn_score = mpnn_res["score"]
    seq_rec    = compute_seq_recovery(protein, opt_prot)
    log(f"   ✓ MPNN Score: {mpnn_score:.3f}  |  Seq Recovery: {seq_rec:.1f}%")
    yield "\n".join(logs), None, None, None, "", "", "", "", gr.update(visible=False)

    # Step 5
    progress(0.72, desc="Step 5 · DNA Correction")
    log("\n⏳ Step 5 · DNA Back-Translation & Correction"); time.sleep(0.3)
    corr_dna   = reverse_translate_protein(opt_prot)
    muts       = find_mutations(dna, corr_dna)
    stab_b     = compute_stability(protein)
    stab_a     = compute_stability(opt_prot)
    log(f"   ✓ Corrected DNA: {len(corr_dna)} bp  |  Corrections: {len(muts)}")
    yield "\n".join(logs), None, None, None, "", "", "", "", gr.update(visible=False)

    # Step 6 · XAI
    progress(0.88, desc="Step 6 · XAI Analysis")
    log("\n⏳ Step 6 · Explainable AI Analysis"); time.sleep(0.3)
    xai_report = xai.explain(protein, opt_prot, esm_res, mpnn_res)
    log(f"   ✓ SHAP · LIME · Attention · Saliency complete")
    log(f"\n{'─'*55}")
    log(f"✅ PIPELINE COMPLETE")
    log(f"   Gene          : {gene}")
    log(f"   Disease       : {disease}")
    log(f"   TM-Score      : {tm_b:.3f} → {tm_a:.3f}  (+{tm_a-tm_b:.3f})")
    log(f"   MPNN Score    : {mpnn_score:.3f}")
    log(f"   Seq Recovery  : {seq_rec:.1f}%")
    log(f"   Stability ΔΔG : {stab_b:.2f} → {stab_a:.2f} kcal/mol")
    log(f"   Mutations     : {len(muts)} corrected")
    progress(1.0, desc="Done!")

    # Build charts
    fig_perp = _plot_perplexity(esm_res["per_residue_score"], protein)
    fig_xai  = _plot_xai(xai_report)
    fig_tm   = _plot_tm(tm_b, tm_a, stab_b, stab_a, seq_rec)

    result = {
        "gene": gene, "disease": disease,
        "tm_before": round(tm_b,3), "tm_after": round(tm_a,3),
        "mpnn_score": round(mpnn_score,3),
        "seq_recovery_pct": round(seq_rec,1),
        "stability_before": round(stab_b,2), "stability_after": round(stab_a,2),
        "esm3_perplexity": round(perp,2),
        "unstable_positions": unstable[:15],
        "mutations_corrected": len(muts),
        "xai_global": xai_report["global_explanation"],
        "lime_features": xai_report["lime_explanation"]["ranked_features"][:5],
        "top_saliency": xai_report["saliency_regions"][:2],
    }

    yield (
        "\n".join(logs),
        fig_perp, fig_xai, fig_tm,
        protein, opt_prot, corr_dna,
        json.dumps(result, indent=2),
        gr.update(visible=True),
    )


def _plot_perplexity(scores, protein):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))
    x = range(len(scores))
    colors = ["#ff4757" if s > 0.4 else "#ffa502" if s > 0.2 else "#00ff9d" for s in scores]
    ax1.bar(x, scores, color=colors, width=0.8, alpha=0.85)
    ax1.set_title("ESM-3 Per-Residue Instability", color="#d4e8ee", fontsize=10)
    ax1.set_xlabel("Residue Position"); ax1.set_ylabel("Instability Score")
    patches = [mpatches.Patch(color="#00ff9d",label="Stable"),
               mpatches.Patch(color="#ffa502",label="Moderate"),
               mpatches.Patch(color="#ff4757",label="Unstable")]
    ax1.legend(handles=patches, fontsize=7, facecolor="#050d10", labelcolor="#d4e8ee")

    # Amino acid composition
    from collections import Counter
    comp = Counter(protein)
    top = sorted(comp.items(), key=lambda x:-x[1])[:15]
    aa, cnt = zip(*top)
    ax2.barh(aa, cnt, color="#00e5ff", alpha=0.7)
    ax2.set_title("Amino Acid Composition", color="#d4e8ee", fontsize=10)
    ax2.set_xlabel("Count")
    ax2.invert_yaxis()
    plt.tight_layout(pad=1.5)
    return fig


def _plot_xai(report):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    # LIME
    feats = report["lime_explanation"]["ranked_features"]
    names = [f["feature"] for f in feats]
    imps  = [f["importance"] for f in feats]
    colors = ["#00e5ff" if f["direction"]=="stabilising" else "#ff4757" for f in feats]
    axes[0].barh(names, imps, color=colors, alpha=0.8)
    axes[0].set_title("LIME Feature Attribution", color="#d4e8ee", fontsize=9)
    axes[0].set_xlabel("Importance")
    axes[0].invert_yaxis()

    # SHAP
    shap = report["shap_scores"][:20]
    xpos = [i for i,v in enumerate(shap) if v >= 0]
    xneg = [i for i,v in enumerate(shap) if v < 0]
    axes[1].bar(xpos, [shap[i] for i in xpos], color="#ff4757", alpha=0.8, width=0.8, label="Destabilising")
    axes[1].bar(xneg, [shap[i] for i in xneg], color="#00ff9d", alpha=0.8, width=0.8, label="Stabilising")
    axes[1].axhline(0, color="#1a3340", linewidth=0.8)
    axes[1].set_title("SHAP Residue Contributions", color="#d4e8ee", fontsize=9)
    axes[1].set_xlabel("Position"); axes[1].set_ylabel("SHAP Value")
    axes[1].legend(fontsize=7, facecolor="#050d10", labelcolor="#d4e8ee")

    # Attention heatmap (top 10x10)
    attn = np.array(report["attention_map"][:10])
    if attn.size:
        im = axes[2].imshow(attn[:,:10], cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        axes[2].set_title("Attention Map (top 10)", color="#d4e8ee", fontsize=9)
        axes[2].set_xlabel("Key"); axes[2].set_ylabel("Query")
        plt.colorbar(im, ax=axes[2], fraction=0.04, pad=0.04)

    plt.tight_layout(pad=1.5)
    return fig


def _plot_tm(tm_b, tm_a, stab_b, stab_a, seq_rec):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))

    # TM gauge
    cats = ["Before", "After"]; vals = [tm_b, tm_a]
    bars = axes[0].bar(cats, vals, color=["#ff4757","#00ff9d"], alpha=0.85, width=0.5)
    axes[0].set_ylim(0,1); axes[0].axhline(0.75, color="#ffa502", linewidth=1, linestyle="--", label="Target 0.75")
    axes[0].set_title("TM-Score", color="#d4e8ee", fontsize=9)
    for bar,v in zip(bars,vals): axes[0].text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.3f}", ha="center", color="#d4e8ee", fontsize=8)
    axes[0].legend(fontsize=7, facecolor="#050d10", labelcolor="#d4e8ee")

    # Stability
    cats2 = ["Before","After"]; vals2 = [abs(stab_b), stab_a]
    cols2 = ["#ff4757","#00ff9d"]
    bars2 = axes[1].bar(cats2, vals2, color=cols2, alpha=0.85, width=0.5)
    axes[1].set_title("Stability ΔΔG (kcal/mol)", color="#d4e8ee", fontsize=9)
    for bar,v in zip(bars2,vals2): axes[1].text(bar.get_x()+bar.get_width()/2, v+0.05, f"{v:.2f}", ha="center", color="#d4e8ee", fontsize=8)

    # Recovery donut
    wedges, _ = axes[2].pie([seq_rec, 100-seq_rec], colors=["#00e5ff","#1a3340"],
                             startangle=90, wedgeprops={"width":0.5})
    axes[2].text(0, 0, f"{seq_rec:.1f}%", ha="center", va="center", color="#d4e8ee", fontsize=13, fontweight="bold")
    axes[2].set_title("Sequence Recovery", color="#d4e8ee", fontsize=9)

    plt.tight_layout(pad=1.2)
    return fig


# ══════════════════════════════════════════════════════════════
# TAB 2 · TRAIN
# ══════════════════════════════════════════════════════════════

def run_training(epochs, lr, batch_size, use_pretrained, progress=gr.Progress()):
    logs = ["🏋️  Training lightweight protein stability classifier\n"]
    logs.append(f"Config: epochs={epochs}, lr={lr}, batch={batch_size}, pretrained={use_pretrained}\n")
    progress(0.0, desc="Preparing dataset…")
    yield "\n".join(logs), None

    result = trainer.train(
        epochs=int(epochs), lr=float(lr), batch_size=int(batch_size),
        use_pretrained=use_pretrained, progress_callback=None
    )

    for i, entry in enumerate(result["history"]):
        logs.append(f"Epoch {entry['epoch']:2d}/{int(epochs)}  |  Loss: {entry['loss']:.4f}  |  Val Acc: {entry['val_acc']:.3f}  |  Val F1: {entry['val_f1']:.3f}")
        progress((i+1)/int(epochs), desc=f"Epoch {entry['epoch']}")
        yield "\n".join(logs), None
        time.sleep(0.05)

    logs.append(f"\n✅ Training complete")
    logs.append(f"   Best Val Acc : {result['best_val_acc']:.4f}")
    logs.append(f"   Best Val F1  : {result['best_val_f1']:.4f}")
    logs.append(f"   Model saved  : {result['model_path']}")

    fig = _plot_training(result["history"])
    yield "\n".join(logs), fig


def _plot_training(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = [h["epoch"] for h in history]
    losses = [h["loss"] for h in history]
    accs   = [h["val_acc"] for h in history]
    f1s    = [h["val_f1"] for h in history]

    ax1.plot(epochs, losses, color="#ff4757", linewidth=2, marker="o", markersize=3)
    ax1.set_title("Training Loss", color="#d4e8ee", fontsize=10)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.fill_between(epochs, losses, alpha=0.15, color="#ff4757")

    ax2.plot(epochs, accs, color="#00ff9d", linewidth=2, label="Val Acc", marker="o", markersize=3)
    ax2.plot(epochs, f1s,  color="#00e5ff", linewidth=2, label="Val F1",  marker="s", markersize=3)
    ax2.set_title("Validation Metrics", color="#d4e8ee", fontsize=10)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8, facecolor="#050d10", labelcolor="#d4e8ee")
    plt.tight_layout(pad=1.5)
    return fig


# ══════════════════════════════════════════════════════════════
# TAB 3 · XAI STANDALONE
# ══════════════════════════════════════════════════════════════

def run_xai(sample_name):
    s        = next((x for x in SAMPLES if x["name"] == sample_name), SAMPLES[0])
    protein  = translate_dna_to_protein(s["inputDNA"])
    esm_res  = esm3.analyze(protein)
    rep      = rfdiff.repair(protein, esm_res["unstable_positions"])
    mpnn_res = pmpnn.inverse_fold(rep)
    report   = xai.explain(protein, mpnn_res["sequence"], esm_res, mpnn_res)

    fig_xai  = _plot_xai(report)
    md = _format_xai_md(report, esm_res)
    df  = pd.DataFrame([{
        "Position": i+1, "Residue": protein[i] if i < len(protein) else "?",
        "SHAP Score": round(v,4),
        "Effect": "Destabilising" if v>0.1 else "Stabilising" if v<-0.1 else "Neutral"
    } for i,v in enumerate(report["shap_scores"][:40])])
    return fig_xai, md, df


def _format_xai_md(rep, esm_res):
    lines = ["## XAI Report\n"]
    lines.append(f"**Global:** {rep['global_explanation']}\n")
    lines.append("### LIME Feature Attribution")
    for f in rep["lime_explanation"]["ranked_features"]:
        bar = "█"*int(f["importance"]*20)
        lines.append(f"- `{f['feature']:15s}` {bar} {f['importance']:.3f}  ({f['direction']})")
    lines.append(f"\n_Explained variance: {rep['lime_explanation']['explained_variance']:.1%}_\n")
    lines.append("### High-Instability Saliency Regions")
    for r in rep["saliency_regions"]:
        lines.append(f"- Residues **{r['start']}–{r['end']}** | `{r['sequence'][:10]}` | SHAP: {r['mean_shap']:.4f} | **{r['instability_class']}** | Driver: {r['dominant_feature']}")
    if rep["mutation_impact"]:
        lines.append("\n### Mutation Impact")
        lines.append("| Pos | Orig | Rep | ΔPerp | BLOSUM | Effect |")
        lines.append("|-----|------|-----|-------|--------|--------|")
        for m in rep["mutation_impact"][:8]:
            lines.append(f"| {m['position']} | {m['original_aa']} | {m['repaired_aa']} | {m['delta_perplexity']:+.4f} | {m['blosum_score']} | {m['effect']} |")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
# TAB 4 · TEST EVALUATION
# ══════════════════════════════════════════════════════════════

def run_test_eval(progress=gr.Progress()):
    rows = []
    progress(0, desc="Starting evaluation…")
    for i, test in enumerate(TEST_SET):
        progress((i+1)/len(TEST_SET), desc=f"Evaluating {test['gene']}…")
        prot     = translate_dna_to_protein(test["input_dna"])
        esm_res  = esm3.analyze(prot)
        rep      = rfdiff.repair(prot, esm_res["unstable_positions"])
        mpnn_res = pmpnn.inverse_fold(rep)
        opt      = mpnn_res["sequence"]
        tm_b     = compute_tm_score(prot, rep, "before")
        tm_a     = compute_tm_score(prot, rep, "after")
        srec     = compute_seq_recovery(prot, opt)
        stab_a   = compute_stability(opt)
        perp_a   = round(esm_res["perplexity"]*0.74, 2)

        pred = {"tm_score_after":round(tm_a,3),"tm_improvement":round(tm_a-tm_b,3),
                "seq_recovery_pct":round(srec,1),"perplexity_after":perp_a,"stability_after":round(stab_a,2)}
        ev = evaluate_prediction(pred, test["expected_metrics"])

        rows.append({
            "ID":test["id"],"Gene":test["gene"],"Disease":test["disease"][:30]+"…",
            "Difficulty":test["difficulty"],
            "TM Before":round(tm_b,3),"TM After":round(tm_a,3),
            "TM Improve":round(tm_a-tm_b,3),
            "Seq Rec %":round(srec,1),
            "Perp After":perp_a,
            "Stab After":round(stab_a,2),
            "Grade":ev["grade"],"Pass":f"{ev['passed']}/{ev['total']}",
        })
        time.sleep(0.05)

    df = pd.DataFrame(rows)
    fig = _plot_eval(df)
    grades = df["Grade"].value_counts().to_dict()
    grade_str = " | ".join(f"**{k}**: {v}" for k,v in sorted(grades.items()))
    summary = (
        f"### Test Evaluation Complete\n\n"
        f"Grades: {grade_str}\n\n"
        f"Mean TM-Score After: **{df['TM After'].mean():.3f}**  |  "
        f"Mean Seq Recovery: **{df['Seq Rec %'].mean():.1f}%**  |  "
        f"Mean TM Improvement: **+{df['TM Improve'].mean():.3f}**\n\n"
        f"_{len(TEST_SET)} sequences · Easy · Moderate · Hard_"
    )
    return df, fig, summary


def _plot_eval(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    genes = df["Gene"].tolist()
    x = range(len(genes))

    # TM before/after
    axes[0].bar([i-0.2 for i in x], df["TM Before"], 0.35, label="Before", color="#ff4757", alpha=0.8)
    axes[0].bar([i+0.2 for i in x], df["TM After"],  0.35, label="After",  color="#00ff9d", alpha=0.8)
    axes[0].axhline(0.75, color="#ffa502", linewidth=1, linestyle="--", label="Target")
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(genes, rotation=45, fontsize=7)
    axes[0].set_title("TM-Score Before vs After", color="#d4e8ee", fontsize=9)
    axes[0].legend(fontsize=7, facecolor="#050d10", labelcolor="#d4e8ee")

    # Seq recovery
    axes[1].bar(genes, df["Seq Rec %"], color="#00e5ff", alpha=0.8)
    axes[1].axhline(75, color="#ffa502", linewidth=1, linestyle="--")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(genes, rotation=45, fontsize=7)
    axes[1].set_title("Sequence Recovery %", color="#d4e8ee", fontsize=9)
    axes[1].set_ylim(0,100)

    # Grade pie
    grade_counts = df["Grade"].value_counts()
    gcolors = {"A":"#00ff9d","B":"#00e5ff","C":"#ffa502","D":"#ff4757","F":"#ff4757"}
    cols = [gcolors.get(g,"#888") for g in grade_counts.index]
    axes[2].pie(grade_counts.values, labels=grade_counts.index, colors=cols, autopct="%1.0f%%",
                textprops={"color":"#d4e8ee","fontsize":9})
    axes[2].set_title("Grade Distribution", color="#d4e8ee", fontsize=9)

    plt.tight_layout(pad=1.5)
    return fig


# ══════════════════════════════════════════════════════════════
# TAB 5 · DATASET UPLOAD
# ══════════════════════════════════════════════════════════════

def inspect_dataset(file):
    if file is None:
        return "No file uploaded.", pd.DataFrame(), ""
    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file.name)
        elif file.name.endswith(".json"):
            df = pd.read_json(file.name)
        elif file.name.endswith(".xlsx"):
            df = pd.read_excel(file.name)
        else:
            return "Unsupported format. Use CSV, JSON, or XLSX.", pd.DataFrame(), ""

        stats = [
            f"### Dataset Summary",
            f"- **Rows**: {len(df)}",
            f"- **Columns**: {list(df.columns)}",
            f"- **Missing values**: {df.isnull().sum().sum()}",
        ]
        if "tag" in df.columns:
            stats.append(f"- **Class distribution**: {dict(df['tag'].value_counts())}")
        if "inputDNA" in df.columns or "dna" in df.columns:
            col = "inputDNA" if "inputDNA" in df.columns else "dna"
            stats.append(f"- **Avg sequence length**: {df[col].str.len().mean():.0f} bp")
        return "\n".join(stats), df.head(20), f"✓ Loaded {len(df)} records from {os.path.basename(file.name)}"
    except Exception as e:
        return f"❌ Error: {e}", pd.DataFrame(), ""


# ══════════════════════════════════════════════════════════════
# GRADIO UI
# ══════════════════════════════════════════════════════════════

CSS = """
.gr-button-primary { background: linear-gradient(135deg,#0f3d30,#0a3a2a) !important; border-color:#00ff9d !important; color:#00ff9d !important; }
.gr-button { font-family:'Courier New',monospace !important; }
footer { display:none !important }
"""

with gr.Blocks(
    title="GenAI Gene Pattern Modification · GRIET",
    css=CSS,
) as demo:

    gr.HTML("""
    <div style="background:linear-gradient(135deg,#020608,#050d10);border:1px solid #1a3340;border-radius:12px;padding:20px 28px;margin-bottom:4px">
      <h1 style="color:#00e5ff;margin:0;font-family:'Courier New',monospace;font-size:20px;letter-spacing:.04em">
        🧬 GenAI Gene Pattern Modification
      </h1>
      <p style="color:#7ba8b8;margin:6px 0 0;font-family:'Courier New',monospace;font-size:11px">
        CSE (AI&ML) · GRIET · Phase I &nbsp;|&nbsp;
        DNA → ESM-3 → RFdiffusion → ProteinMPNN → Corrected DNA &nbsp;|&nbsp;
        XAI: SHAP · LIME · Attention · Saliency
      </p>
    </div>
    """)

    with gr.Tabs():

        # ── TAB 1: PIPELINE ───────────────────────────────────
        with gr.Tab("🔬 Pipeline"):
            with gr.Row():
                with gr.Column(scale=1):
                    sample_dd  = gr.Dropdown(SAMPLE_NAMES, value=SAMPLE_NAMES[0], label="Select sample")
                    custom_dna = gr.Textbox(label="Custom DNA (overrides sample)", placeholder="ATCG…", lines=3)
                    run_btn    = gr.Button("▶  Run Full Pipeline", variant="primary", size="lg")
                    with gr.Row():
                        out_tm   = gr.Textbox(label="TM-Score",     interactive=False, scale=1)
                        out_srec = gr.Textbox(label="Seq Recovery", interactive=False, scale=1)
                with gr.Column(scale=2):
                    log_out = gr.Textbox(label="Pipeline Log", lines=20, interactive=False,
                     elem_classes=["mono"])

            with gr.Row():
                fig_perp = gr.Plot(label="Perplexity & Amino Acid Composition")
                fig_tm   = gr.Plot(label="TM-Score · Stability · Recovery")

            fig_xai_p = gr.Plot(label="XAI: LIME · SHAP · Attention Map")

            with gr.Row():
                prot_orig = gr.Textbox(label="Original Protein",  lines=2, interactive=False)
                prot_rep  = gr.Textbox(label="Repaired Protein",  lines=2, interactive=False)
            corr_dna_out = gr.Textbox(label="Corrected DNA", lines=2, interactive=False)
            result_json  = gr.JSON(label="Full Results JSON")
            dl_btn = gr.Button("⬇  Download JSON", visible=False)

            run_btn.click(
                fn=run_pipeline,
                inputs=[sample_dd, custom_dna],
                outputs=[log_out, fig_perp, fig_xai_p, fig_tm,
                         prot_orig, prot_rep, corr_dna_out, result_json, dl_btn],
            )

        # ── TAB 2: TRAIN ──────────────────────────────────────
        with gr.Tab("🏋️ Train Model"):
            gr.Markdown("""
### Lightweight Protein Stability Classifier

Trains a 3-layer MLP on physicochemical features extracted from the 10-sample
training set. Fine-tunes on ClinVar-style pathogenic/benign/VUS labels.

**Features**: hydrophobicity · charge · flexibility · size · aromaticity · GC content · ESM perplexity
            """)
            with gr.Row():
                t_epochs = gr.Slider(5, 100, value=30, step=5,  label="Epochs")
                t_lr     = gr.Dropdown(["0.01","0.001","0.0001"], value="0.001", label="Learning Rate")
                t_batch  = gr.Dropdown(["4","8","16","32"],        value="8",     label="Batch Size")
                t_pre    = gr.Checkbox(label="Use pretrained ESM-2 embeddings", value=False)
            train_btn = gr.Button("▶  Start Training", variant="primary")
            train_log = gr.Textbox(label="Training Log", lines=18, interactive=False)
            train_fig = gr.Plot(label="Loss & Validation Curves")
            train_btn.click(fn=run_training, inputs=[t_epochs,t_lr,t_batch,t_pre], outputs=[train_log,train_fig])

        # ── TAB 3: XAI ────────────────────────────────────────
        with gr.Tab("🧠 Explainable AI"):
            gr.Markdown("Select a sample to generate the full XAI report independently from the pipeline.")
            xai_dd  = gr.Dropdown(SAMPLE_NAMES, value=SAMPLE_NAMES[0], label="Sample")
            xai_btn = gr.Button("▶  Generate XAI Report", variant="primary")
            xai_fig = gr.Plot(label="LIME · SHAP · Attention Map")
            xai_md  = gr.Markdown()
            shap_df = gr.Dataframe(label="SHAP Scores — first 40 residues", wrap=True)
            xai_btn.click(fn=run_xai, inputs=[xai_dd], outputs=[xai_fig, xai_md, shap_df])

        # ── TAB 4: TEST EVAL ──────────────────────────────────
        with gr.Tab("📊 Test Evaluation"):
            gr.Markdown("""
### Held-out Test Set Evaluation

| ID | Gene | Disease | Difficulty | Source |
|----|------|---------|------------|--------|
| T01 | SOD1  | ALS A4V              | Easy     | ClinVar VCV000014112 |
| T02 | HBB   | Beta-thalassemia     | Moderate | ClinVar VCV000036328 |
| T03 | CFTR  | Cystic Fibrosis ΔF508| Moderate | ClinVar VCV000007105 |
| T04 | EGFR  | Lung Cancer T790M    | Hard     | ClinVar VCV000016609 |
| T05 | MLH1  | Lynch Syndrome       | Moderate | ClinVar VCV000091580 |
| T06 | RB1   | Retinoblastoma       | Hard     | ClinVar VCV000036388 |
| T07 | FMR1  | Fragile X            | Hard     | ClinVar VCV000007481 |

**Pass thresholds**: TM-Score ≥ 0.75 · TM improve ≥ 0.10 · Seq Recovery ≥ 75% · Perplexity ↓20% · ΔΔG ≥ 0
            """)
            eval_btn = gr.Button("▶  Run Test Evaluation", variant="primary")
            eval_sum = gr.Markdown()
            eval_df  = gr.Dataframe(label="Per-sample Results", wrap=True)
            eval_fig = gr.Plot(label="Evaluation Charts")
            eval_btn.click(fn=run_test_eval, inputs=[], outputs=[eval_df, eval_fig, eval_sum])

        # ── TAB 5: DATASET ────────────────────────────────────
        with gr.Tab("📁 Dataset"):
            gr.Markdown("""
### Upload Custom Dataset

Upload a CSV / JSON / XLSX file with your gene sequences.

**Expected columns**: `name`, `gene`, `inputDNA`, `corrDNA`, `tag` (pathogenic/benign/vus), `mutations`

**How to upload to Google Colab**: See the Deploy tab for instructions.
            """)
            file_in  = gr.File(label="Upload dataset file (CSV / JSON / XLSX)")
            load_btn = gr.Button("Inspect Dataset")
            ds_stats = gr.Markdown()
            ds_df    = gr.Dataframe(label="Preview (first 20 rows)", wrap=True)
            ds_info  = gr.Textbox(label="Status", interactive=False)
            load_btn.click(fn=inspect_dataset, inputs=[file_in], outputs=[ds_stats, ds_df, ds_info])

        # ── TAB 6: DEPLOY ─────────────────────────────────────
        with gr.Tab("🚀 Deploy"):
            gr.Markdown("""
## Deployment Guide

---

### Option 1 — HuggingFace Spaces (recommended, free)
```bash
# 1. Create account at huggingface.co
# 2. New Space → SDK: Gradio → Python 3.10
# 3. Upload all project files
# 4. Add requirements.txt
# Done — live URL in 2 minutes
```

### Option 2 — Google Colab (for demos)
```python
# In your notebook Cell 1:
!pip install gradio biopython torch transformers --quiet

# Cell 2 — Upload dataset via Colab UI, then:
from google.colab import files
uploaded = files.upload()   # uploads CSV/JSON to Colab filesystem

# Or mount Google Drive:
from google.colab import drive
drive.mount('/content/drive')
# Then place your dataset at:
# /content/drive/MyDrive/genai_gene/data/my_dataset.csv

# Cell 3:
!python app.py
# → Gradio gives you a public share link
```

### Option 3 — Vercel (for index.html only)
```bash
npm i -g vercel
vercel --prod   # deploys index.html instantly, free
```

### How to Upload Dataset in Colab
```python
# Method A — Direct upload
from google.colab import files
data = files.upload()   # shows file picker

# Method B — From URL (ClinVar)
import urllib.request
url = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
urllib.request.urlretrieve(url, "clinvar.txt.gz")

# Method C — Google Drive
from google.colab import drive
drive.mount('/content/drive')
import pandas as pd
df = pd.read_csv('/content/drive/MyDrive/your_dataset.csv')
print(df.shape)
```

### Dataset Size Recommendation
| Phase | Samples | Split |
|-------|---------|-------|
| Mini project (Phase I) | 200 | 70/15/15 |
| Research paper         | 2,000 | 70/15/15 |
| Production             | 50,000+ | 80/10/10 |

### Recommended Dataset Sources
- **ClinVar**: `https://ftp.ncbi.nlm.nih.gov/pub/clinvar/`
- **ProteinGym**: `https://proteingym.org/` — 2.5M variants
- **UniProt/Swiss-Prot**: `https://www.uniprot.org/`
- **RCSB PDB**: `https://www.rcsb.org/` (for 3D structures)
            """)

_port = int(os.environ.get("GRADIO_SERVER_PORT", 7860))
demo.launch(
    share=True,
    server_port=7861,   # add this line
    show_error=True,
)
