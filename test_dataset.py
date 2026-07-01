"""
data/test_dataset.py
Held-out test set for pipeline evaluation.
7 sequences from ClinVar — Easy / Moderate / Hard difficulty.
"""

from typing import Dict, Any

TEST_SET = [
    {
        "id": "T01", "gene": "SOD1", "difficulty": "Easy",
        "disease": "ALS – A4V variant (ClinVar VCV000014112)",
        "input_dna": (
            "ATGGCGACGAAGGCCGTGTGCGTGCTGAAAGGTGATGTTGGAGACCATGTAATCACAGAG"
            "GTCCAGCGCGGCTTCTTCATTTTTGGCAGCATGATTGCAGCGGAGATTGCAGCGCCAGCA"
            "CTTCGCTTCAGTGAGGGTCTTCAGGCGGGGCAG"
        ),
        "expected_metrics": {
            "tm_score_after":     {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":     {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct":   {"min": 75.0, "label": "Seq Recovery ≥ 75%"},
            "perplexity_after":   {"max": 12.0, "label": "Perplexity ≤ 12"},
            "stability_after":    {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
    {
        "id": "T02", "gene": "HBB", "difficulty": "Moderate",
        "disease": "Beta-thalassemia (ClinVar VCV000036328)",
        "input_dna": (
            "ATGGTGCATCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAAC"
            "GTGGATGAAGTTGGTGGTGAGGCCCTGGGCAGGTTGGTATCAAGGTTACAAGACAGGTT"
            "TGGGCTGCGTTGCTGGTCACATTCCTGGCAGG"
        ),
        "expected_metrics": {
            "tm_score_after":   {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":   {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct": {"min": 75.0, "label": "Seq Recovery ≥ 75%"},
            "perplexity_after": {"max": 12.0, "label": "Perplexity ≤ 12"},
            "stability_after":  {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
    {
        "id": "T03", "gene": "CFTR", "difficulty": "Moderate",
        "disease": "Cystic Fibrosis ΔF508 (ClinVar VCV000007105)",
        "input_dna": (
            "ATGCAGAGGCGCAAACGGGTCGGGCTGGAGCTGGTGGAAGTGAATGAGAATATTCAACAG"
            "AGCAGCTTTGAGAATGTCAAAGAAATACAGAGACAGCTTGAGAAAGAAATTTTTAATAAA"
            "CTGAAAGGTGAGAACAGAGCCATCTTGGAGAAG"
        ),
        "expected_metrics": {
            "tm_score_after":   {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":   {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct": {"min": 75.0, "label": "Seq Recovery ≥ 75%"},
            "perplexity_after": {"max": 14.0, "label": "Perplexity ≤ 14"},
            "stability_after":  {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
    {
        "id": "T04", "gene": "EGFR", "difficulty": "Hard",
        "disease": "Lung Cancer T790M (ClinVar VCV000016609)",
        "input_dna": (
            "ATGCGCACCTTGTCCAGCCTGGGACAGCAGCAGGGCAACAATGGCTCAGCGATGCGAAGC"
            "AGCAATGGCAGCGACATCGCAGCCATGGACAATGGCAGCGGCATGAGCAGCATGGACAAT"
            "CAGCAGCAGCAAAATGGCAGCGATCAGCAGCAG"
        ),
        "expected_metrics": {
            "tm_score_after":   {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":   {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct": {"min": 70.0, "label": "Seq Recovery ≥ 70%"},
            "perplexity_after": {"max": 16.0, "label": "Perplexity ≤ 16"},
            "stability_after":  {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
    {
        "id": "T05", "gene": "MLH1", "difficulty": "Moderate",
        "disease": "Lynch Syndrome (ClinVar VCV000091580)",
        "input_dna": (
            "ATGACAGCCATCATCAAAGAGATCGTTAGCAAAACAAGAATTGATCAATGAAATCAGAGAA"
            "GAAAAAGAAAGCAATGTATCAGAGCCGTCTCCAACACCAAGAGAAATAAAGAAAGAATTAA"
            "AATCATTTGAAAGGCAGCAGGAAGAAATG"
        ),
        "expected_metrics": {
            "tm_score_after":   {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":   {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct": {"min": 75.0, "label": "Seq Recovery ≥ 75%"},
            "perplexity_after": {"max": 13.0, "label": "Perplexity ≤ 13"},
            "stability_after":  {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
    {
        "id": "T06", "gene": "RB1", "difficulty": "Hard",
        "disease": "Retinoblastoma (ClinVar VCV000036388)",
        "input_dna": (
            "ATGGCCAGTCGGAAACGTCGGAAGAGAAAGAAAGCAAAGCAAAGCAAAGAAACAGCGAAAG"
            "CAAGCGAAGGCAAGCAAAGCAAAGCAAAGCAAAGCAAAGCAAAGCAAAGCAAAGCAAAGC"
            "AAAGCAAAGCAAAGCAAAGCAAAGCAAAGCAAG"
        ),
        "expected_metrics": {
            "tm_score_after":   {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":   {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct": {"min": 70.0, "label": "Seq Recovery ≥ 70%"},
            "perplexity_after": {"max": 16.0, "label": "Perplexity ≤ 16"},
            "stability_after":  {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
    {
        "id": "T07", "gene": "FMR1", "difficulty": "Hard",
        "disease": "Fragile X Syndrome (ClinVar VCV000007481)",
        "input_dna": (
            "ATGGAGGATCTGTCGTCTCCGGAGTTCGGTCAGCAGCAGCAGCAGCAGCAGCAGCAGCAG"
            "CAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAG"
            "CAGGAAGCAGCAGCAGCAGCAGCAGCAGCAG"
        ),
        "expected_metrics": {
            "tm_score_after":   {"min": 0.75, "label": "TM-Score ≥ 0.75"},
            "tm_improvement":   {"min": 0.10, "label": "TM improve ≥ 0.10"},
            "seq_recovery_pct": {"min": 65.0, "label": "Seq Recovery ≥ 65%"},
            "perplexity_after": {"max": 18.0, "label": "Perplexity ≤ 18"},
            "stability_after":  {"min": 0.0,  "label": "ΔΔG ≥ 0"},
        },
    },
]


def evaluate_prediction(pred: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score a prediction against expected thresholds.
    Returns grade, pass count, and per-metric results.
    """
    results = {}
    passed  = 0
    total   = len(expected)

    for metric, threshold in expected.items():
        val = pred.get(metric, 0.0)
        if "min" in threshold:
            ok = val >= threshold["min"]
        elif "max" in threshold:
            ok = val <= threshold["max"]
        else:
            ok = False
        results[metric] = {"value": val, "passed": ok, "label": threshold["label"]}
        if ok:
            passed += 1

    ratio = passed / total if total else 0
    if   ratio >= 0.90: grade = "A"
    elif ratio >= 0.75: grade = "B"
    elif ratio >= 0.60: grade = "C"
    elif ratio >= 0.40: grade = "D"
    else:               grade = "F"

    return {"grade": grade, "passed": passed, "total": total, "per_metric": results}
