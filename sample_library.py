"""
data/sample_library.py
Sample DNA sequences for the Gene Pattern Modification pipeline.
Based on ClinVar pathogenic variants (simplified for demo).
"""

SAMPLES = [
    {
        "name": "BRCA1 – Breast Cancer (185delAG)",
        "gene": "BRCA1",
        "disease": "Hereditary Breast and Ovarian Cancer",
        "inputDNA": (
            "ATGGATTTATCTGCTCTTCGCGTTGAAGAAGTACAAAATGTCATTAGAGTCCAAAAAATA"
            "ACTGCACAGTTACTTAAAAATAGTCATTTTGTTTTGAAGACAGGACACACTACTGAAAATG"
            "AAAGAAAGAATTTTTAATTTCAGAAAGCAGAATTTTAGAGGTTTC"
        ),
        "tag": "pathogenic",
        "mutations": "185delAG frameshift",
    },
    {
        "name": "TP53 – Li-Fraumeni Syndrome (R175H)",
        "gene": "TP53",
        "disease": "Li-Fraumeni Syndrome / Multiple Cancers",
        "inputDNA": (
            "ATGGAGGAGCCGCAGTCAGATCCTAGCATAGTGAGTTTGTAAGAGAAATGTTTTTTGTAG"
            "AGTTTCCCTTTCAGTGGAGAAATCTTGAAAGAAAGCATTGGCAGAAATGCTTTTCAGTTG"
            "TTTCCTGAGCAGGATAAGGAAATGGAATTTGAGGCC"
        ),
        "tag": "pathogenic",
        "mutations": "R175H missense",
    },
    {
        "name": "HBB – Sickle Cell Disease (E6V)",
        "gene": "HBB",
        "disease": "Sickle Cell Anaemia",
        "inputDNA": (
            "ATGGTGCATCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAAC"
            "GTGGATGAAGTTGGTGGTGAGGCCCTGGGCAGGTTGGTATCAAGGTTACAAGACAGGTT"
            "TGGGCTGCGTTGCTGGTCACATTCCTGGCAGG"
        ),
        "tag": "pathogenic",
        "mutations": "E6V (GAG→GTG)",
    },
    {
        "name": "CFTR – Cystic Fibrosis (ΔF508)",
        "gene": "CFTR",
        "disease": "Cystic Fibrosis",
        "inputDNA": (
            "ATGCAGAGGCGCAAACGGGTCGGGCTGGAGCTGGTGGAAGTGAATGAGAATATTCAACAG"
            "AGCAGCTTTGAGAATGTCAAAGAAATACAGAGACAGCTTGAGAAAGAAATTTTTAATAAA"
            "CTGAAAGGTGAGAACAGAGCCATCTTGGAGAAG"
        ),
        "tag": "pathogenic",
        "mutations": "ΔF508 deletion",
    },
    {
        "name": "EGFR – Lung Cancer (T790M)",
        "gene": "EGFR",
        "disease": "Non-Small Cell Lung Cancer",
        "inputDNA": (
            "ATGCGCACCTTGTCCAGCCTGGGACAGCAGCAGGGCAACAATGGCTCAGCGATGCGAAGC"
            "AGCAATGGCAGCGACATCGCAGCCATGGACAATGGCAGCGGCATGAGCAGCATGGACAAT"
            "CAGCAGCAGCAAAATGGCAGCGATCAGCAGCAG"
        ),
        "tag": "pathogenic",
        "mutations": "T790M resistance mutation",
    },
    {
        "name": "SOD1 – ALS (A4V)",
        "gene": "SOD1",
        "disease": "Amyotrophic Lateral Sclerosis",
        "inputDNA": (
            "ATGGCGACGAAGGCCGTGTGCGTGCTGAAAGGTGATGTTGGAGACCATGTAATCACAGAG"
            "GTCCAGCGCGGCTTCTTCATTTTTGGCAGCATGATTGCAGCGGAGATTGCAGCGCCAGCA"
            "CTTCGCTTCAGTGAGGGTCTTCAGGCGGGGCAG"
        ),
        "tag": "pathogenic",
        "mutations": "A4V missense",
    },
    {
        "name": "MLH1 – Lynch Syndrome (G67R)",
        "gene": "MLH1",
        "disease": "Lynch Syndrome / Colorectal Cancer",
        "inputDNA": (
            "ATGACAGCCATCATCAAAGAGATCGTTAGCAAAACAAGAATTGATCAATGAAATCAGAGAA"
            "GAAAAAGAAAGCAATGTATCAGAGCCGTCTCCAACACCAAGAGAAATAAAGAAAGAATTAA"
            "AATCATTTGAAAGGCAGCAGGAAGAAATG"
        ),
        "tag": "pathogenic",
        "mutations": "G67R missense",
    },
]
