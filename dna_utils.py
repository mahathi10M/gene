"""
pipeline/dna_utils.py
DNA utility functions:
  - Codon table (standard genetic code)
  - DNA → Protein translation
  - Mutation detection between two DNA sequences
  - Protein → DNA back-translation (codon-optimised for human)
  - Colourised sequence string (ANSI terminal)
"""

from typing import List, Tuple, Dict, Optional

# ──────────────────────────────────────────────
# STANDARD CODON TABLE (DNA → Amino Acid)
# ──────────────────────────────────────────────

CODON_TABLE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Human codon usage – preferred codons per amino acid
PREFERRED_CODONS: Dict[str, str] = {
    "A": "GCC", "R": "AGG", "N": "AAC", "D": "GAC", "C": "TGC",
    "Q": "CAG", "E": "GAG", "G": "GGC", "H": "CAC", "I": "ATC",
    "L": "CTG", "K": "AAG", "M": "ATG", "F": "TTC", "P": "CCC",
    "S": "AGC", "T": "ACC", "W": "TGG", "Y": "TAC", "V": "GTG",
    "*": "TGA",
}


def translate_dna_to_protein(dna: str) -> str:
    """Translate a DNA string to a protein sequence using the standard genetic code."""
    dna = dna.upper().replace(" ", "").replace("\n", "")
    protein = []
    for i in range(0, len(dna) - 2, 3):
        codon = dna[i:i+3]
        if len(codon) < 3:
            break
        aa = CODON_TABLE.get(codon, "X")
        if aa == "*":
            break
        protein.append(aa)
    return "".join(protein)


def reverse_translate_protein(protein: str) -> str:
    """Back-translate a protein sequence to DNA using human-preferred codons."""
    codons = [PREFERRED_CODONS.get(aa, "NNN") for aa in protein.upper()]
    return "".join(codons)


def find_mutations(dna_ref: str, dna_alt: str) -> List[Tuple[int, str, str]]:
    """
    Find single-nucleotide differences between two DNA sequences.
    Returns list of (position, ref_base, alt_base).
    """
    mutations = []
    min_len = min(len(dna_ref), len(dna_alt))
    for i in range(min_len):
        if dna_ref[i] != dna_alt[i]:
            mutations.append((i, dna_ref[i], dna_alt[i]))
    return mutations


def find_protein_mutations(prot_ref: str, prot_alt: str) -> List[Tuple[int, str, str]]:
    """Find amino-acid substitutions between two protein sequences."""
    mutations = []
    min_len = min(len(prot_ref), len(prot_alt))
    for i in range(min_len):
        if prot_ref[i] != prot_alt[i]:
            mutations.append((i + 1, prot_ref[i], prot_alt[i]))  # 1-based
    return mutations


def colorize_sequence(seq: str, highlight_positions: Optional[List[int]] = None,
                      seq_type: str = "dna") -> str:
    """
    Return an ANSI-coloured string for terminal display.
    seq_type: 'dna' or 'protein'
    highlight_positions: 0-based indices to mark as mutated (red background).
    """
    highlight_positions = set(highlight_positions or [])

    DNA_COLORS = {"A": "\033[32m", "T": "\033[31m", "C": "\033[34m", "G": "\033[33m"}
    RESET = "\033[0m"
    HIGHLIGHT = "\033[41m"

    result = []
    for i, ch in enumerate(seq):
        if i in highlight_positions:
            result.append(f"{HIGHLIGHT}{ch}{RESET}")
        elif seq_type == "dna":
            color = DNA_COLORS.get(ch.upper(), "")
            result.append(f"{color}{ch}{RESET}" if color else ch)
        else:
            result.append(ch)
    return "".join(result)


def gc_content(dna: str) -> float:
    """Return the GC content (0–1) of a DNA sequence."""
    dna = dna.upper()
    gc = dna.count("G") + dna.count("C")
    return gc / len(dna) if dna else 0.0


def validate_dna(dna: str) -> Tuple[bool, str]:
    """Validate that a string is a valid DNA sequence."""
    dna = dna.upper().strip()
    invalid = set(dna) - {"A", "T", "C", "G", "N"}
    if invalid:
        return False, f"Invalid characters found: {invalid}"
    if len(dna) % 3 != 0:
        return False, f"Length {len(dna)} is not a multiple of 3 (not in-frame)"
    return True, "Valid"
