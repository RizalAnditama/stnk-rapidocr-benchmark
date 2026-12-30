# Metadata

Committed small text tables describing synthetic benchmark samples, sources,
and SHA-256 checksums:

- `sources.tsv`: provenance, license, and privacy policy for simulated data.
- `samples.tsv`: 14 PII-free synthetic STNK/BPKB samples stratified across all
  five C-03 categories (`stnk_clean`, `stnk_rot90`, `stnk_degraded`,
  `profit_dealer`, `identitas_partial`).
- `checksums.sha256`: SHA-256 hashes verified by
  `scripts/generate_synthetic_stnk_corpus.py` before rendering images.
