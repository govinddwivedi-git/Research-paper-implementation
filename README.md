# Self-Recovery Reversible Image Watermarking Demo

This project is a self-contained Python website that mirrors the layout in the provided screenshot and anchors its defaults to:

- Zhengwei Zhang, He Sun, Shangbing Gao, Shenghua Jin
- "Self-recovery reversible image watermarking algorithm"
- PLOS ONE 13(6): e0199143 (2018)
- DOI: https://doi.org/10.1371/journal.pone.0199143

## What the app does

- Opens in a paper-benchmark view by default using the Lena / mean-attack example from the paper.
- Lets you upload your own image and run a live Python implementation of the decomposition, embedding, tamper attack, localization, recovery, and metric pipeline.
- Shows:
  - original / watermarked / tampered / detection / recovery result grid
  - quality metrics
  - multi-scale decomposition map
  - paper benchmark comparison chart

## Run

Use the bundled or local Python runtime:

```powershell
python app.py
```

Then open:

```text
http://127.0.0.1:8000
```

## Notes

- No external web framework is required.
- The default page is paper-faithful for the published Lena mean-attack example.
- Uploaded images use the local Python implementation in `paper_watermarking.py`.
