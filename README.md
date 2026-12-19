# Scholarly Metadata Extraction: LLMs & Agentic AI Evaluation Dataset and Code

This repository hosts the expert-curated evaluation benchmarks, statistical analysis scripts, and plotting code supporting our scholarly metadata extraction studies for Current Research Information Systems (CRIS):

1. **Standalone LLM Benchmark (Published):** Nonting, O., Kanarkard, W., & Taweepworadej, W. (2026). *Utilizing Large Language Models for Scholarly Metadata Extraction: Comparative Evaluation and Pipeline Recommendations in Research Information Systems*. Engineering, Technology & Applied Science Research, 16(6), 42193–42200. https://doi.org/10.48084/etasr.21487
2. **Agentic MCP Benchmark (CRISCurator, Under Review):** *CRISCurator: A Model Context Protocol (MCP)-Driven Agentic AI Framework for Scholarly Metadata Extraction and External Data Enrichment*.

---

## Directory Structure

```text
├── data/
│   ├── evaluation_dataset.xlsx         # v1.0 Initial Expert Gold Standard (2025)
│   └── Adjudicated Gold Standard.csv   # v2.0 Expert-Adjudicated Gold Standard (2026)
├── scripts/
│   ├── analyze_3llms.py                # Statistical evaluation and Chi-Square analysis script
│   ├── draw_latency_tradeoff.py        # Computational efficiency vs. accuracy tradeoff plot
│   ├── draw_radar_chart.py             # Multi-dimensional radar performance chart
│   └── draw_flowcharts.py              # Methodology and agent workflow diagrams
├── figures/
│   ├── latency_tradeoff.png            # Tradeoff visualization (Accuracy vs. Latency)
│   ├── radar_performance_comparison.png # Performance profile across metadata fields
│   └── overall_tradeoff.png            # Consolidated performance overview
├── LICENSE                             # MIT License
└── README.md                           # Repository documentation
```

---

## Dataset Versions

Both benchmark versions were independently curated by two domain specialists against primary evidence (manuscript front-matter, Elsevier Scopus CiteScore, SCImago SJR, and QS World University Rankings tables) with disagreements resolved by consensus:

- **v1.0 (`data/evaluation_dataset.xlsx`, Sheet: `Gold Std`):** Compiled in 2025 using bibliometric releases available at initial collection and used in the standalone LLM benchmark (*Nonting et al., 2026, ETASR*).
- **v2.0 (`data/Adjudicated Gold Standard.csv`):** Compiled in 2026 after discrepancies surfaced during agentic workflow testing prompted the two domain specialists to re-examine flagged records by consensus. It incorporates temporal updates from refreshed online DOI metadata as well as newly released annual Scopus CiteScore, SCImago SJR, and QS World University Rankings tables, and is used in the **CRISCurator** agentic MCP benchmark study.

---

## Dataset Schema

* **Sample Size:** 196 randomly sampled biomedical research articles (2023–2024).
* **Core Metadata Columns (v1.0 & v2.0):**
  * `ID`: Article identifier
  * `Title`: Title of the research article
  * `Article Type`: Publication type weight (`1` = Full article/review, `0.5` = Case report/short communication, `0` = Editorial/other)
  * `Journal Name`: Name of the publishing journal
  * `Accepted Date`: Manuscript editorial acceptance date (`YYYY-MM-DD`)
  * `Published Year`: Year of publication
  * `First Author`: Name of the first author
  * `Co-First Author`: Co-first author(s), if explicitly designated (`0` if none)
  * `Corresponding Author`: Name of the primary corresponding author
  * `Co-Corresponding Author`: Co-corresponding author(s), if explicitly designated (`0` if none)
  * `Co-KKU Author`: Co-authors affiliated with Khon Kaen University (`0` if none)
  * `No. of KKU Authors`: Count of institutional authors (`N_INST`)
  * `No. of Total Authors`: Total number of authors (`N_TOT`)
  * `QSWUR Rank`: Collaborating institution tier in QS World University Rankings Top 400 (`2` = International Top 400, `1` = Domestic Top 400, `0` = Unranked / None)
  * `Journal Quartile`: Journal quartile tier (`T1`, `Q1`–`Q4`, or `0` if unindexed)
* **Additional Provenance Columns (v2.0):**
  * `Process Time (min)`: Manual expert curation time in minutes (rounded to two decimal places)
  * `Adjudication_Status`: Record-level expert adjudication outcome
  * `Adjudicated_Fields`: Field(s) reviewed or updated during v2.0 consensus adjudication

---

## Getting Started

### Prerequisites

Install the required Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

### Running the Analysis

```bash
# Run the Chi-Square evaluation
python scripts/analyze_3llms.py

# Generate plots
python scripts/draw_latency_tradeoff.py
python scripts/draw_radar_chart.py
```

---

## Citation & License

### License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

### How to Cite
If you use this dataset or code in your research, please cite the repository and the published benchmark paper:

```bibtex
@article{nonting2026llms,
  author  = {Nonting, Onanong and Kanarkard, Wanida and Taweepworadej, Wiroj},
  title   = {Utilizing Large Language Models for Scholarly Metadata Extraction: Comparative Evaluation and Pipeline Recommendations in Research Information Systems},
  journal = {Engineering, Technology \& Applied Science Research},
  volume  = {16},
  number  = {6},
  pages   = {42193--42200},
  year    = {2026},
  doi     = {10.48084/etasr.21487}
}

@misc{nonting2026dataset,
  author       = {Nonting, Onanong and Kanarkard, Wanida and Taweepworadej, Wiroj},
  title        = {Scholarly Metadata Extraction: LLMs and Agentic AI Evaluation Dataset and Code},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/Pomcantorio/llm-scholarly-metadata-extraction}}
}
```
