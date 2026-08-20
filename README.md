# Scholarly Metadata Extraction: LLMs Evaluation Dataset & Code

This repository contains the evaluation dataset, analysis scripts, and plotting code for the paper: **"Large Language Models for Scholarly Metadata Extraction"**.

---

## Directory Structure

```text
├── data/
│   └── evaluation_dataset.xlsx        # Excel file containing the expert-curated Gold Standard dataset (N=196)
├── scripts/
│   ├── analyze_3llms.py               # Main statistical evaluation and Chi-Square analysis script
│   ├── draw_latency_tradeoff.py       # Code to plot computational efficiency vs accuracy tradeoff
│   ├── draw_radar_chart.py            # Code to plot the multi-dimensional radar performance chart
│   └── draw_flowcharts.py             # Code to generate methodology and agent work flowcharts
├── figures/
│   ├── latency_tradeoff.png           # Tradeoff visualization (Accuracy vs. Latency)
│   ├── radar_performance_comparison.png # Performance profile across metadata fields
│   └── overall_tradeoff.png           # Consolidated performance overview
├── LICENSE                            # MIT License
└── README.md                          # Repository documentation
```

---

## Dataset Information

The repository includes the gold-standard evaluation dataset under the `data/` directory:

### **Gold Standard Dataset (`data/evaluation_dataset.xlsx`)**
* **Size:** 196 randomly sampled research articles.
* **Sheet Name:** `Gold Std`
* **Columns:**
  * `ID`: Article Identifier
  * `Title`: Title of the research article
  * `Article Type`: Type of the article (e.g., standard journal article)
  * `Journal Name`: Name of the publishing journal
  * `Accepted Date`: Date the manuscript was accepted
  * `Published Year`: Year of publication
  * `First Author`: Name of the first author
  * `Co-First Author`: Indicates if there is a co-first author
  * `Corresponding Author`: Name of the corresponding author
  * `Co-Corresponding Author`: Indicates if there is a co-corresponding author
  * `Co-KKU Author`: Co-authors affiliated with Khon Kaen University
  * `No. of KKU Authors`: Number of co-authors affiliated with Khon Kaen University
  * `No. of Total Authors`: Total number of authors
  * `QSWUR Rank`: QS World University Rankings rank/quartile
  * `Journal Quartile`: Scimago journal quartile rank

---

## Getting Started

### Prerequisites

To run the analysis and plotting scripts, install the required Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

### Running the Analysis

*(Note: The full prediction results of the Large Language Models are stored in the development database. The analysis scripts use these files to compute performance metrics.)*

To run the statistical analysis and generate figures:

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
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### How to Cite This Dataset
If you use this dataset or code in your research, please cite it as:

```bibtex
@misc{scholarly_metadata_extraction_dataset_2026,
  author = {Your Name(s)},
  title = {Large Language Models for Scholarly Metadata Extraction: Evaluation Dataset and Scripts},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/yourusername/repo-name}}
}
```
And cite the main paper:
*(Insert paper citation here once published)*
