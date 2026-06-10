# CellScope

A Flask-based web server for single-cell proteomics and spatial proteomics data analysis. The backend supports data upload, preprocessing, dimensionality reduction, clustering, cell type annotation, differential protein analysis, spatial visualization, trajectory analysis, and report export.

## Main Features

### Single-cell proteomics analysis

The server accepts CSV-format single-cell proteomics data and supports several downstream processing methods:

* scPROTEIN
* MAGIC
* KNN-combat
* BBKNN
* Harmony
* AutoClass
* Scanorama

The processed embeddings are saved as `.npy` files and can be used for visualization, clustering, annotation, differential analysis, and trajectory analysis.

### Spatial proteomics analysis

The spatial analysis module accepts spatial CSV files containing cell coordinates and protein expression values.

Expected spatial CSV columns:

```text
id, X, Y, protein_1, protein_2, ..., protein_n
```

An optional `celltype` column can be included.

Spatial analysis results include cell type distribution, neighborhood enrichment, spatial autocorrelation, co-occurrence analysis, protein expression visualization, Ripley analysis, and downloadable PNG/PDF reports.

### Cell type annotation

The backend supports UniProt protein-to-gene mapping, marker-based cell type matching, LLM-based fallback annotation, and spatial cluster annotation from marker summaries.

### Differential protein analysis

The differential analysis module compares a target cluster with a control cluster or all other clusters. It combines t-test, Wilcoxon rank-sum test, Scanpy t-test, and logistic-regression-based ranking. The output includes protein tables, volcano plots, heatmaps, GO/pathway enrichment plots, and PDF reports.

### Trajectory analysis

The trajectory module supports PAGA graph construction, diffusion pseudotime analysis, UMAP-based visualization, velocity-like direction visualization, and downloadable trajectory reports.

## Installation

```bash
git clone https://github.com/your-name/your-repository.git
cd your-repository

conda create -n cellscope python=3.9
conda activate cellscope

pip install -r requirements.txt
```

If `requirements.txt` has not been created yet, generate it from the tested environment:

```bash
pip freeze > requirements.txt
```

## Configuration

The backend uses `WEB_STORE_DATA_DIR` as the base directory for uploaded files, generated results, intermediate features, annotations, caches, and tasks.

```bash
export WEB_STORE_DATA_DIR=/your/data/path/web_store
```

Do not commit API keys, email passwords, SMTP passwords, or private tokens to GitHub. Use environment variables instead:

```bash
export DEEPSEEK_API_KEY="your_api_key"
export MAIL_SENDER="your_sender_email"
export MAIL_PASSWORD="your_email_password_or_app_password"
export MAIL_RECEIVER="your_receiver_email"
```

## Running the Server

If your Flask entry file is `app.py` and the Flask object is named `app`, run:

```bash
flask --app app run --host 0.0.0.0 --port 5000
```

Or:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000/
```

## GitHub Upload Checklist

Before pushing this project to GitHub:

1. Remove all hard-coded API keys, email passwords, tokens, and private server paths.
2. Add `.env` to `.gitignore`.
3. Do not commit runtime folders such as `upload/`, `result/`, `feature/`, `result_spatial/`, and `protein_gene_cache/`.
4. Do not commit large files such as `.npy`, `.h5ad`, `.pt`, `.pth`, `.zip`, or `.mmdb`.
5. Keep only small example CSV files in the repository.
6. If large datasets are necessary, use external storage or Git LFS.
