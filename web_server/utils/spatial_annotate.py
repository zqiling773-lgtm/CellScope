import os
import uuid
import threading
import traceback
import json
import io
import base64
from datetime import datetime

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from flask import request, jsonify, send_file


annotation_tasks = {}   


def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return data


def _update(task, step, pct, msg):
    task["step"]    = step
    task["pct"]     = pct
    task["message"] = msg



def _run_annotation(task_id, csv_bytes, user_prompt):
    task = annotation_tasks[task_id]
    try:
        # ── Step 1: Parse CSV ──────────────────────────────────────────────
        _update(task, 1, 5, "Parsing the file...")
        df = pd.read_csv(io.BytesIO(csv_bytes))

        # Auto-strip celltype column if present
        celltype_col = None
        for col in df.columns:
            if col.strip().lower() == "celltype":
                celltype_col = col
                break
        if celltype_col:
            df = df.drop(columns=[celltype_col])

        # Expect: id, X, Y, [proteins...]
        required = {"id", "X", "Y"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV lacks necessary columns: {missing}")

        protein_cols = [c for c in df.columns if c not in ("id", "X", "Y")]
        if len(protein_cols) == 0:
            raise ValueError("There is no column for protein expression in the CSV file.")

        coords = df[["X", "Y"]].values.astype(float)
        expr   = df[protein_cols].fillna(0).values.astype(float)

        # ── Step 2: Build AnnData ──────────────────────────────────────────
        _update(task, 2, 15, "Constructing data objects...")
        adata = sc.AnnData(X=expr)
        adata.var_names = protein_cols
        adata.obs_names = df["id"].astype(str).tolist()
        adata.obsm["spatial"] = coords

        # ── Step 3: Normalize → PCA → neighbors → Leiden ──────────────────
        _update(task, 3, 30, "Normalization / Dimensionality Reduction / Clustering in...")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)

        n_comps = min(30, len(protein_cols) - 1, adata.n_obs - 1)
        sc.tl.pca(adata, n_comps=n_comps)
        sc.pp.neighbors(adata, n_pcs=n_comps)
        sc.tl.umap(adata)
        sc.tl.leiden(adata, resolution=0.5, key_added="leiden_cluster")

        clusters = sorted(adata.obs["leiden_cluster"].unique(), key=int)
        n_clusters = len(clusters)

        # ── Step 4: Marker proteins per cluster ───────────────────────────
        _update(task, 4, 55, f"Identify the markers of {n_clusters} clusters of protein...")
        sc.tl.rank_genes_groups(adata, groupby="leiden_cluster", method="wilcoxon")

        top_n = 5
        markers = {}          # cluster → [protein, ...]
        mean_expr = {}        # cluster → {protein: mean}

        for cl in clusters:
            genes = sc.get.rank_genes_groups_df(adata, group=cl)
            top_genes = genes.head(top_n)["names"].tolist()
            markers[cl] = top_genes

            mask = adata.obs["leiden_cluster"] == cl
            sub  = adata[mask, top_genes].X
            if hasattr(sub, "toarray"):
                sub = sub.toarray()
            mean_expr[cl] = {
                g: round(float(sub[:, i].mean()), 4)
                for i, g in enumerate(top_genes)
            }

        # ── Step 5: GPT annotation ─────────────────────────────────────────
        _update(task, 5, 70, "Invoke GPT to perform cell type annotation...")

        marker_text = "\n".join(
            f"Cluster {cl}: top markers = {', '.join(markers[cl])}; "
            f"mean expr = {mean_expr[cl]}"
            for cl in clusters
        )

        prompt_text = f"""As a bioinformatics expert, analyze the following spatial proteomics cluster data and annotate each cluster with its most likely cell type.

User context / tissue hint:
{user_prompt}

Cluster marker summary (top differentially expressed proteins per cluster):
{marker_text}

Return ONLY a valid JSON object mapping each cluster ID string to its cell type name string.
Example format: {{"0": "Tumor", "1": "T Cell", "2": "Macrophage"}}
No explanation, no markdown, no code fences. Pure JSON only."""

        import re as _re
        import requests as _requests

        _DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
        _DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")

        _headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_DEEPSEEK_KEY}",
        }
        _payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": 0.3,
            "max_tokens": 512,
        }

        _resp = _requests.post(_DEEPSEEK_URL, headers=_headers, json=_payload, timeout=60)
        _resp.raise_for_status()
        raw = _resp.json()["choices"][0]["message"]["content"].strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        # Attempt direct parse; fall back to regex extraction
        try:
            cluster_to_celltype = json.loads(raw)
        except json.JSONDecodeError:
            json_match = _re.search(r'\{[\s\S]*\}', raw)
            if json_match:
                cluster_to_celltype = json.loads(json_match.group(0))
            else:
                raise ValueError(f"Unable to parse the returned content from DeepSeek: {raw}")

        # ── Step 6: Attach celltype & build output CSV ────────────────────
        _update(task, 6, 85, "Generating result file...")
        adata.obs["celltype"] = adata.obs["leiden_cluster"].map(
            lambda c: cluster_to_celltype.get(str(c), f"Unknown_{c}")
        )

        out_df = df.copy()
        out_df["leiden_cluster"] = adata.obs["leiden_cluster"].values
        out_df["celltype"]       = adata.obs["celltype"].values

        csv_buf = io.StringIO()
        out_df.to_csv(csv_buf, index=False)
        task["result_csv"] = csv_buf.getvalue().encode("utf-8")

        
        # ── Step 7: Figures ───────────────────────────────────────────────
        _update(task, 7, 92, "Generating visualizations...")

        import matplotlib.cm as cm
        tab10 = cm.get_cmap("tab10")
        celltypes = adata.obs["celltype"].unique().tolist()
        color_map = {ct: tab10(i % 10) for i, ct in enumerate(celltypes)}
        cluster_color = {cl: tab10(int(cl) % 10) for cl in clusters}

        TITLE_COLOR   = "#2d5a56"
        TICK_COLOR    = "#555555"
        SPINE_COLOR   = "#cccccc"
        LEGEND_KWARGS = dict(fontsize=7, ncol=2, framealpha=0.9,
                            labelcolor="#333333", facecolor="white",
                            edgecolor="#cccccc")

        figs = {}

        # Fig 1 — Spatial scatter colored by cluster
        fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
        ax.set_facecolor("white")
        for cl in clusters:
            mask = adata.obs["leiden_cluster"] == cl
            ax.scatter(coords[mask, 0], coords[mask, 1],
                    s=4, alpha=0.75, label=f"Cluster {cl}",
                    c=[cluster_color[cl]])
        ax.set_title("Spatial Clusters (Leiden)", color=TITLE_COLOR, fontsize=11, fontweight='bold')
        ax.tick_params(colors=TICK_COLOR)
        for spine in ax.spines.values(): spine.set_color(SPINE_COLOR)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels(): lbl.set_color(TICK_COLOR)
        ax.legend(**LEGEND_KWARGS)
        figs["spatial_cluster"] = _fig_to_base64(fig)

        # Fig 2 — Spatial scatter colored by celltype
        fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
        ax.set_facecolor("white")
        for ct in celltypes:
            mask = adata.obs["celltype"] == ct
            ax.scatter(coords[mask.values, 0], coords[mask.values, 1],
                    s=4, alpha=0.75, label=ct, c=[color_map[ct]])
        ax.set_title("Spatial Cell Types (AI Annotated)", color=TITLE_COLOR, fontsize=11, fontweight='bold')
        ax.tick_params(colors=TICK_COLOR)
        for spine in ax.spines.values(): spine.set_color(SPINE_COLOR)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels(): lbl.set_color(TICK_COLOR)
        ax.legend(**LEGEND_KWARGS)
        figs["spatial_celltype"] = _fig_to_base64(fig)

        # Fig 3 — UMAP colored by celltype
        fig, ax = plt.subplots(figsize=(5, 5), facecolor="white")
        ax.set_facecolor("white")
        umap_coords = adata.obsm["X_umap"]
        for ct in celltypes:
            mask = adata.obs["celltype"] == ct
            ax.scatter(umap_coords[mask.values, 0], umap_coords[mask.values, 1],
                    s=4, alpha=0.75, label=ct, c=[color_map[ct]])
        ax.set_title("UMAP — Cell Types", color=TITLE_COLOR, fontsize=11, fontweight='bold')
        ax.tick_params(colors=TICK_COLOR)
        for spine in ax.spines.values(): spine.set_color(SPINE_COLOR)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels(): lbl.set_color(TICK_COLOR)
        ax.legend(**LEGEND_KWARGS)
        figs["umap"] = _fig_to_base64(fig)

        # Fig 4 — Bar: cell count per type
        ct_counts = adata.obs["celltype"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
        ax.set_facecolor("white")
        ax.bar(ct_counts.index, ct_counts.values,
            color=[color_map.get(ct, tab10(0)) for ct in ct_counts.index],
            edgecolor="white", linewidth=0.5)
        ax.set_title("Cell Type Composition", color=TITLE_COLOR, fontsize=11, fontweight='bold')
        ax.tick_params(colors=TICK_COLOR, axis="both")
        for spine in ax.spines.values(): spine.set_color(SPINE_COLOR)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for lbl in ax.get_xticklabels():
            lbl.set_color(TICK_COLOR); lbl.set_rotation(30); lbl.set_ha("right")
        for lbl in ax.get_yticklabels(): lbl.set_color(TICK_COLOR)
        ax.yaxis.grid(True, color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        figs["composition"] = _fig_to_base64(fig)

        # ── Done ──────────────────────────────────────────────────────────
        task["result_figs"]              = figs
        task["result_markers"]           = markers
        task["result_cluster_celltype"]  = cluster_to_celltype
        task["result_n_cells"]           = int(adata.n_obs)
        task["result_n_clusters"]        = n_clusters
        task["result_celltypes"]         = list(ct_counts.to_dict().items())
        task["status"]                   = "done"
        task["pct"]                      = 100
        task["message"]                  = "Completed"
        task["result_uuid"]              = task_id   # reuse taskId as uuid

    except Exception:
        task["status"]  = "error"
        task["message"] = traceback.format_exc()
