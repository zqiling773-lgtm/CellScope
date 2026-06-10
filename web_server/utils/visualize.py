from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from utils.uniprot import map_proteins_to_genes
from config.paths import PathConfig

def generate_visualization(uuid, feature_data, embedding, selected_peptide=None):
    # Get protein names from feature data
    protein = feature_data['protein'].values
    
    # Create mapping from protein IDs to gene names
    protein_to_gene = map_proteins_to_genes(protein)
    
    # Create display labels for dropdown (protein + gene)
    protein_labels = []
    label_to_protein = {}
    
    for p in protein:
        gene_name = protein_to_gene.get(p, p)
        if gene_name != p:
            label = f"{p} ({gene_name})"
        else:
            label = p
        
        protein_labels.append(label)
        label_to_protein[label] = p  
    
    cells = feature_data.columns[1:]
    expression_matrix = feature_data.iloc[:, 1:].values.T

    adata = sc.AnnData(X=expression_matrix)
    adata.obs_names = cells
    adata.var_names = protein  

    adata.obsm['X_emb'] = embedding
    sc.pp.neighbors(adata, use_rep='X_emb')
    sc.tl.leiden(adata, resolution=1.0)

    sc.tl.umap(adata, n_components=2)

    umap_coords = adata.obsm['X_umap']
    leiden_clusters = adata.obs['leiden']
    leiden_clusters.index.name = 'cell_id'
    result_cluster_dir = Path(PathConfig.get_path('result_cluster'))
    leiden_clusters.to_csv( result_cluster_dir / f'{uuid}.csv', index=True)

    fig = go.Figure()
    
    original_peptide = label_to_protein.get(selected_peptide, selected_peptide)
    
    if original_peptide and original_peptide in adata.var_names:
        gene_name = protein_to_gene.get(original_peptide, original_peptide)
        title_display = f"{original_peptide}"
        if gene_name != original_peptide:
            title_display = f"{original_peptide} ({gene_name})"
            
        peptide_expression = adata[:, original_peptide].X.flatten()
        fig.add_trace(go.Scatter(
            x=umap_coords[:, 0], y=umap_coords[:, 1],
            mode='markers',
            marker=dict(
                color=peptide_expression,
                colorscale='viridis',
                size=8, opacity=0.7, colorbar=dict(title="Expression")
            ),
            text=adata.obs_names,
            hoverinfo='text'
        ))
        
        fig.update_layout(
            title=f"Protein: {title_display}",
            title_x=0.5,
            xaxis_title="UMAP 1",
            yaxis_title="UMAP 2",
            template='plotly_white',
            height=550
        )
    else:
        fig.add_trace(go.Scatter(
            x=umap_coords[:, 0], y=umap_coords[:, 1],
            mode='markers',
            marker=dict(
                color=leiden_clusters.astype('category').cat.codes,
                colorscale='viridis',
                size=8, opacity=0.7
            ),
            text=adata.obs_names,
            hoverinfo='text'
        ))
        
        fig.update_layout(
            title="Leiden Clustering",
            title_x=0.5,
            xaxis_title="UMAP 1",
            yaxis_title="UMAP 2",
            template='plotly_white',
            height=550
        )

    graph_html = fig.to_html(full_html=False)
    return graph_html, protein_labels, label_to_protein
