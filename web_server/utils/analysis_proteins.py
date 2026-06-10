from flask import Flask, jsonify, request
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
# from pathlib import Path
from config.paths import PathConfig

def load_data(uuid):
    feature_path = PathConfig.get_path('feature')
    cluster_path = PathConfig.get_path('result_cluster')
    annotate_path = PathConfig.get_path('annotation')
    
    feature_df = pd.read_csv(f"{feature_path}/{uuid}.csv", index_col=0)
    cluster_df = pd.read_csv(f"{cluster_path}/{uuid}.csv", names=['cell_id', 'leiden'])
    significant_proteins = pd.read_csv(f"{annotate_path}/{uuid}.csv")
    
    return feature_df, cluster_df, significant_proteins

def calculate_differential_stats(feature_df, cluster_df, protein, target_cluster):
    target_cells = cluster_df[cluster_df['leiden'] == target_cluster]['cell_id']
    other_cells = cluster_df[cluster_df['leiden'] != target_cluster]['cell_id']
    
    target_expr = feature_df.loc[protein, target_cells]
    other_expr = feature_df.loc[protein, other_cells]
    
    fc = np.mean(target_expr) / np.mean(other_expr)
    
    _, pval = stats.mannwhitneyu(target_expr, other_expr, alternative='two-sided')
    
    fig = go.Figure()
    
    fig.add_trace(go.Box(
        y=target_expr,
        name=f'Cluster {target_cluster}',
        boxpoints='all',
        jitter=0.3,
        pointpos=-1.8
    ))
    
    fig.add_trace(go.Box(
        y=other_expr,
        name='Other Clusters',
        boxpoints='all',
        jitter=0.3,
        pointpos=-1.8
    ))
    
    fig.update_layout(
        title=f'{protein} Expression Distribution',
        yaxis_title='Expression Level',
        showlegend=True
    )
    
    return {
        'name': protein,
        'foldChange': fc,
        'pValue': pval,
        'plotData': fig.to_dict()
    }