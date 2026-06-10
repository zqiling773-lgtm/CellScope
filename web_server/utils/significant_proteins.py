import pandas as pd
import numpy as np
import os
import scanpy as sc
from scipy.stats import zscore
from flask import jsonify
import anndata


def get_significant_proteins(uuid, clusters, feature_path):
    """Get high expression proteins for each cluster using scanpy's methods"""
    try:
        if not os.path.exists(feature_path):
            return jsonify({
                "success": False,
                "message": "Feature data not found for this UUID"
            }), 404
            
        df = pd.read_csv(feature_path)
        
        expression_df = df.set_index('protein')
        
        adata = anndata.AnnData(X=expression_df.values.T, 
                               obs=pd.DataFrame(index=expression_df.columns),
                               var=pd.DataFrame(index=expression_df.index))
        
        result = []
        all_cells = set(expression_df.columns)
        
        for cluster in clusters:
            try:
                cluster_id = cluster['cluster']
                cluster_cells = set(cluster['cell_ids'])
                
                valid_cluster_cells = list(cluster_cells.intersection(all_cells))
                
                if not valid_cluster_cells:
                    result.append({
                        "cluster_id": cluster_id,
                        "significant_proteins": [],
                        "all_significant_proteins": []
                    })
                    continue
                
                adata_copy = adata.copy()
                
                adata_copy.obs['cluster'] = 'other'
                adata_copy.obs.loc[valid_cluster_cells, 'cluster'] = 'target'
                
                sc.tl.rank_genes_groups(
                    adata_copy, 
                    groupby='cluster',
                    groups=['target'], 
                    reference='other',
                    method='wilcoxon', 
                    key_added='rank_genes_wilcoxon'
                )
                
                marker_df = sc.get.rank_genes_groups_df(adata_copy, group='target', key='rank_genes_wilcoxon')
                
                # Add mean expression in cluster
                cluster_means = expression_df[valid_cluster_cells].mean(axis=1)
                marker_df['mean_expr'] = marker_df['names'].map(lambda x: cluster_means.loc[x])
                
                # Calculate fold change compared to overall mean
                overall_means = expression_df.mean(axis=1)
                marker_df['fold_change'] = marker_df['names'].map(lambda x: cluster_means.loc[x] / (overall_means.loc[x] + 1e-10))
                
                significant_mask = (marker_df['pvals_adj'] < 0.05) & (marker_df['fold_change'] > 2) & (marker_df['mean_expr'] > 0.5)
                significant_proteins_df = marker_df[significant_mask].sort_values(
                    by=['fold_change', 'mean_expr'], ascending=False
                )
                
                top_significant_proteins = []
                for _, row in significant_proteins_df.head(5).iterrows():
                    top_significant_proteins.append({
                        "name": row['names'],
                        "score": float(row['mean_expr']),
                        "fold_change": float(row['fold_change']),
                        "p_value": float(row['pvals']),
                        "p_value_adj": float(row['pvals_adj']),
                        "confidence": 1.0 - float(row['pvals_adj'])  
                    })
                
                all_significant_proteins = []
                for _, row in significant_proteins_df.iterrows():
                    all_significant_proteins.append({
                        "name": row['names'],
                        "score": float(row['mean_expr']),
                        "fold_change": float(row['fold_change']),
                        "p_value": float(row['pvals']),
                        "p_value_adj": float(row['pvals_adj']),
                        "confidence": 1.0 - float(row['pvals_adj'])  
                    })
                
                result.append({
                    "cluster_id": cluster_id,
                    "significant_proteins": top_significant_proteins,
                    "all_significant_proteins": all_significant_proteins
                })
                
            except Exception as e:
                print(f"Error processing cluster {cluster_id}: {str(e)}")
                result.append({
                    "cluster_id": cluster_id,
                    "significant_proteins": [],
                    "all_significant_proteins": []
                })
                continue
        
        return jsonify({
            "success": True,
            "data": result
        })
        
    except Exception as e:
        print(f"Error in get_significant_proteins: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"Error processing significant proteins: {str(e)}"
        }), 500

   