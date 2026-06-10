from time import sleep
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests
import uuid as uuid_lib
import json
from pathlib import Path
from goatools import obo_parser
from goatools.go_enrichment import GOEnrichmentStudy
from goatools.associations import read_ncbi_gene2go
from scipy.stats import zscore
# import gseapy as gp
from utils.uniprot import map_proteins_to_genes
import requests
import os
import scanpy as sc
import anndata as ad

from config.paths import PathConfig

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            if np.isnan(obj):
                return "NaN"  
            elif np.isinf(obj):
                return "Infinity" if obj > 0 else "-Infinity"
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

class EnhancedProteinAnalysis:
    def __init__(self, npy_path, cluster_path, feature_file, uuid):
        self.feature_data = pd.read_csv(feature_file)
        self.proteins = self.feature_data['protein'].values
        print(self.proteins)
        global protein2go, protein2pathway
        try:
            self.protein_to_gene = map_proteins_to_genes(self.proteins)
            
            self.genes = np.array([self.protein_to_gene.get(p, p) for p in self.proteins])
            print(self.genes)
            print(f"Created gene mapping for display")
        except Exception as e:
            print(f"Warning: Error in protein-to-gene mapping: {e}")
            self.protein_to_gene = {p: p for p in self.proteins}
            self.genes = self.proteins

        cache_dir = Path(PathConfig.get_path('protein_cache'))
        os.makedirs(cache_dir, exist_ok=True)
        
        protein2go = {}
        protein2pathway = {}
        
        go_cache_file = cache_dir / "protein2go.json"
        pathway_cache_file = cache_dir / "protein2pathway.json"
        
        if go_cache_file.exists():
            try:
                with open(go_cache_file, 'r') as f:
                    protein2go = json.load(f)
                print(f"Loaded {len(protein2go)} protein-GO mappings from cache")
            except Exception as e:
                print(f"Error loading GO cache: {e}")
        
        if pathway_cache_file.exists():
            try:
                with open(pathway_cache_file, 'r') as f:
                    protein2pathway = json.load(f)
                print(f"Loaded {len(protein2pathway)} protein-pathway mappings from cache")
            except Exception as e:
                print(f"Error loading pathway cache: {e}")
        self.embeddings = np.load(npy_path, allow_pickle=True)
        self.cluster_labels = pd.read_csv(cluster_path)['leiden'].values
        
        cell_columns = self.feature_data.columns[1:]
        self.expression_matrix = self.feature_data.iloc[:, 1:].values
        
        self.cell_ids = cell_columns
        
        annotation_dir = PathConfig.get_path('annotation')
        self.cell_type_data = pd.read_csv(os.path.join(annotation_dir, f"{uuid}.csv"))
        
        self.uuid = uuid
        
        self.analysis_results = {}
    
    def get_cluster_metadata(self):
        unique_clusters = np.unique(self.cluster_labels)
        metadata = {}
        
        for cluster in unique_clusters:
            cluster_str = str(int(cluster))
            cell_count = np.sum(self.cluster_labels == cluster)
            
            cell_type = "Unknown"
            if cluster_str in self.cell_type_data['cluster_id'].astype(str).values:
                cell_type_row = self.cell_type_data[self.cell_type_data['cluster_id'].astype(str) == cluster_str]
                cell_type = cell_type_row['cell_type'].values[0]
                sig_proteins = cell_type_row['significant_proteins'].values[0].split(',')
            else:
                sig_proteins = []
            
            metadata[cluster_str] = {
                'cell_count': int(cell_count),
                'cell_type': cell_type,
                'significant_proteins': sig_proteins
            }
            
        return metadata

    def perform_differential_analysis(self, target_cluster, control_cluster='all'):
        
        result_id = str(uuid_lib.uuid4())
        
        target_indices = np.where(self.cluster_labels == int(target_cluster))[0]
        
        if control_cluster == 'all':
            control_indices = np.where(self.cluster_labels != int(target_cluster))[0]
        else:
            control_indices = np.where(self.cluster_labels == int(control_cluster))[0]
        
        if len(target_indices) < 3 or len(control_indices) < 3:
            return {
                'status': 'error',
                'message': 'Not enough cells in target or control group for statistical analysis'
            }
        
        adata = ad.AnnData(X=self.expression_matrix.T)
        adata.var_names = [str(p) for p in self.proteins] 
        
        cell_indices = np.concatenate([target_indices, control_indices])
        grouping = np.array(['target'] * len(target_indices) + ['control'] * len(control_indices))
        
        adata_subset = adata[cell_indices, :]
        adata_subset.obs['group'] = grouping
        
        # Method 1: Traditional t-test 
        target_expression = self.expression_matrix[:, target_indices]
        control_expression = self.expression_matrix[:, control_indices]
        
        t_test_results = []
        p_threshold = 0.01
        fc_threshold = 1.5
        
        for i, protein in enumerate(self.proteins):
            gene_name = self.protein_to_gene.get(protein, protein)
            
            mean_target = float(np.mean(target_expression[i]))
            mean_control = float(np.mean(control_expression[i]))
            
            if mean_target < 0.01 and mean_control < 0.01:
                continue
                
            log2fc = float(np.log2((mean_target + 0.01) / (mean_control + 0.01)))
            
            if np.isnan(log2fc):
                log2fc = 0.0
            
            try:
                t_stat, p_value = stats.ttest_ind(target_expression[i], control_expression[i], equal_var=False)
                p_value = float(p_value)
                if np.isnan(p_value):
                    p_value = 1.0
            except:
                p_value = 1.0
            
            t_test_results.append({
                'name': str(protein),
                'gene_name': str(gene_name),
                'mean_target': mean_target if not np.isnan(mean_target) else 0.0,
                'mean_control': mean_control if not np.isnan(mean_control) else 0.0,
                'log2fc': log2fc,
                'p_value': p_value,
                'index': int(i)
            })
        
        # Filter and adjust p-values
        t_test_results = [r for r in t_test_results if not pd.isna(r['p_value'])]
        
        if t_test_results:
            p_values = [r['p_value'] for r in t_test_results]
            try:
                adjusted_p_values = multipletests(p_values, method='fdr_bh')[1]
                for i, r in enumerate(t_test_results):
                    r['adj_p_value'] = float(adjusted_p_values[i])
                    r['significant_t_test'] = bool(r['adj_p_value'] < p_threshold and abs(r['log2fc']) > fc_threshold)
            except:
                for r in t_test_results:
                    r['adj_p_value'] = r['p_value']
                    r['significant_t_test'] = bool(r['p_value'] < p_threshold and abs(r['log2fc']) > fc_threshold)
        
        t_test_lookup = {r['name']: r for r in t_test_results}
        
        # Method 2: scanpy's rank_genes_groups with Wilcoxon
        try:
            sc.tl.rank_genes_groups(adata_subset, 'group', groups=['target'], reference='control', 
                                method='wilcoxon', key_added='wilcoxon')
            
            wilcoxon_results = sc.get.rank_genes_groups_df(adata_subset, group='target', key='wilcoxon')
            wilcoxon_results['significant_wilcoxon'] = (
                (wilcoxon_results['pvals_adj'] < p_threshold) & 
                (abs(wilcoxon_results['logfoldchanges']) > fc_threshold)
            )
            
            wilcoxon_lookup = {name: {'significant': sig, 'score': score} 
                            for name, sig, score in zip(
                                wilcoxon_results.index, 
                                wilcoxon_results['significant_wilcoxon'],
                                wilcoxon_results['scores']
                            )}
        except Exception as e:
            print(f"Wilcoxon test failed: {e}")
            wilcoxon_lookup = {}
        
        # Method 3: scanpy's rank_genes_groups with t-test
        try:
            sc.tl.rank_genes_groups(adata_subset, 'group', groups=['target'], reference='control', 
                                method='t-test', key_added='t_test_scanpy')
            
            t_test_scanpy_results = sc.get.rank_genes_groups_df(adata_subset, group='target', key='t_test_scanpy')
            t_test_scanpy_results['significant_t_test_scanpy'] = (
                (t_test_scanpy_results['pvals_adj'] < p_threshold) & 
                (abs(t_test_scanpy_results['logfoldchanges']) > fc_threshold)
            )
            
            t_test_scanpy_lookup = {name: {'significant': sig, 'score': score} 
                                for name, sig, score in zip(
                                    t_test_scanpy_results.index, 
                                    t_test_scanpy_results['significant_t_test_scanpy'],
                                    t_test_scanpy_results['scores']
                                )}
        except Exception as e:
            print(f"Scanpy t-test failed: {e}")
            t_test_scanpy_lookup = {}
        
        # Method 4: scanpy's logreg method
        try:
            sc.tl.rank_genes_groups(adata_subset, 'group', groups=['target'], reference='control', 
                                method='logreg', key_added='logreg')
            
            logreg_results = sc.get.rank_genes_groups_df(adata_subset, group='target', key='logreg')
            score_threshold = np.percentile(logreg_results['scores'], 95) 
            logreg_results['significant_logreg'] = logreg_results['scores'] > score_threshold
            
            logreg_lookup = {name: {'significant': sig, 'score': score} 
                            for name, sig, score in zip(
                                logreg_results.index, 
                                logreg_results['significant_logreg'],
                                logreg_results['scores']
                            )}
        except Exception as e:
            print(f"Logistic regression failed: {e}")
            logreg_lookup = {}
        
        # Combine results from all methods to increase confidence
        combined_results = []
        
        for protein_data in t_test_results:
            protein_name = protein_data['name']
            
            # Count methods that found this protein significant
            significant_count = sum([
                protein_data.get('significant_t_test', False),
                wilcoxon_lookup.get(protein_name, {}).get('significant', False),
                t_test_scanpy_lookup.get(protein_name, {}).get('significant', False),
                logreg_lookup.get(protein_name, {}).get('significant', False)
            ])
            
            # Calculate consensus score
            methods_with_data = sum([
                'significant_t_test' in protein_data,
                protein_name in wilcoxon_lookup,
                protein_name in t_test_scanpy_lookup,
                protein_name in logreg_lookup
            ])
            
            consensus_score = significant_count / max(1, methods_with_data)
            
            # Combine all results
            result = {
                'name': protein_data['name'],
                'gene_name': protein_data['gene_name'],
                'mean_target': protein_data['mean_target'],
                'mean_control': protein_data['mean_control'],
                'log2fc': protein_data['log2fc'],
                'p_value': protein_data['p_value'],
                'adj_p_value': protein_data.get('adj_p_value', protein_data['p_value']),
                'significant_t_test': protein_data.get('significant_t_test', False),
                'significant_wilcoxon': wilcoxon_lookup.get(protein_name, {}).get('significant', False),
                'significant_t_test_scanpy': t_test_scanpy_lookup.get(protein_name, {}).get('significant', False),
                'significant_logreg': logreg_lookup.get(protein_name, {}).get('significant', False),
                'significant_count': significant_count,
                'consensus_score': consensus_score,
                'index': protein_data['index']
            }
           
            if methods_with_data <= 1:
                result['significant'] = significant_count > 0 and abs(result['log2fc']) > fc_threshold
            else:
                result['significant'] = (significant_count/methods_with_data >= 0.5) and abs(result['log2fc']) > fc_threshold
            combined_results.append(result)
        
        combined_results.sort(key=lambda x: (-x['consensus_score'], x['adj_p_value']))
        
        upregulated = sum(1 for r in combined_results if r['significant'] and r['log2fc'] > 0)
        downregulated = sum(1 for r in combined_results if r['significant'] and r['log2fc'] < 0)
        
        cluster_plot = self._generate_cluster_distribution_plot(target_cluster, control_cluster)
        top_proteins_plot = self._generate_top_proteins_plot(combined_results[:20])
        volcano_plot = self._generate_volcano_plot(combined_results)
        
        # top 100 proteins
        for r in combined_results[:100]:
            r['expression_plot'] = self._generate_protein_expression_plot(
                r['index'], r['name'], target_cluster, control_cluster
            )
        
        go_enrichment_plot = None
        pathway_enrichment_plot = None
        
        # Prepare cluster metadata
        cluster_metadata = self.get_cluster_metadata()
        target_cluster_name = f"Cluster {target_cluster} - {cluster_metadata.get(target_cluster, {}).get('cell_type', 'Unknown')}"
        control_cluster_name = "All Other Clusters"
        if control_cluster != 'all':
            control_cluster_name = f"Cluster {control_cluster} - {cluster_metadata.get(control_cluster, {}).get('cell_type', 'Unknown')}"
        
        # Compile final analysis result
        analysis_result = {
            'result_id': result_id,
            'target_cluster': target_cluster,
            'control_cluster': control_cluster,
            'target_cluster_name': target_cluster_name,
            'control_cluster_name': control_cluster_name,
            'proteins': combined_results,
            'stats': {
                'total_proteins': len(combined_results),
                'upregulated': upregulated,
                'downregulated': downregulated,
                'p_threshold': p_threshold,
                'fc_threshold': fc_threshold,
                'methods_used': {
                    't_test': True,
                    'wilcoxon': len(wilcoxon_lookup) > 0,
                    't_test_scanpy': len(t_test_scanpy_lookup) > 0,
                    'logreg': len(logreg_lookup) > 0
                }
            },
            'plots': {
                'cluster_plot': cluster_plot,
                'top_proteins_plot': top_proteins_plot,
                'volcano_plot': volcano_plot,
                'go_enrichment': go_enrichment_plot,
                'pathway_enrichment': pathway_enrichment_plot
            }
        }
        
        self.analysis_results[result_id] = analysis_result

        return analysis_result
    
    def _generate_cluster_distribution_plot(self, target_cluster, control_cluster):
        unique_clusters = np.unique(self.cluster_labels)
        cluster_counts = []
        
        cluster_metadata = self.get_cluster_metadata()
        
        for cluster in unique_clusters:
            cluster_str = str(int(cluster))
            count = int(np.sum(self.cluster_labels == cluster))
            
            cell_type = cluster_metadata.get(cluster_str, {}).get('cell_type', 'Unknown')
            cluster_label = f'Cluster {cluster_str} - {cell_type}'
            
            if cluster_str == target_cluster:
                category = 'Target'
            elif control_cluster != 'all' and cluster_str == control_cluster:
                category = 'Control'
            else:
                category = 'Other' if control_cluster != 'all' else 'Control'
            
            cluster_counts.append({
                'Cluster': cluster_label,
                'Cell Count': count,
                'Category': category
            })
        
        df = pd.DataFrame(cluster_counts)
        
        # Generate plot
        fig = px.bar(
            df, 
            x='Cluster', 
            y='Cell Count', 
            color='Category',
            color_discrete_map={'Target': '#1f77b4', 'Control': '#ff7f0e', 'Other': '#d3d3d3'},
            title='Cell Distribution Across Cell Types'
        )
        
        fig.update_layout(
            xaxis_title='Cluster-Type',
            yaxis_title='Number of Cells',
            legend_title='Group'
        )
        
        return json.dumps(fig.to_dict(), cls=NumpyEncoder)

    
    def _generate_top_proteins_plot(self, top_proteins):
        """Generate bar plot of top differentially expressed proteins"""
        plot_data = []
        
        for p in top_proteins:
            if p['significant']:
                plot_data.append({
                    'Protein': p['name'],
                    'Log2 Fold Change': float(p['log2fc']),
                    'Significance': '-log10(adj p-value)',
                    'Value': float(-np.log10(p['adj_p_value'])),
                    'Direction': 'Up-regulated' if p['log2fc'] > 0 else 'Down-regulated'
                })
        
        # Sort by absolute fold change if there are proteins to plot
        if plot_data:
            df = pd.DataFrame(plot_data)
            df = df.sort_values('Log2 Fold Change', key=abs, ascending=False)
            
            # Generate plot
            fig = px.bar(
                df,
                x='Protein',
                y='Log2 Fold Change',
                color='Direction',
                color_discrete_map={'Up-regulated': '#1f77b4', 'Down-regulated': '#d62728'},
                hover_data=['Value'],
                title='Top Differentially Expressed Proteins'
            )
            
            fig.update_layout(
                xaxis_title='Protein',
                yaxis_title='Log2 Fold Change',
                xaxis={'categoryorder': 'array', 'categoryarray': df['Protein'].tolist()}
            )
            
            return json.dumps(fig.to_dict(), cls=NumpyEncoder)
        else:
            # Create empty plot if no significant proteins
            fig = go.Figure()
            fig.update_layout(
                title='No Significant Differentially Expressed Proteins Found',
                xaxis_title='Protein',
                yaxis_title='Log2 Fold Change'
            )
            return json.dumps(fig.to_dict(), cls=NumpyEncoder)
    
    def _generate_volcano_plot(self, results):
        """Generate volcano plot of differential expression results"""
        # Prepare data
        plot_data = []
        
        for r in results:
            adj_p_value = r['adj_p_value'] if not np.isnan(r['adj_p_value']) else 1.0
            log2fc = r['log2fc'] if not np.isnan(r['log2fc']) else 0.0
            mean_target = r['mean_target'] if not np.isnan(r['mean_target']) else 0.0
            mean_control = r['mean_control'] if not np.isnan(r['mean_control']) else 0.0
            
            significance_score = float(-np.log10(adj_p_value)) if adj_p_value > 0 else 0
            
            if r['significant']:
                if log2fc > 0:
                    category = 'Up-regulated'
                else:
                    category = 'Down-regulated'
            else:
                category = 'Not Significant'

            protein_label = f"{r['name']} ({r['gene_name']})" if r['gene_name'] != r['name'] else r['name']
            plot_data.append({
                'Protein': protein_label,
                'Raw Protein': r['name'],
                'Log2 Fold Change': float(log2fc),
                '-log10(adj p-value)': significance_score,
                'Category': category,
                'Mean Expression (Target)': float(mean_target),
                'Mean Expression (Control)': float(mean_control)
            })
        
        df = pd.DataFrame(plot_data)
        
        fig = px.scatter(
            df,
            x='Log2 Fold Change',
            y='-log10(adj p-value)',
            color='Category',
            color_discrete_map={
                'Up-regulated': '#1f77b4',
                'Down-regulated': '#d62728',
                'Not Significant': '#d3d3d3'
            },
            hover_data=['Protein', 'Mean Expression (Target)', 'Mean Expression (Control)'],
            title='Volcano Plot of Differential Expression'
        )
        
        # Add significance thresholds
        y_max = float(df['-log10(adj p-value)'].max() * 1.1) if not df.empty else 10
        x_min = float(df['Log2 Fold Change'].min() * 1.1) if not df.empty else -5
        x_max = float(df['Log2 Fold Change'].max() * 1.1) if not df.empty else 5
        
        fig.add_shape(
            type='line', 
            x0=-1, x1=-1, 
            y0=0, y1=y_max,
            line=dict(color='grey', dash='dash')
        )
        
        fig.add_shape(
            type='line', 
            x0=1, x1=1, 
            y0=0, y1=y_max,
            line=dict(color='grey', dash='dash')
        )
        
        fig.add_shape(
            type='line',
            x0=x_min, 
            x1=x_max,
            y0=-np.log10(0.05), y1=-np.log10(0.05),
            line=dict(color='grey', dash='dash')
        )
        
        # Add labels for top significant proteins
        top_proteins = df[df['Category'] != 'Not Significant'].nlargest(15, '-log10(adj p-value)')
        
        if not top_proteins.empty:
            label_trace = go.Scatter(
                x=top_proteins['Log2 Fold Change'].tolist(),
                y=top_proteins['-log10(adj p-value)'].tolist(),
                mode='text',
                text=top_proteins['Protein'].tolist(),
                textposition='top center',
                showlegend=False
            )
            
            fig.add_trace(label_trace)
        
        fig.update_layout(
            xaxis_title='Log2 Fold Change',
            yaxis_title='-log10(adjusted p-value)',
            legend_title='Significance'
        )
        return json.dumps(fig.to_dict(), cls=NumpyEncoder)
    
    def _generate_protein_expression_plot(self, protein_idx, protein_name, target_cluster, control_cluster):

        gene_name = self.protein_to_gene.get(protein_name, protein_name)
        combined_name = f"{protein_name} ({gene_name})" if gene_name != protein_name else protein_name
        protein_expression = self.expression_matrix[protein_idx]
        
        # Get cluster metadata to access cell types
        cluster_metadata = self.get_cluster_metadata()
        
        # Create data for boxplot
        unique_clusters = np.unique(self.cluster_labels)
        plot_data = []
        
        for cluster in unique_clusters:
            cluster_str = str(int(cluster))
            cluster_indices = np.where(self.cluster_labels == cluster)[0]
            cluster_expression = protein_expression[cluster_indices]
            
            # Get cell type for this cluster
            cell_type = cluster_metadata.get(cluster_str, {}).get('cell_type', 'Unknown')
            cluster_label = f'Cluster {cluster_str} - {cell_type}'
            
            # Determine category
            if cluster_str == target_cluster:
                category = 'Target'
            elif control_cluster != 'all' and cluster_str == control_cluster:
                category = 'Control'
            else:
                category = 'Other' if control_cluster != 'all' else 'Control'
            
            for exp in cluster_expression:
                plot_data.append({
                    'Cluster': cluster_label,
                    'Expression': float(exp),
                    'Category': category
                })
        
        df = pd.DataFrame(plot_data)
        
        fig = px.box(
            df,
            x='Cluster',
            y='Expression',
            color='Category',
            color_discrete_map={'Target': '#1f77b4', 'Control': '#ff7f0e', 'Other': '#d3d3d3'},
            title=f'{combined_name} Expression Across Cell Types',
            points='all'
        )
        
        fig.update_layout(
            xaxis_title='Cluster-Type',
            yaxis_title='Expression Level',
            boxmode='group'
        )
        
        return json.dumps(fig.to_dict(), cls=NumpyEncoder)

    
    def generate_heatmap(self, result_id, count=20):
        """Generate heatmap for top differentially expressed proteins"""
        if result_id not in self.analysis_results:
            return None
        
        result = self.analysis_results[result_id]
        
        # Get top significant proteins
        significant_proteins = [p for p in result['proteins'] if p['significant']]
        significant_proteins.sort(key=lambda x: abs(x['log2fc']), reverse=True)
        
        top_proteins = significant_proteins[:count]
        if not top_proteins:
            # Create empty heatmap if no significant proteins
            fig = go.Figure()
            fig.update_layout(
                title='No Significant Differentially Expressed Proteins Found',
                xaxis_title='Cluster',
                yaxis_title='Protein'
            )
            return json.dumps(fig.to_dict(), cls=NumpyEncoder)
        
        protein_indices = [p['index'] for p in top_proteins]
        protein_labels = []
        for p in top_proteins:
            if p['gene_name'] != p['name']:
                protein_labels.append(f"{p['name']} ({p['gene_name']})")
            else:
                protein_labels.append(p['name'])
        cluster_metadata = self.get_cluster_metadata()
        
        unique_clusters = np.unique(self.cluster_labels)
        cluster_means = np.zeros((len(protein_indices), len(unique_clusters)))
        
        cluster_labels = []
        for cluster in unique_clusters:
            cluster_str = str(int(cluster))
            cell_type = cluster_metadata.get(cluster_str, {}).get('cell_type', 'Unknown')
            cluster_labels.append(f'Cluster {cluster_str} - {cell_type}')
        
        for i, cluster in enumerate(unique_clusters):
            cluster_indices = np.where(self.cluster_labels == cluster)[0]
            for j, protein_idx in enumerate(protein_indices):
                cluster_means[j, i] = np.mean(self.expression_matrix[protein_idx, cluster_indices])
        
        # Z-score normalize for better visualization

        normalized_means = np.zeros_like(cluster_means)
        for i in range(len(protein_indices)):
            normalized_means[i, :] = zscore(cluster_means[i, :])
        
        # Convert numpy array to list for JSON serialization
        normalized_means_list = normalized_means.tolist()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=normalized_means_list,
            x=cluster_labels,
            y=protein_labels,
            colorscale='RdBu_r',
            zmid=0,
            colorbar=dict(title='Z-score')
        ))
        
        
        fig.update_layout(
            title=f'Heatmap of Top {count} Differentially Expressed Proteins',
            xaxis_title='Cluster-Type',
            yaxis_title='Protein',
            xaxis={'categoryorder': 'array', 'categoryarray': cluster_labels}
        )
        
        return json.dumps(fig.to_dict(), cls=NumpyEncoder)


    def _generate_go_enrichment_plot(self, significant_proteins):
        try:
            if not significant_proteins:
                print("No proteins provided for GO enrichment")
                return self._create_empty_plot("No significant proteins for GO enrichment")

            protein_to_gos = {}
            for protein in self.proteins:
                protein_to_gos[protein] = protein2go.get(protein, []) if 'protein2go' in globals() else []
            
            background_proteins = set(self.proteins)
            study_proteins = set(significant_proteins)
            
            annotated_study = sum(1 for p in study_proteins if protein_to_gos.get(p, []))
            annotated_bg = sum(1 for p in background_proteins if protein_to_gos.get(p, []))
            
            print(f"Study: {len(study_proteins)} proteins, {annotated_study} with GO annotations")
            print(f"Background: {len(background_proteins)} proteins, {annotated_bg} with GO annotations")
            
            if annotated_study < 5:
                return self._create_empty_plot("Insufficient GO annotations for enrichment analysis")
            
            go_term_counts = {}
            for protein in background_proteins:
                for go_term in protein_to_gos.get(protein, []):
                    if go_term not in go_term_counts:
                        go_term_counts[go_term] = {"bg_count": 0, "study_count": 0, "name": go_term}
                    go_term_counts[go_term]["bg_count"] += 1
                    
            for protein in study_proteins:
                for go_term in protein_to_gos.get(protein, []):
                    if go_term in go_term_counts:
                        go_term_counts[go_term]["study_count"] += 1
            
            enrichment_results = []
            for go_term, counts in go_term_counts.items():
                if counts["study_count"] < 2:  
                    continue
            
                contingency_table = [
                    [counts["study_count"], len(study_proteins) - counts["study_count"]],
                    [counts["bg_count"] - counts["study_count"], 
                    len(background_proteins) - len(study_proteins) - (counts["bg_count"] - counts["study_count"])]
                ]
                
                # Calculate p-value
                try:
                    from scipy.stats import fisher_exact
                    odds_ratio, p_value = fisher_exact(contingency_table)
                except:
                    continue
                    
                # Calculate fold enrichment
                fold_enrichment = (counts["study_count"] / len(study_proteins)) / (counts["bg_count"] / len(background_proteins))
                
                enrichment_results.append({
                    "go_term": go_term,
                    "name": counts["name"],
                    "study_count": counts["study_count"],
                    "bg_count": counts["bg_count"],
                    "p_value": p_value,
                    "fold_enrichment": fold_enrichment
                })
            
            # Apply multiple testing correction
            if enrichment_results:
                p_values = [r["p_value"] for r in enrichment_results]
                try:
                    from statsmodels.stats.multitest import multipletests
                    adjusted_p_values = multipletests(p_values, method='fdr_bh')[1]
                    
                    for i, r in enumerate(enrichment_results):
                        r["adj_p_value"] = adjusted_p_values[i]
                except:
                    for r in enrichment_results:
                        r["adj_p_value"] = r["p_value"] 
            
            significant_results = [r for r in enrichment_results if r["adj_p_value"] < 0.05]
            
            if significant_results:
                print(f"Found {len(significant_results)} significant GO terms")
                
                significant_results.sort(key=lambda r: r["adj_p_value"])
                top_results = significant_results[:15]
                
                import pandas as pd
                import numpy as np
                
                df = pd.DataFrame({
                    'GO Term': [r["name"] for r in top_results],
                    '-log10(p-value)': [-np.log10(r["adj_p_value"]) for r in top_results],
                    'Fold Enrichment': [r["fold_enrichment"] for r in top_results],
                    'Protein Count': [r["study_count"] for r in top_results]
                })
                
                df = df.sort_values('-log10(p-value)', ascending=True)
                
                import plotly.express as px
                
                fig = px.bar(
                    df,
                    y='GO Term',
                    x='-log10(p-value)',
                    color='Protein Count',
                    color_continuous_scale='Viridis',
                    text='Protein Count',
                    title='GO Biological Process Enrichment',
                    orientation='h'
                )
                
                fig.update_layout(
                    xaxis_title='-log10(FDR)',
                    yaxis_title='GO Biological Process',
                    height=600,
                    margin=dict(l=250, r=50, t=50, b=50)
                )
                
                return json.dumps(fig.to_dict(), cls=NumpyEncoder)
            else:
                return self._create_empty_plot("No significant GO terms found")
                    
        except Exception as e:
            print(f"Error in GO enrichment analysis: {e}")
            import traceback
            traceback.print_exc()
            return self._create_empty_plot(f"Error: {str(e)}")

    def _generate_pathway_enrichment_plot(self, significant_proteins):
        """
        Generate pathway enrichment analysis using simplified approach
        """
        try:
            if not significant_proteins:
                print("No proteins provided for pathway enrichment")
                return self._create_empty_plot("No significant proteins for pathway enrichment")

            # Simplified pathway mapping - using mock data if needed
            mock_pathways = {
                "Metabolism": [],
                "Signal Transduction": [],
                "Immune System": [],
                "Gene Expression": [],
                "Cell Cycle": []
            }
            
            # Get random proteins for each pathway for mock data
            import random
            for protein in self.proteins:
                for pathway in mock_pathways:
                    if random.random() < 0.05:  # 5% chance of a protein being in a pathway
                        mock_pathways[pathway].append(protein)
            
            # Use protein2pathway if available, otherwise use mock data
            protein_pathways = {}
            if 'protein2pathway' in globals() and protein2pathway:
                for protein in self.proteins:
                    protein_pathways[protein] = protein2pathway.get(protein, [])
            else:
                for protein in self.proteins:
                    pathways_list = []
                    for pathway, proteins in mock_pathways.items():
                        if protein in proteins:
                            pathways_list.append(f"MOCK:{pathway}")
                    protein_pathways[protein] = pathways_list
            
            # Calculate enrichment
            pathway_stats = {}
            bg_size = len(self.proteins)
            study_size = len(significant_proteins)
            
            # Count pathways in background
            for protein in self.proteins:
                pathways = protein_pathways.get(protein, [])
                for pathway in pathways:
                    if pathway not in pathway_stats:
                        pathway_stats[pathway] = {'background_count': 0, 'study_count': 0, 'pathway_info': pathway}
                    pathway_stats[pathway]['background_count'] += 1
            
            for protein in significant_proteins:
                pathways = protein_pathways.get(protein, [])
                for pathway in pathways:
                    if pathway in pathway_stats:
                        pathway_stats[pathway]['study_count'] += 1
            
            enrichment_results = []
            for pathway, stats in pathway_stats.items():
                if stats['study_count'] < 2:  
                    continue
                    
                try:
                    from scipy.stats import fisher_exact
                    contingency_table = [
                        [stats['study_count'], study_size - stats['study_count']],
                        [stats['background_count'] - stats['study_count'], 
                        bg_size - stats['background_count'] - (study_size - stats['study_count'])]
                    ]
                    odds_ratio, p_value = fisher_exact(contingency_table)
                except:
                    continue
                
                fold_enrichment = (stats['study_count'] / study_size) / (stats['background_count'] / bg_size)
                
                pathway_parts = pathway.split('|')
                pathway_id = pathway_parts[0]
                pathway_name = pathway_parts[1] if len(pathway_parts) > 1 else pathway_id
                
                enrichment_results.append({
                    'pathway_id': pathway_id,
                    'pathway_name': pathway_name,
                    'study_count': stats['study_count'],
                    'background_count': stats['background_count'],
                    'fold_enrichment': fold_enrichment,
                    'p_value': p_value
                })
            
            if enrichment_results:
                try:
                    from statsmodels.stats.multitest import multipletests
                    p_values = [r['p_value'] for r in enrichment_results]
                    adj_p_values = multipletests(p_values, method='fdr_bh')[1]
                    
                    for i, r in enumerate(enrichment_results):
                        r['adj_p_value'] = adj_p_values[i]
                except:
                    for r in enrichment_results:
                        r['adj_p_value'] = r['p_value'] 
            
            significant_results = [r for r in enrichment_results if r['adj_p_value'] < 0.2]
            
            if significant_results:
                print(f"Found {len(significant_results)} significant pathways")
                
                significant_results.sort(key=lambda r: r['adj_p_value'])
                top_results = significant_results[:15]
                
                import pandas as pd
                import numpy as np
                
                df = pd.DataFrame({
                    'Pathway': [f"{r['pathway_name']} ({r['pathway_id']})" for r in top_results],
                    '-log10(p-value)': [-np.log10(r['adj_p_value']) for r in top_results],
                    'Fold Enrichment': [r['fold_enrichment'] for r in top_results],
                    'Protein Count': [r['study_count'] for r in top_results]
                })
                
                df = df.sort_values('-log10(p-value)', ascending=True)
                
                import plotly.express as px
                
                fig = px.bar(
                    df,
                    y='Pathway',
                    x='-log10(p-value)',
                    color='Protein Count',
                    color_continuous_scale='Viridis',
                    text='Protein Count',
                    title='Pathway Enrichment Analysis',
                    orientation='h'
                )
                
                fig.update_layout(
                    xaxis_title='-log10(FDR)',
                    yaxis_title='Pathway',
                    height=600,
                    margin=dict(l=250, r=50, t=50, b=50)
                )
                
                return json.dumps(fig.to_dict(), cls=NumpyEncoder)
            else:
                return self._create_empty_plot("No significant pathways found")
                    
        except Exception as e:
            print(f"Error in pathway enrichment analysis: {e}")
            import traceback
            traceback.print_exc()
            return self._create_empty_plot(f"Error: {str(e)}")

    def _create_empty_plot(self, message="No data available"):
        import plotly.graph_objects as go
        
        fig = go.Figure()
        fig.add_annotation(
            x=0.5, y=0.5,
            text=message,
            font=dict(size=20),
            showarrow=False
        )
        fig.update_layout(
            title="Enrichment Analysis",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        return json.dumps(fig.to_dict(), cls=NumpyEncoder)

def map_proteins_to_go(protein_ids, retries=2, batch_size=50):
    
    cache_dir = Path(PathConfig.get_path('protein_cache'))
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = cache_dir / "protein2go.json"
    
    protein_to_go = {}
    if cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                protein_to_go = json.load(f)
            print(f"Loaded {len(protein_to_go)} cached protein-GO mappings")
        except Exception as e:
            print(f"Error loading GO cache: {e}")
            protein_to_go = {}
    
    if isinstance(protein_ids, np.ndarray):
        protein_ids = protein_ids.tolist()
    
    proteins_to_query = [p for p in protein_ids if p not in protein_to_go]
    
    if not proteins_to_query:
        print("All proteins found in GO cache")
        return protein_to_go
    
    print(f"Querying {len(proteins_to_query)} proteins for GO terms from UniProt")
    
    for i in range(0, len(proteins_to_query), batch_size):
        batch = proteins_to_query[i:i+batch_size]
        
        for attempt in range(retries + 1):
            try:
                query = " OR ".join(f"accession:{p}" for p in batch)
                url = "https://rest.uniprot.org/uniprotkb/search"
                params = {
                    "query": query,
                    "format": "json",
                    "fields": "accession,go_id",
                    "size": batch_size
                }
                
                response = requests.get(url, params=params, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    for entry in data.get('results', []):
                        accession = entry.get('primaryAccession')
                        if not accession:
                            continue
                        
                        go_terms = []
                        if 'uniProtKBCrossReferences' in entry:
                            for ref in entry['uniProtKBCrossReferences']:
                                if ref.get('database') == 'GO':
                                    go_id = ref.get('id')
                                    if go_id and go_id.startswith('GO:'):
                                        go_terms.append(go_id)
                        
                        protein_to_go[accession] = go_terms
                    
                    for p in batch:
                        if p not in protein_to_go:
                            protein_to_go[p] = []
                    
                    break
                    
                elif response.status_code == 429:  
                    if attempt < retries:
                        wait_time = 2 ** attempt
                        print(f"Rate limited, retrying in {wait_time}s...")
                        sleep(wait_time)
                    else:
                        print(f"Rate limit exceeded, could not retrieve GO terms for batch")
                        for p in batch:
                            if p not in protein_to_go:
                                protein_to_go[p] = []
                else:
                    print(f"Error from UniProt API: {response.status_code}")
                    for p in batch:
                        if p not in protein_to_go:
                            protein_to_go[p] = []
                    break
                
            except Exception as e:
                print(f"Error processing batch: {e}")
                if attempt < retries:
                    sleep(1)
                else:
                    for p in batch:
                        if p not in protein_to_go:
                            protein_to_go[p] = []
        
        try:
            with open(cache_file, 'w') as f:
                json.dump(protein_to_go, f)
        except Exception as e:
            print(f"Error saving GO cache: {e}")
        
        sleep(0.5)
    
    for protein_id in protein_ids:
        if protein_id not in protein_to_go:
            protein_to_go[protein_id] = []
    
    print(f"Mapped {sum(1 for p, terms in protein_to_go.items() if terms)} proteins to GO terms")
    return protein_to_go

analysis_instances = {}

def get_analysis_instance(uuid):
    """Get or create an analysis instance for the given UUID"""
    if uuid in analysis_instances:
        return analysis_instances[uuid]
    
    result_dir = Path(PathConfig.get_path('result'))
    cluster_dir = Path(PathConfig.get_path('result_cluster'))
    feature_dir = Path(PathConfig.get_path('feature'))

    npy_path = result_dir / f"{uuid}.npy"
    cluster_path = cluster_dir / f"{uuid}.csv"
    feature_path = feature_dir / f"{uuid}.csv"
    
    if not npy_path.exists() or not cluster_path.exists() or not feature_path.exists():
        return None
    
    analysis = EnhancedProteinAnalysis(
        npy_path=str(npy_path),
        cluster_path=str(cluster_path),
        feature_file=str(feature_path),
        uuid=uuid
    )
    
    analysis_instances[uuid] = analysis
    return analysis

