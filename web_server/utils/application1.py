import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import umap
class ProteinDistributionAnalysis:
    def __init__(self, npy_path, cluster_path, feature_file, uuid):
      
        self.feature_data = pd.read_csv(feature_file)
        self.proteins = self.feature_data['protein'].values
        
        self.embeddings = np.load(npy_path)
        
        self.cluster_labels = pd.read_csv(cluster_path)['leiden'].values
        self.expression_matrix = self.feature_data.iloc[:, 1:].fillna(0.0).values.T

        reducer = umap.UMAP(random_state=42)
        self.umap_coords = reducer.fit_transform(self.embeddings)
        
       
        self.protein_to_index = {protein: i for i, protein in enumerate(self.proteins)}
        
    def generate_cluster_plots(self, selected_cluster, significant_proteins,cell_type):
      
        cluster_fig = go.Figure()
        
  
        mask_other = self.cluster_labels != int(selected_cluster)
        cluster_fig.add_trace(go.Scatter(
            x=self.umap_coords[mask_other, 0],
            y=self.umap_coords[mask_other, 1],
            mode='markers',
            marker=dict(color='lightgray', size=5, opacity=0.5),
            name='Other types'
        ))
        
     
        mask_selected = self.cluster_labels == int(selected_cluster)
        cluster_fig.add_trace(go.Scatter(
            x=self.umap_coords[mask_selected, 0],
            y=self.umap_coords[mask_selected, 1],
            mode='markers',
            marker=dict(color='red', size=5),
            name=f' {cell_type}'
        ))
        
        cluster_fig.update_layout(
            title=f'Distribution of {cell_type}',
            xaxis_title='UMAP1',
            yaxis_title='UMAP2',
            showlegend=True
        )
        
       
        protein_plots = []
        
        if not significant_proteins:
            blank_fig = go.Figure()
            blank_fig.add_annotation(
                text=f"No significant proteins found for {cell_type}",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False
            )
            protein_plots.append({
                'name': 'no_significant_proteins',
                'plot': blank_fig.to_json()
            })
        else:
            for protein_name in significant_proteins:
                protein_name = protein_name.strip()
                
               
                if protein_name not in self.protein_to_index:
                    print(f"Protein {protein_name} not found in dataset")
                    continue
                    
                protein_idx = self.protein_to_index[protein_name]
                
                expression_values = self.expression_matrix[:, protein_idx]
                
               
                mean_in_cluster = np.mean(expression_values[mask_selected])
                mean_outside_cluster = np.mean(expression_values[mask_other])
                fold_change = mean_in_cluster / (mean_outside_cluster + 1e-10)
                
                fig = go.Figure()
                
              
                fig.add_trace(go.Scatter(
                    x=self.umap_coords[mask_other, 0],
                    y=self.umap_coords[mask_other, 1],
                    mode='markers',
                    marker=dict(
                        color='lightgray',
                        size=5,
                        opacity=0.5
                    ),
                    name='Other types'
                ))
                
            
                fig.add_trace(go.Scatter(
                    x=self.umap_coords[mask_selected, 0],
                    y=self.umap_coords[mask_selected, 1],
                    mode='markers',
                    marker=dict(
                        color=expression_values[mask_selected],
                        colorscale='Viridis',
                        showscale=True,
                        size=5,
                        colorbar=dict(
                            title='Expression',
                            titleside='right'
                        )
                    ),
                    text=[f'Expression: {val:.2f}' for val in expression_values[mask_selected]],
                    name=f'{cell_type}'
                ))
                
                fig.update_layout(
                    title=f'{protein_name} Expression in {cell_type}<br>' +
                          f'(Mean: {mean_in_cluster:.2f}, FC: {fold_change:.2f})',
                    xaxis_title='UMAP1',
                    yaxis_title='UMAP2',
                    showlegend=True
                )
                
                protein_plots.append({
                    'name': protein_name,
                    'plot': fig.to_json()
                })
        
        return {
            'cluster_plot': cluster_fig.to_json(),
            'protein_plots': protein_plots
        }