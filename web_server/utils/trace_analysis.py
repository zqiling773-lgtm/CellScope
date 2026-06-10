import numpy as np
import pandas as pd
import scanpy as sc
import plotly.graph_objects as go
import plotly.express as px
from anndata import AnnData
from sklearn import neighbors as nn
from scipy.spatial.distance import pdist
from flask import request, jsonify, current_app
from pathlib import Path
import traceback
import json


class TrajectoryAnalysis:
    def __init__(self, embedding_path, cluster_path, uuid_csv_path):
        self.adata = self._load_data(embedding_path, cluster_path, uuid_csv_path)

    def _load_data(self, embedding_path, cluster_path, uuid_csv_path):
        try:
            embeddings = np.load(embedding_path, allow_pickle=True)
            clusters_df = pd.read_csv(cluster_path)

            if 'leiden' not in clusters_df.columns:
                raise ValueError("Cluster file must contain a 'leiden' column")

            adata = AnnData(X=embeddings)
            adata.obs['leiden'] = clusters_df['leiden'].astype(str).values

            # Load cell type information from uuid.csv
            uuid_df = pd.read_csv(uuid_csv_path)
            cluster_celltype_dict = dict(zip(uuid_df['cluster_id'].astype(str), uuid_df['cell_type']))

            # Map leiden clusters to cell types
            adata.obs['cell_type'] = adata.obs['leiden'].map(cluster_celltype_dict).fillna('Unknown')

            sc.pp.neighbors(adata, n_neighbors=15, use_rep='X')
            if 'X_umap' not in adata.obsm:
                sc.tl.umap(adata)

            return adata

        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    def get_cluster_info(self):
        try:
            cluster_counts = self.adata.obs['leiden'].value_counts().to_dict()
            
            cluster_cell_types = {}
            if 'cell_type' in self.adata.obs:
                for cluster_id in self.adata.obs['leiden'].unique():
                    cluster_cells = self.adata.obs[self.adata.obs['leiden'] == cluster_id]
                    if len(cluster_cells) > 0:
                        most_common_type = cluster_cells['cell_type'].value_counts().idxmax()
                        cluster_cell_types[cluster_id] = most_common_type
                    else:
                        cluster_cell_types[cluster_id] = 'Unknown'
            
            cluster_info = []
            for cluster_id, count in cluster_counts.items():
                cell_type = cluster_cell_types.get(cluster_id, 'Unknown')
                cluster_info.append({
                    'id': cluster_id,
                    'cellCount': int(count),
                    'cellType': cell_type
                })
            
            cluster_info.sort(key=lambda x: int(x['id']))
            
            return cluster_info
            
        except Exception as e:
            raise Exception(f"Error getting cluster info: {str(e)}")

    def run_paga(self, n_neighbors=15, root_cluster='auto'):
        """Run PAGA and pseudotime analysis with custom parameters"""
        try:
            sc.pp.neighbors(self.adata, n_neighbors=n_neighbors, use_rep='X')
            
            # Run PAGA
            sc.tl.paga(self.adata)
            
            # Ensure PAGA layout is generated
            if 'pos' not in self.adata.uns.get('paga', {}):
                sc.pl.paga(self.adata, layout='fr', show=False)
            
            # Compute pseudotime
            sc.tl.diffmap(self.adata)
            
            # Set root cell for pseudotime based on parameter
            if root_cluster == 'auto':
                root_cluster = self.adata.obs['leiden'].value_counts().idxmax()
            
            # Find cell from specified cluster to use as root
            self.adata.uns['iroot'] = np.flatnonzero(self.adata.obs['leiden'] == root_cluster)[0]
            
            # Run diffusion pseudotime
            sc.tl.dpt(self.adata)
            
            # Generate plots
            paga_plot = self._create_paga_plot()
            pseudotime_plot = self._create_pseudotime_plot()
            
            return {
                'paga': paga_plot,
                'pseudotime': pseudotime_plot
            }
            
        except Exception as e:
            raise Exception(f"Error in PAGA analysis: {str(e)}")

    def _create_paga_plot(self):
        """Create enhanced PAGA plot with better styling"""
        try:
            pos = self.adata.uns['paga']['pos']
            connectivities = self.adata.uns['paga']['connectivities'].toarray()
            
            # Get cluster sizes for node sizing
            cluster_sizes = self.adata.obs['leiden'].value_counts().loc[sorted(self.adata.obs['leiden'].unique())]
            
            # Scale node sizes based on cluster cell counts (min 20, max 50)
            min_size = 20
            max_size = 50
            if len(cluster_sizes) > 1:
                min_count = cluster_sizes.min()
                max_count = cluster_sizes.max()
                norm_sizes = min_size + (cluster_sizes - min_count) * (max_size - min_size) / (max_count - min_count)
            else:
                norm_sizes = [35] * len(cluster_sizes)  # Default size if only one cluster
            cluster_cell_types = dict(self.adata.obs.groupby('leiden')['cell_type'].first())
            
            # Create nodes trace with hover info
            node_trace = go.Scatter(
                x=pos[:, 0],
                y=pos[:, 1],
                mode='markers+text',
                marker=dict(
                    size=norm_sizes,
                    color=px.colors.qualitative.Set3[:len(pos)],
                    line=dict(color='black', width=1)
                ),
                text=[f"C{i} - {cluster_cell_types[str(i)]}" for i in range(len(pos))], 
                hovertext=[f'Cluster {i} - {cluster_cell_types[str(i)]}<br>{cluster_sizes.iloc[i]} cells' for i in range(len(pos))],
                hoverinfo='text',
                textposition='middle center',
                name='Clusters'
            )

            
            # Create edges with varying width based on connectivity strength
            edge_traces = []
            for i in range(len(connectivities)):
                for j in range(i + 1, len(connectivities)):
                    if connectivities[i, j] > 0:
                        # Scale edge width by connectivity strength
                        width = connectivities[i, j] * 5
                        edge_traces.append(go.Scatter(
                            x=[pos[i, 0], pos[j, 0]],
                            y=[pos[i, 1], pos[j, 1]],
                            mode='lines',
                            line=dict(
                                width=width,
                                color='rgba(100,100,100,0.7)'
                            ),
                            hoverinfo='text',
                            hovertext=f'Connection strength: {connectivities[i, j]:.3f}',
                            showlegend=False
                        ))
            
            # Create figure with improved layout
            fig = go.Figure(data=[*edge_traces, node_trace])
            fig.update_layout(
                title='PAGA Trajectory Graph',
                showlegend=False,
                hovermode='closest',
                plot_bgcolor='white',
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False
                ),
                yaxis=dict(
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False
                ),
                annotations=[
                    dict(
                        x=0.01,
                        y=0.99,
                        xref="paper",
                        yref="paper",
                        text="Node size: cell count<br>Edge width: connection strength",
                        showarrow=False,
                        font=dict(size=10),
                        bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="gray",
                        borderwidth=1,
                        borderpad=4,
                        align="left"
                    )
                ]
            )
            
            return fig.to_json()
            
        except Exception as e:
            raise Exception(f"Error creating PAGA plot: {str(e)}")

    def _create_pseudotime_plot(self):
        """Create enhanced pseudotime plot with improved styling"""
        try:
            fig = go.Figure(data=go.Scatter(
                x=self.adata.obsm['X_umap'][:, 0],
                y=self.adata.obsm['X_umap'][:, 1],
                mode='markers',
                marker=dict(
                    size=8,
                    color=self.adata.obs['dpt_pseudotime'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(
                        title='Pseudotime',
                        title_side='right',
                        thickness=15,
                        len=0.9
                    ),
                    opacity=0.8
                ),
                text=[
                    f"Cluster: {c} - {ct}<br>Pseudotime: {pt:.2f}" for c, ct, pt in zip(
                        self.adata.obs['leiden'], 
                        self.adata.obs['cell_type'],
                        self.adata.obs['dpt_pseudotime']
                    )
                ],
                hoverinfo='text',
                name='Cells'
            ))

            fig.update_layout(
                title='Pseudotime Analysis',
                xaxis_title='UMAP 1',
                yaxis_title='UMAP 2',
                plot_bgcolor='white',
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(
                    showgrid=False,
                    zeroline=False
                ),
                yaxis=dict(
                    showgrid=False,
                    zeroline=False
                ),
                annotations=[
                    dict(
                        x=0.01,
                        y=0.99,
                        xref="paper",
                        yref="paper",
                        text="Color: pseudotemporal ordering",
                        showarrow=False,
                        font=dict(size=10),
                        bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="gray",
                        borderwidth=1,
                        borderpad=4,
                        align="left"
                    )
                ]
            )
            
            return fig.to_json()
            
        except Exception as e:
            raise Exception(f"Error creating pseudotime plot: {str(e)}")
        
    def run_velocity(self, smoothing=0.8, subsample=100, scale=1.0):
        """Run velocity analysis with custom parameters"""
        try:
            if 'dpt_pseudotime' not in self.adata.obs:
                self.run_paga()

            umap_coords = self.adata.obsm['X_umap']
            cluster_labels = pd.factorize(self.adata.obs['leiden'])[0]

            n_neighbors = 30  
            knn = nn.NearestNeighbors(n_neighbors=n_neighbors)
            knn.fit(umap_coords)
            distances, indices = knn.kneighbors()

            velocity_vectors = np.zeros_like(umap_coords)
            
            for i in range(len(umap_coords)):
                neighbor_idx = indices[i]
                neighbor_dists = distances[i]
                
                weights = np.exp(-neighbor_dists / smoothing)
                weights /= weights.sum()
                
                center = umap_coords[i]
                neighbors = umap_coords[neighbor_idx]
                displacements = neighbors - center
                velocity_vectors[i] = np.average(displacements, weights=weights, axis=0)

            fig = go.Figure()

            unique_clusters, cluster_indices = pd.factorize(cluster_labels)

            # Create a color palette that can handle all unique clusters
            base_palette = px.colors.qualitative.Set3
            cluster_palette = (base_palette * (len(unique_clusters) // len(base_palette) + 1))[:len(unique_clusters)]

            # Map cluster indices to colors
            cluster_colors = [cluster_palette[int(idx)] for idx in cluster_indices]

            fig.add_trace(go.Scatter(
                x=self.adata.obsm['X_umap'][:, 0],
                y=self.adata.obsm['X_umap'][:, 1],
                mode='markers',
                marker=dict(
                    size=8,
                    color=self.adata.obs['dpt_pseudotime'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(
                        title='Pseudotime',
                        title_side='right',
                        thickness=15,
                        len=0.9,
                        x=0.95, 
                        y=0.5,
                        yanchor='middle'
                    ),
                    opacity=0.8
                ),
                text=[
                    f"Cluster: {c} - {ct}<br>Pseudotime: {pt:.2f}" for c, ct, pt in zip(
                        self.adata.obs['leiden'], 
                        self.adata.obs['cell_type'],
                        self.adata.obs['dpt_pseudotime']
                    )
                ],
                hoverinfo='text',
                name='Cells'
            ))

            quiver_scale = scale  
            
            cluster_cell_types = dict(self.adata.obs.groupby('leiden')['cell_type'].first())
            for i, cluster in enumerate(unique_clusters):
                cluster_label = f'Cluster {cluster} - {cluster_cell_types[str(cluster)]}'
                fig.add_trace(go.Scatter(
                    x=[None],
                    y=[None],
                    mode='markers',
                    marker=dict(size=10, color=cluster_palette[i]),
                    name=cluster_label
                ))
            
            # Add velocity arrows
            for i in range(0, len(umap_coords), subsample):
                # Calculate arrow endpoint
                x_end = umap_coords[i, 0] + velocity_vectors[i, 0] * quiver_scale
                y_end = umap_coords[i, 1] + velocity_vectors[i, 1] * quiver_scale
                
                # Only add arrows with significant magnitude
                arrow_length = np.sqrt((x_end - umap_coords[i, 0])**2 + (y_end - umap_coords[i, 1])**2)
                if arrow_length > 0.01:  # Minimum arrow length threshold
                    fig.add_trace(go.Scatter(
                        x=[umap_coords[i, 0], x_end],
                        y=[umap_coords[i, 1], y_end],
                        mode='lines+markers',
                        line=dict(color='rgba(255,0,0,0.5)', width=1),
                        marker=dict(size=[0, 3], color='red'),
                        hoverinfo='none',
                        showlegend=False
                    ))

            fig.update_layout(
                title='Velocity Analysis',
                xaxis_title='UMAP 1',
                yaxis_title='UMAP 2',
                plot_bgcolor='white',
                legend_title='Cell Clusters',
                autosize=True,
                width=None,
                margin=dict(l=20, r=20, t=40, b=20),  
                xaxis=dict(
                    showgrid=False,
                    zeroline=False
                ),
                yaxis=dict(
                    showgrid=False,
                    zeroline=False
                ),
                annotations=[
                    dict(
                        x=0.01,
                        y=0.99,
                        xref="paper",
                        yref="paper",
                        text="Red arrows: predicted cell movement direction",
                        showarrow=False,
                        font=dict(size=10),
                        bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="gray",
                        borderwidth=1,
                        borderpad=4,
                        align="left"
                    )
                ]
            )

            return {
                'velocity': fig.to_json()
            }

        except Exception as e:
            raise Exception(f"Error in velocity analysis: {str(e)}")