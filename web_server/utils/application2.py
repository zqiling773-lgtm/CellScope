import numpy as np
import pandas as pd
import scanpy as sc
import plotly.graph_objects as go
from anndata import AnnData
from sklearn import neighbors as nn
from scipy.spatial.distance import pdist


class TrajectoryAnalysis:
    def __init__(self, embedding_path, cluster_path):
        self.adata = self._load_data(embedding_path, cluster_path)

    def _load_data(self, embedding_path, cluster_path):
        try:
            # Load embeddings
            embeddings = np.load(embedding_path)
            if embeddings.ndim != 2:
                raise ValueError("Embeddings must be 2-dimensional")
                
            # Load clusters
            clusters_df = pd.read_csv(cluster_path)
            if 'leiden' not in clusters_df.columns:
                raise ValueError("Cluster file must contain a 'leiden' column")
            
            adata = AnnData(X=embeddings)
            adata.obs['leiden'] = clusters_df['leiden'].values.astype(str)
            
            # Compute neighbors and UMAP if not already computed
            sc.pp.neighbors(adata, n_neighbors=15, use_rep='X')
            if 'X_umap' not in adata.obsm:
                sc.tl.umap(adata)
            
            return adata
            
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")

    def run_paga(self, n_neighbors=15):
        try:
            # Recompute neighbors with updated parameters
            sc.pp.neighbors(self.adata, n_neighbors=n_neighbors, use_rep='X')
            
            # Run PAGA
            sc.tl.paga(self.adata)
            
            # Ensure PAGA layout is generated
            if 'pos' not in self.adata.uns.get('paga', {}):
                sc.pl.paga(self.adata, layout='fr', show=False)
            
            # Compute pseudotime
            sc.tl.diffmap(self.adata)
            root_cluster = self.adata.obs['leiden'].value_counts().idxmax()
            self.adata.uns['iroot'] = np.flatnonzero(self.adata.obs['leiden'] == root_cluster)[0]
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
        try:
            pos = self.adata.uns['paga']['pos']
            connectivities = self.adata.uns['paga']['connectivities'].toarray()
            
            # Create nodes trace
            node_trace = go.Scatter(
                x=pos[:, 0],
                y=pos[:, 1],
                mode='markers+text',
                marker=dict(
                    size=30,
                    color='lightblue',
                    line=dict(color='black', width=1)
                ),
                text=[f'C{i}' for i in range(len(pos))],
                textposition='middle center',
                name='Clusters'
            )
            
            # Create edges
            edge_traces = []
            for i in range(len(connectivities)):
                for j in range(i + 1, len(connectivities)):
                    if connectivities[i, j] > 0:
                        edge_traces.append(go.Scatter(
                            x=[pos[i, 0], pos[j, 0]],
                            y=[pos[i, 1], pos[j, 1]],
                            mode='lines',
                            line=dict(
                                width=connectivities[i, j] * 5,
                                color='gray'
                            ),
                            showlegend=False
                        ))
            
            fig = go.Figure(data=[*edge_traces, node_trace])
            fig.update_layout(
                title='PAGA Trajectory Graph',
                showlegend=False,
                hovermode='closest',
                plot_bgcolor='white'
            )
            
            return fig.to_json()
            
        except Exception as e:
            raise Exception(f"Error creating PAGA plot: {str(e)}")

    def _create_pseudotime_plot(self):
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
                    colorbar=dict(title='Pseudotime')
                ),
                text=[f'Pseudotime: {pt:.2f}' for pt in self.adata.obs['dpt_pseudotime']],
                name='Cells'
            ))
            
            fig.update_layout(
                title='Pseudotime Analysis',
                xaxis_title='UMAP 1',
                yaxis_title='UMAP 2',
                plot_bgcolor='white'
            )
            
            return fig.to_json()
            
        except Exception as e:
            raise Exception(f"Error creating pseudotime plot: {str(e)}")
        
    def run_velocity(self, smoothing=0.8):
        try:
            # Get UMAP coordinates and cluster labels
            umap_coords = self.adata.obsm['X_umap']
            cluster_labels = pd.factorize(self.adata.obs['leiden'])[0]

            # Compute velocity vectors using local averaging with smoothing
            n_neighbors = 30  # Number of neighbors for velocity estimation
            knn = nn.NearestNeighbors(n_neighbors=n_neighbors)
            knn.fit(umap_coords)
            distances, indices = knn.kneighbors()

            # Initialize velocity vectors
            velocity_vectors = np.zeros_like(umap_coords)
            
            # Compute weighted average displacement for each point
            for i in range(len(umap_coords)):
                # Get neighbors
                neighbor_idx = indices[i]
                neighbor_dists = distances[i]
                
                # Apply smoothing weight
                weights = np.exp(-neighbor_dists / smoothing)
                weights /= weights.sum()
                
                # Compute weighted average displacement
                center = umap_coords[i]
                neighbors = umap_coords[neighbor_idx]
                displacements = neighbors - center
                velocity_vectors[i] = np.average(displacements, weights=weights, axis=0)

            # Create velocity plot
            fig = go.Figure()

            # Add cell points
            fig.add_trace(go.Scatter(
                x=umap_coords[:, 0],
                y=umap_coords[:, 1],
                mode='markers',
                marker=dict(
                    size=8,
                    color=cluster_labels,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title='Cluster')
                ),
                text=[f'Cluster {c}' for c in self.adata.obs['leiden']],
                name='Cells'
            ))

            # Add velocity arrows (subsample for clarity)
            subsample = 100  # Show arrows for every Nth point
            quiver_scale = 1.0  # Adjust arrow size
            
            for i in range(0, len(umap_coords), subsample):
                fig.add_trace(go.Scatter(
                    x=[umap_coords[i, 0], umap_coords[i, 0] + velocity_vectors[i, 0] * quiver_scale],
                    y=[umap_coords[i, 1], umap_coords[i, 1] + velocity_vectors[i, 1] * quiver_scale],
                    mode='lines+markers',
                    line=dict(color='rgba(100,100,100,0.5)', width=1),
                    marker=dict(size=[0, 3]),
                    showlegend=False
                ))

            fig.update_layout(
                title='Velocity Analysis',
                xaxis_title='UMAP 1',
                yaxis_title='UMAP 2',
                plot_bgcolor='white'
            )

            return {
                'velocity': fig.to_json()
            }

        except Exception as e:
            raise Exception(f"Error in velocity analysis: {str(e)}")
