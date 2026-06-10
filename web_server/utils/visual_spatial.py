import base64
import io
import os
import traceback
from matplotlib.colors import LinearSegmentedColormap
import scipy
import squidpy as sq
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
from config.paths import PathConfig

CUSTOM_CLUSTER_COLORS = [
    '#e31a1c',  
    '#1f78b4',  
    '#33a02c', 
    '#ff7f00', 
    '#6a3d9a',  
    '#b15928',  
    '#a6cee3', 
    '#b2df8a', 
    '#fdbf6f', 
    '#cab2d6',
    '#ffff99',  
    '#fb9a99',  
    '#000000',  
    '#377eb8',
    '#4daf4a',  
    '#984ea3',  
    '#ff1493',  
    '#00ced1',  
    '#ffa500',
    '#8b4513'  
]
def create_visualizations(adata, first_proteins):
    plt.rcParams.update({
        'font.sans-serif': ['Arial'],
        'axes.grid': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.2,
        'axes.titlesize': 16,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'font.size': 12
    })
    
    fig, axs = plt.subplots(3, 2, figsize=(16, 24))
    fig.suptitle("Spatial Analysis Overview", fontsize=20, y=0.95)
    
    plt.subplots_adjust(left=0.08, right=0.92, top=0.93, bottom=0.05, 
                       hspace=0.25, wspace=0.2)
    
    individual_plots = {}
    #1.  细胞类型分布
    try:
        if not pd.api.types.is_categorical_dtype(adata.obs["celltype"]):
            adata.obs["celltype"] = adata.obs["celltype"].astype('category')
        
        celltype_categories = adata.obs["celltype"].cat.categories
        n_celltypes = len(celltype_categories)
        
        if n_celltypes > 20:
            celltype_counts = adata.obs["celltype"].value_counts()
            top_celltypes = celltype_counts.head(20).index.tolist()
            
            mask = adata.obs["celltype"].isin(top_celltypes)
            adata_filtered = adata[mask, :].copy()
            adata_filtered.obs["celltype"] = adata_filtered.obs["celltype"].cat.remove_unused_categories()
            
            print(f"Showing top 20 cell types out of {n_celltypes} total")
        else:
            adata_filtered = adata.copy()
        
        filtered_categories = adata_filtered.obs["celltype"].cat.categories
        celltype_colors = CUSTOM_CLUSTER_COLORS[:len(filtered_categories)]
        adata_filtered.uns["celltype_colors"] = celltype_colors
        
        ax = axs[0, 0]
        coords = adata_filtered.obsm['spatial']
        celltypes = adata_filtered.obs['celltype']
        colors = adata_filtered.uns["celltype_colors"]
        
        for i, celltype in enumerate(celltypes.cat.categories):
            mask = celltypes == celltype
            if mask.sum() > 0:
                celltype_coords = coords[mask]
                color = colors[i] if i < len(colors) else '#808080'
                ax.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
                        c=color, s=8, alpha=0.8)
        
        ax.set_title("Cell Type Distribution", fontsize=14, pad=12)
        ax.set_xlabel("Spatial X", fontsize=12)
        ax.set_ylabel("Spatial Y", fontsize=12)
        ax.tick_params(axis='both', labelsize=10)
        ax.set_aspect('equal')
        
        fig_celltype = plt.figure(figsize=(12, 10))
        ax_celltype = fig_celltype.add_subplot(111)
        
        for i, celltype in enumerate(celltypes.cat.categories):
            mask = celltypes == celltype
            if mask.sum() > 0:
                celltype_coords = coords[mask]
                color = colors[i] if i < len(colors) else "#808080"
                cell_count = mask.sum()
                ax_celltype.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
                                c=color, s=15, alpha=0.8, 
                                label=f'{celltype} ({cell_count} cells)')
        
        ax_celltype.set_xlabel("Spatial X", fontsize=12)
        ax_celltype.set_ylabel("Spatial Y", fontsize=12)
        ax_celltype.set_aspect('equal')
        
        legend = ax_celltype.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                                    fontsize=16, frameon=True, fancybox=True, shadow=True)
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_alpha(0.95)
        legend.get_frame().set_edgecolor('white')
        
        plt.tight_layout()
        individual_plots["celltype_distribution"] = fig_to_base64(fig_celltype)
        plt.close(fig_celltype)
        
    except Exception as e:
        print(f"Cell type distribution failed: {str(e)}")
        axs[0, 0].text(0.5, 0.5, "Cell type distribution failed", 
                    ha='center', va='center', transform=axs[0, 0].transAxes)
        axs[0, 0].set_title("Cell Type Distribution", fontsize=14)

    # 2. 邻域富集分析 
    try:
        if 'spatial_connectivities' not in adata.obsp:
            print("Spatial connectivities not found. Running spatial_neighbors...")
            sq.gr.spatial_neighbors(adata, coord_type="generic")
        if not pd.api.types.is_categorical_dtype(adata.obs["celltype"]):
            adata.obs["celltype"] = adata.obs["celltype"].astype("category")
            
        if "celltype_colors" not in adata.uns:
            cell_categories = adata.obs["celltype"].cat.categories
            cell_colors = plt.cm.tab20(np.linspace(0, 1, len(cell_categories)))
            adata.uns["celltype_colors"] = [mcolors.to_rgb(color) for color in cell_colors]
            
        sq.gr.nhood_enrichment(adata, cluster_key="celltype")
        
        ax = axs[1, 0]
        sq.pl.nhood_enrichment(adata, cluster_key="celltype", title="", ax=ax)
        ax.set_title("Neighborhood Enrichment", fontsize=14, pad=12)
        ax.tick_params(axis='both', which='major', labelsize=10)
        
        for text in ax.texts:
            if hasattr(text, 'set_fontsize'):
                text.set_fontsize(7)
        
        fig_enrich = plt.figure(figsize=(10, 8))
        ax_enrich = fig_enrich.add_subplot(111)
        sq.pl.nhood_enrichment(adata, cluster_key="celltype", title="", ax=ax_enrich)
        ax_enrich.tick_params(axis='both', which='major', labelsize=10)
        
        for text in ax_enrich.texts:
            if hasattr(text, 'set_fontsize'):
                text.set_fontsize(10)
                
        plt.tight_layout()
        individual_plots["neighborhood_enrichment"] = fig_to_base64(fig_enrich)
        plt.close(fig_enrich)
        
    except Exception as e:
        print(f"Neighborhood enrichment failed: {str(e)}")
        axs[1, 0].text(0.5, 0.5, "Neighborhood enrichment failed", 
                       ha='center', va='center', transform=axs[1, 0].transAxes)
        axs[1, 0].set_title("Neighborhood Enrichment", fontsize=14)

    # 3. 空间自相关分析
    try:
        if 'spatial_connectivities' not in adata.obsp:
            print("Spatial connectivities not found. Running spatial_neighbors...")
            sq.gr.spatial_neighbors(adata, coord_type="generic")

        sq.gr.spatial_autocorr(adata, mode="moran", n_perms=100)
        if "moranI" in adata.uns:
            df = adata.uns["moranI"].sort_values("I", ascending=False).head(10)
            
            # 主图
            ax = axs[2, 0]
            bars = ax.barh(range(len(df)), df["I"].values, color='steelblue', alpha=0.8)
            ax.set_yticks(range(len(df)))
            ax.set_yticklabels(df.index, fontsize=10)
            ax.set_xlabel("Moran's I Score", fontsize=12)
            ax.set_title("Gene Spatial Autocorrelation", fontsize=14, pad=12)
            ax.tick_params(axis='x', labelsize=10)
            
            # 单独图表
            fig_autocorr = plt.figure(figsize=(12, 10))
            ax_autocorr = fig_autocorr.add_subplot(111)
            bars = ax_autocorr.barh(range(len(df)), df["I"].values, color='steelblue', alpha=0.8)
            ax_autocorr.set_yticks(range(len(df)))
            ax_autocorr.set_yticklabels(df.index, fontsize=12)
            ax_autocorr.set_xlabel("Moran's I Score", fontsize=14)
            ax_autocorr.grid(axis='x', alpha=0.3)
            
            plt.tight_layout()
            individual_plots["gene_spatial_autocorr"] = fig_to_base64(fig_autocorr)
            plt.close(fig_autocorr)
            
    except Exception as e:
        print(f"Spatial autocorrelation failed: {str(e)}")
        axs[2, 0].text(0.5, 0.5, "Spatial autocorrelation failed", 
                       ha='center', va='center', transform=axs[2, 0].transAxes)
        axs[2, 0].set_title("Gene Spatial Autocorrelation", fontsize=14)

    # 4. 细胞类型互作分析 
    try:
        sq.gr.co_occurrence(adata, cluster_key="celltype")
        
        if 'co_occurrence' in adata.uns:
            co_occurrence_key = f"{adata.uns['co_occurrence']['params']['cluster_key']}_co_occurrence"
            
            if co_occurrence_key in adata.uns:
                co_data = adata.uns[co_occurrence_key]
                
                # 主图 
                ax = axs[1, 1]
                im = ax.imshow(co_data["occ"], cmap="viridis", aspect='auto')
                ax.set_xticks(np.arange(len(co_data["group"])))
                ax.set_yticks(np.arange(len(co_data["group"])))
                ax.set_xticklabels(co_data["group"], fontsize=7, rotation=45)
                ax.set_yticklabels(co_data["group"], fontsize=7)
                ax.set_title("Cell Type Spatial Proximity", fontsize=14, pad=10)
                
                # 单独图表
                fig_co = plt.figure(figsize=(12, 10))
                ax_co = fig_co.add_subplot(111)
                im_co = ax_co.imshow(co_data["occ"], cmap="viridis")
                ax_co.set_xticks(np.arange(len(co_data["group"])))
                ax_co.set_yticks(np.arange(len(co_data["group"])))
                ax_co.set_xticklabels(co_data["group"], fontsize=12, rotation=45)
                ax_co.set_yticklabels(co_data["group"], fontsize=12)
                
                cbar_co = plt.colorbar(im_co, ax=ax_co, shrink=0.8)
                cbar_co.ax.tick_params(labelsize=10)
                
                plt.tight_layout()
                individual_plots["co_occurrence"] = fig_to_base64(fig_co)
                plt.close(fig_co)
            else:
                raise KeyError("Co-occurrence results not found")
        else:
            # 备用可视化 - 创建距离矩阵
            cell_types = adata.obs["celltype"].cat.categories
            cell_centers = {}
            for cell_type in cell_types:
                mask = adata.obs["celltype"] == cell_type
                if mask.sum() > 0:
                    coords = adata.obsm["spatial"][mask]
                    center_x = coords[:, 0].mean()
                    center_y = coords[:, 1].mean()
                    cell_centers[cell_type] = (center_x, center_y)
            
            n_types = len(cell_types)
            distance_matrix = np.zeros((n_types, n_types))
            for i, type1 in enumerate(cell_types):
                for j, type2 in enumerate(cell_types):
                    if type1 in cell_centers and type2 in cell_centers:
                        x1, y1 = cell_centers[type1]
                        x2, y2 = cell_centers[type2]
                        dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                        distance_matrix[i, j] = dist
            
            if np.max(distance_matrix) > 0:
                interaction_matrix = 1 - (distance_matrix / np.max(distance_matrix))
            else:
                interaction_matrix = np.zeros_like(distance_matrix)
            
            # 主图
            ax = axs[1, 1]
            im = ax.imshow(interaction_matrix, cmap="viridis")
            ax.set_xticks(np.arange(len(cell_types)))
            ax.set_yticks(np.arange(len(cell_types)))
            ax.set_xticklabels(cell_types, fontsize=7, rotation=45)
            ax.set_yticklabels(cell_types, fontsize=7)
            ax.set_title("Cell Type Spatial Proximity", fontsize=14, pad=10)
            
            # 单独图表
            fig_co = plt.figure(figsize=(12, 10))
            ax_co = fig_co.add_subplot(111)
            im_co = ax_co.imshow(interaction_matrix, cmap="viridis")
            ax_co.set_xticks(np.arange(len(cell_types)))
            ax_co.set_yticks(np.arange(len(cell_types)))
            ax_co.set_xticklabels(cell_types, fontsize=12, rotation=45)
            ax_co.set_yticklabels(cell_types, fontsize=12)
            plt.colorbar(im_co, ax=ax_co)
            
            plt.tight_layout()
            individual_plots["co_occurrence"] = fig_to_base64(fig_co)
            plt.close(fig_co)
            
    except Exception as e:
        print(f"Co-occurrence analysis failed: {str(e)}")
        axs[1, 1].text(0.5, 0.5, "Co-occurrence analysis failed", 
                       ha='center', va='center', transform=axs[1, 1].transAxes)
        axs[1, 1].set_title("Cell Type Spatial Proximity", fontsize=14)

    #  5
    # try:
    #     if len(first_proteins) > 0:
    #         protein = first_proteins[0]
            
    #         protein_idx = adata.var_names.get_loc(protein)
    #         if scipy.sparse.issparse(adata.X):
    #             expression = adata.X[:, protein_idx].toarray().flatten()
    #         else:
    #             expression = adata.X[:, protein_idx]
            
    #         coords = adata.obsm['spatial']
            
    #         ax = axs[0, 1]
            
    #         if 'celltype' in adata.obs:
    #             celltypes = adata.obs['celltype']
    #             if not pd.api.types.is_categorical_dtype(celltypes):
    #                 celltypes = celltypes.astype('category')
                
    #             if 'celltype_colors' in adata.uns:
    #                 celltype_colors = adata.uns['celltype_colors']
    #             else:
    #                 celltype_colors = plt.cm.tab20(np.linspace(0, 1, len(celltypes.cat.categories)))
                
    #             scatter = ax.scatter(coords[:, 0], coords[:, 1], c=expression, 
    #                             cmap='viridis', s=8, alpha=0.7)
                
    #             for i, celltype in enumerate(celltypes.cat.categories):
    #                 mask = celltypes == celltype
    #                 if mask.sum() > 0:
    #                     celltype_coords = coords[mask]
    #                     color = celltype_colors[i] if i < len(celltype_colors) else '#808080'
    #                     ax.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
    #                             facecolors='none', edgecolors=color, 
    #                             s=10, linewidths=0.8, alpha=0.8)
    #         else:
    #             scatter = ax.scatter(coords[:, 0], coords[:, 1], c=expression, 
    #                             cmap='viridis', s=8, alpha=0.8)
            
    #         ax.set_title("Gene Expression Pattern", fontsize=14, pad=12)
    #         ax.set_xlabel("Spatial X", fontsize=12)
    #         ax.set_ylabel("Spatial Y", fontsize=12)
    #         ax.tick_params(axis='both', labelsize=7)
    #         ax.set_aspect('equal')
            
    #         # 单独图表
    #         fig_expr = plt.figure(figsize=(10, 8))
    #         ax_expr = fig_expr.add_subplot(111)
            
    #         if 'celltype' in adata.obs:
    #             scatter_expr = ax_expr.scatter(coords[:, 0], coords[:, 1], c=expression, 
    #                                         cmap='viridis', s=15, alpha=0.7)
                
    #             for i, celltype in enumerate(celltypes.cat.categories):
    #                 mask = celltypes == celltype
    #                 if mask.sum() > 0:
    #                     celltype_coords = coords[mask]
    #                     color = celltype_colors[i] if i < len(celltype_colors) else '#808080'
    #                     ax_expr.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
    #                                 facecolors='none', edgecolors=color, 
    #                                 s=17, linewidths=1.0, alpha=0.8)
                
    #             plt.colorbar(scatter_expr, ax=ax_expr, shrink=0.8, label='Expression Level')
    #         else:
    #             scatter_expr = ax_expr.scatter(coords[:, 0], coords[:, 1], c=expression, 
    #                                         cmap='viridis', s=15, alpha=0.8)
    #             plt.colorbar(scatter_expr, ax=ax_expr, shrink=0.8, label='Expression Level')
            
    #         ax_expr.set_xlabel("Spatial X", fontsize=12)
    #         ax_expr.set_ylabel("Spatial Y", fontsize=12)
    #         ax_expr.set_aspect('equal')
    #         ax_expr.tick_params(axis='both', labelsize=10)
            
    #         plt.tight_layout()
    #         individual_plots["gene_expression"] = fig_to_base64(fig_expr)
    #         plt.close(fig_expr)
            
    # except Exception as e:
    #     print(f"Gene expression visualization failed: {str(e)}")
    #     axs[0, 1].text(0.5, 0.5, "Gene expression failed", 
    #                 ha='center', va='center', transform=axs[0, 1].transAxes)
    #     axs[0, 1].set_title("Gene Expression Pattern", fontsize=14)
    
    try:
        if len(first_proteins) > 0:
            protein = first_proteins[0]
            
            protein_idx = adata.var_names.get_loc(protein)
            if scipy.sparse.issparse(adata.X):
                expression = adata.X[:, protein_idx].toarray().flatten()
            else:
                expression = adata.X[:, protein_idx]
            
            coords = adata.obsm['spatial']
            
            # 主图 - 只显示纯蛋白质表达分布
            ax = axs[0, 1]
            scatter = ax.scatter(coords[:, 0], coords[:, 1], c=expression, 
                                cmap='viridis', s=8, alpha=0.8)
            
            ax.set_title("Gene Expression Pattern", fontsize=14, pad=12)
            ax.set_xlabel("Spatial X", fontsize=12)
            ax.set_ylabel("Spatial Y", fontsize=12)
            ax.tick_params(axis='both', labelsize=7)
            ax.set_aspect('equal')
            
            # 单独图表 - 也只显示纯蛋白质表达分布
            fig_expr = plt.figure(figsize=(10, 8))
            ax_expr = fig_expr.add_subplot(111)
            
            scatter_expr = ax_expr.scatter(coords[:, 0], coords[:, 1], c=expression, 
                                        cmap='viridis', s=15, alpha=0.8)
            
            plt.colorbar(scatter_expr, ax=ax_expr, shrink=0.8, label='Expression Level')

            ax_expr.set_title(protein)
            ax_expr.set_xlabel("Spatial X", fontsize=12)
            ax_expr.set_ylabel("Spatial Y", fontsize=12)
            ax_expr.set_aspect('equal')
            ax_expr.tick_params(axis='both', labelsize=10)
            
            plt.tight_layout()
            individual_plots["gene_expression"] = fig_to_base64(fig_expr)
            plt.close(fig_expr)
            
    except Exception as e:
        print(f"Gene expression visualization failed: {str(e)}")
        axs[0, 1].text(0.5, 0.5, "Gene expression failed", 
                    ha='center', va='center', transform=axs[0, 1].transAxes)
        axs[0, 1].set_title("Gene Expression Pattern", fontsize=14)


    # 6. Ripley's L Function分析
    try:
        valid_cell_types = adata.obs["celltype"].value_counts()[adata.obs["celltype"].value_counts() >= 10].index
        
        if len(valid_cell_types) >= 2:
            adata_ripley = adata[adata.obs["celltype"].isin(valid_cell_types)].copy()
            adata_ripley.obs["celltype"] = adata_ripley.obs["celltype"].cat.remove_unused_categories()
            
            coords = adata_ripley.obsm["spatial"]
            max_dimension = max(coords[:, 0].max() - coords[:, 0].min(), 
                              coords[:, 1].max() - coords[:, 1].min())
            max_dist = min(max_dimension * 0.3, 150)
            
            sq.gr.ripley(adata_ripley, cluster_key="celltype", mode="L",
                        max_dist=max_dist, n_simulations=20)
            
            # 主图
            ax = axs[2, 1]
            try:
                sq.pl.ripley(adata_ripley, cluster_key="celltype", mode="L", ax=ax)
                ax.set_title("Ripley's L Function", fontsize=14, pad=12)
                ax.tick_params(axis='both', labelsize=7)
                ax.legend(fontsize=6, loc='upper left')
            except Exception:
                ax.text(0.5, 0.5, f"Ripley Analysis\n({len(valid_cell_types)} cell types)", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=10)
            
            # 单独图表
            fig_ripley = plt.figure(figsize=(14, 10))
            ax_ripley = fig_ripley.add_subplot(111)
            
            try:
                sq.pl.ripley(adata_ripley, cluster_key="celltype", mode="L", ax=ax_ripley)
                ax_ripley.set_xlabel("Distance (μm)", fontsize=14)
                ax_ripley.set_ylabel("L(r)", fontsize=14)
                ax_ripley.set_title("")
                ax_ripley.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
                ax_ripley.grid(True, alpha=0.3)
                ax_ripley.tick_params(axis='both', labelsize=12)
            except Exception:
                cell_counts = adata_ripley.obs["celltype"].value_counts()
                colors = plt.cm.tab10(np.linspace(0, 1, len(cell_counts)))
                bars = ax_ripley.bar(range(len(cell_counts)), cell_counts.values, 
                                   color=colors[:len(cell_counts)], alpha=0.8)
                ax_ripley.set_xticks(range(len(cell_counts)))
                ax_ripley.set_xticklabels(cell_counts.index, rotation=45, ha='right')
                ax_ripley.set_ylabel("Number of Cells", fontsize=14)
                
            plt.tight_layout()
            individual_plots["ripley_analysis"] = fig_to_base64(fig_ripley)
            plt.close(fig_ripley)
        else:
            raise ValueError("Insufficient cell types for Ripley analysis")
            
    except Exception as e:
        print(f"Ripley's L Function analysis failed: {str(e)}")
        axs[2, 1].text(0.5, 0.5, "Ripley analysis failed", 
                       ha='center', va='center', transform=axs[2, 1].transAxes)
        axs[2, 1].set_title("Ripley's L Function", fontsize=12)

    try:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        full_image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    except Exception as e:
        print(f"Error saving full image: {str(e)}")
        fig_error = plt.figure(figsize=(15, 10))
        plt.text(0.5, 0.5, f"Error creating overview: {str(e)}", 
                ha='center', va='center', transform=fig_error.transFigure)
        plt.axis('off')
        
        buf = io.BytesIO()
        fig_error.savefig(buf, format='png')
        plt.close(fig_error)
        buf.seek(0)
        full_image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    
    return {
        "full_image": full_image_base64,
        "individual_plots": individual_plots,
        "adata": adata
    }

def fig_to_base64(fig):
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception as e:
        print(f"Error in fig_to_base64: {str(e)}")
        traceback.print_exc()
        return None

def save_results(result_id, results):
    try:
        result_dir = os.path.join(PathConfig.get_path('result_spatial'), result_id)
        os.makedirs(result_dir, exist_ok=True) 

        if "adata" in results:
            adata_light = results["adata"].copy()
            
            if 'spatial' not in adata_light.obsm:
                print("警告: 缺少obsm['spatial']")
            
            if 'spatial' in adata_light.uns:
                print("uns['spatial']结构存在")
            else:
                print("警告: 缺少uns['spatial']")
                
            h5ad_path = os.path.join(result_dir, f"{result_id}.h5ad")
            adata_light.write_h5ad(h5ad_path)
            
            results_path = os.path.join(result_dir, f"{result_id}.npz")
            adata_light.write(results_path, compression="gzip")

        for plot_type, plot_data in results.get("individual_plots", {}).items():
            if plot_data:
                plot_path = os.path.join(result_dir, f"{plot_type}.png") 
                with open(plot_path, "wb") as f:
                    f.write(base64.b64decode(plot_data))

        if "full_image" in results:
            full_image_path = os.path.join(result_dir, f"full.png")  
            with open(full_image_path, "wb") as f:
                f.write(base64.b64decode(results["full_image"]))
            print(f"Saved full image: {full_image_path}")
            
            save_as_pdf(results, result_dir, result_id)
    except Exception as e:
        print(f"Error in save_results: {str(e)}")
        traceback.print_exc()
def save_as_pdf(results, result_dir, result_id):
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt
        from PIL import Image
        import io
        
        pdf_path = os.path.join(result_dir, f"{result_id}.pdf")
        
        # 方法1: 使用matplotlib的PdfPages
        with PdfPages(pdf_path) as pdf:
            if "full_image" in results:
                try:
                    img_data = base64.b64decode(results["full_image"])
                    img = Image.open(io.BytesIO(img_data))
                    fig = plt.figure(figsize=(11.69, 8.27))  
                    plt.imshow(img)
                    plt.axis('off')
                    pdf.savefig(fig)
                    plt.close(fig)
                except Exception as e:
                    print(f"Error adding overview image to PDF: {str(e)}")
            
            for plot_type, plot_data in results.get("individual_plots", {}).items():
                try:
                    if plot_data:
                        img_data = base64.b64decode(plot_data)
                        img = Image.open(io.BytesIO(img_data))
                        fig = plt.figure(figsize=(11.69, 8.27)) 
                        plt.imshow(img)
                        plt.axis('off')
                        plt.title(f"{plot_type.replace('_', ' ').title()}", fontsize=16)
                        pdf.savefig(fig)
                        plt.close(fig)
                except Exception as e:
                    print(f"Error adding {plot_type} to PDF: {str(e)}")
        
        print(f"Saved PDF report: {pdf_path}")
        return pdf_path
        
    except Exception as e:
        print(f"Error saving PDF: {str(e)}")
        traceback.print_exc()
        return None
