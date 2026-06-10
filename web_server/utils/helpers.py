import os
import csv
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from flask import Flask
import scipy
from utils.visual_spatial import CUSTOM_CLUSTER_COLORS, create_visualizations, save_results
from utils.send_email import sendResultEmail,senderrorEmail
from utils.process_method_stage2 import process_method, process_csv
import pandas as pd
import numpy as np
import scanpy as sc
import squidpy as sq
import matplotlib.pyplot as plt
import base64
import io
from config.paths import PathConfig
# from sklearn.neighbors import NearestNeighbors
# import matplotlib.colors as mcolors  
ALLOWED_EXTENSIONS = PathConfig.ALLOWED_EXTENSIONS
def read_task_status(uuid):
    with task_status_lock:
        with open(PathConfig.get_path('status_file'), 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['uuid'] == uuid:
                    return row
        return None  
def update_task_status(uuid, status, results=None):
    rows = []
    updated = False
    with task_status_lock:
        with open(PathConfig.get_path('status_file'), 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['uuid'] == uuid:
                    row['status'] = status
                    row['results'] = results if results else ''
                    updated = True
                rows.append(row)
        
        if not updated:
            rows.append({'uuid': uuid, 'status': status, 'results': results if results else ''})
        
        with open(PathConfig.get_path('status_file'), 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['uuid', 'status', 'results']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
def save_dict_to_csv(data, filePath):

    import csv
    with open(filePath, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if os.stat(filePath).st_size == 0:
            writer.writeheader()
        else:
            pass   
        writer.writerow(data)
        print('save_dict_to_csv')
        return True
    
###generate
def process_data(uuid, hand, method):
    task_info = {}
    with open(PathConfig.get_path('test_csv_file'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['uuid'] == uuid:
                task_info = row
                break
    if not task_info:
        log_task_message(uuid, f"Task info not found for UUID: {uuid}", "ERROR")
        raise ValueError(f"没有找到与 uuid {uuid} 对应的任务信息")
        print("error task_info")

    intial_file_path = os.path.join(PathConfig.get_path('upload'), task_info['fileName'])
    log_task_message(uuid, f"Starting analysis task - File: {task_info['fileName']}, Method: {method}, Hand: {hand}")
    print("Initial file path:", intial_file_path)
    user_email = task_info.get('userEmail', '').strip()
    has_email = bool(user_email)
    log_task_message(uuid, f"Task configuration - Has email: {has_email}, Email: {'***' if user_email else 'None'}")
    print(f"Task {uuid} - Has email: {has_email}, Email: {user_email}")
    try:
        log_task_message(uuid, "Task status updated to 'processing'")
        update_task_status(uuid, 'processing')
        
        log_task_message(uuid, "Starting CSV processing and feature extraction")
        batch_label,features = process_csv(uuid,hand,intial_file_path)
        if batch_label is None or features is None:
            log_task_message(uuid, "CSV processing failed - returned None values", "ERROR")
            raise ValueError("处理步骤1失败，返回值为空或无效")
        log_task_message(uuid, "CSV processing completed successfully")

        log_task_message(uuid, f"Starting method processing with method: {method}")
        final_result_path = process_method(method, uuid, batch_label,features)
        log_task_message(uuid, f"Method processing completed - Result path: {final_result_path}")
        print("Final result path:", final_result_path)
        update_task_status(uuid, 'completed', final_result_path)
        log_task_message(uuid, "Task status updated to 'completed'")
        # sendResultEmail({
        #     'message': '处理成功，邮件已发送。',
        #     'status': 'success',
        #     'taskUUid': uuid,
        #     'npy_file_path': final_result_path
        # })
        try:
            log_task_message(uuid, "Attempting to send result email")
            sendResultEmail({
                'message': '处理成功，邮件已发送。' if has_email else '处理成功。',
                'status': 'success',
                'taskUUid': uuid,
                'npy_file_path': final_result_path
            })
            if has_email:
                log_task_message(uuid, "Success email sent successfully")
                print(f"Success email sent for task {uuid}")
            else:
                log_task_message(uuid, "Task completed successfully, no email configured")
                print(f"Task {uuid} completed successfully, no email to send")
        except Exception as email_error:
            log_task_message(uuid, f"Failed to send success email: {str(email_error)}", "WARNING")
            print(f"Warning: Failed to send success email for task {uuid}: {str(email_error)}")
            # 不因为邮件发送失败而影响整个处理流程

    except Exception as e:
        log_task_message(uuid, f"Task processing failed: {str(e)}", "ERROR")
        print("An error occurred in process_data:", str(e))
        update_task_status(uuid, 'error', str(e))
        # 尝试发送错误邮件（如果有邮箱的话）
        try:
            log_task_message(uuid, "Attempting to send error email")
            senderrorEmail({
                'message': '处理失败' + (', 错误邮件已发送。' if has_email else '。'),
                'status': 'error',
                'taskUUid': uuid,
            })
            if has_email:
                log_task_message(uuid, "Error email sent successfully")
                print(f"Error email sent for task {uuid}")
            else:
                log_task_message(uuid, "Task failed, no email configured")
                print(f"Task {uuid} failed, no email to send")
        except Exception as email_error:
            log_task_message(uuid, f"Failed to send error email: {str(email_error)}", "WARNING")
            print(f"Warning: Failed to send error email for task {uuid}: {str(email_error)}")

##spatial
task_status = {}
task_status_lock = threading.Lock()
def update_task_status_spatial(task_id, status_dict):
    global task_status
    with task_status_lock:
        if task_id in task_status:
            task_status[task_id].update(status_dict)
        else:
            task_status[task_id] = status_dict
    
    print(f"Updated status for task {task_id}: {task_status[task_id]}")

def get_task_status_spatial(task_id):
    global task_status
    with task_status_lock:
        if task_id in task_status:
            import copy
            return copy.deepcopy(task_status[task_id])
        return None
    
def process_spatial_data(filename):
    try:
        spatial_file = os.path.join(PathConfig.get_path('spatial_upload'), filename)
        spatial_data = pd.read_csv(spatial_file)
        
        cell_id_col = spatial_data.columns[0]  
        x_col = spatial_data.columns[1]       
        y_col = spatial_data.columns[2]       
        celltype_col = spatial_data.columns[-1]  
        protein_cols = spatial_data.columns[3:-1]  
        
        adata = sc.AnnData(X=spatial_data[protein_cols].values)
        adata.obs[cell_id_col] = spatial_data[cell_id_col].values
        adata.obs["celltype"] = spatial_data[celltype_col].values
        adata.obsm["spatial"] = spatial_data[[x_col, y_col]].values
        
        adata.var_names = protein_cols
        
        adata.obs["celltype"] = adata.obs["celltype"].astype("category")
        cell_categories = adata.obs["celltype"].cat.categories
        
        n_celltypes = len(cell_categories)
        if n_celltypes <= 20:
            cell_colors = CUSTOM_CLUSTER_COLORS[:n_celltypes]
        else:
            color_cycle = CUSTOM_CLUSTER_COLORS * ((n_celltypes // 20) + 1)
            cell_colors = color_cycle[:n_celltypes]
        
        adata.uns["celltype_colors"] = cell_colors
        
        adata.layers["raw"] = adata.X.copy()
        adata.X = np.arcsinh(adata.X / 5)  
        
        adata.uns["spatial"] = {}
        spatial_key = "spatial"
        adata.uns["spatial"][spatial_key] = {}
        
        x_min, x_max = spatial_data[x_col].min(), spatial_data[x_col].max()
        y_min, y_max = spatial_data[y_col].min(), spatial_data[y_col].max()
        width = int(x_max - x_min) + 20
        height = int(y_max - y_min) + 20
        blank_img = np.ones((height, width, 3), dtype=np.uint8) * 255
        adata.uns["spatial"][spatial_key]["images"] = {"hires": blank_img}
        adata.uns["spatial"][spatial_key]["scalefactors"] = {
            "spot_diameter_fullres": 1.0,
            "tissue_hires_scalef": 1.0,
            "tissue_lowres_scalef": 1.0
        }
        
        first_proteins = spatial_data.columns[3:-1]  
        results = create_visualizations(adata,first_proteins)
        
        return results
        
    except Exception as e:
        raise Exception(f"处理数据时出错: {str(e)}")
    
def process_data_async(task_id, file_path):
    try:
        log_task_message(task_id, f"Starting spatial analysis - File: {os.path.basename(file_path)}")
        update_task_status_spatial(task_id, {
            "status": "processing",
            "progress": 10,
            "message": "Loading data file..."
        })
        log_task_message(task_id, "Status updated: Loading data file")
        
        time.sleep(1) 
        update_task_status_spatial(task_id, {
            "progress": 30,
            "message": "Running spatial analysis..."
        })
        log_task_message(task_id, "Status updated: Running spatial analysis")
        filename = os.path.basename(file_path)
        
        current_status = get_task_status_spatial(task_id)
        if current_status is None or current_status.get("status") != "processing":
            log_task_message(task_id, "Task was cancelled or failed before analysis started", "WARNING")
            print(f"Task {task_id} was cancelled or failed before analysis started")
            return
            
        try:
            log_task_message(task_id, "Starting spatial data processing")
            results = process_spatial_data(filename)
            log_task_message(task_id, "Spatial data processing completed successfully")
            
            update_task_status_spatial(task_id, {
                "progress": 80,
                "message": "Generating visualizations..."
            })
            
            result_id = str(uuid.uuid4())
            save_results(result_id, results)
            log_task_message(task_id, f"Results saved successfully - Result ID: {result_id}")
            update_task_status_spatial(task_id, {
                "status": "completed",
                "progress": 100,
                "message": "Analysis complete",
                "uuid": result_id,
                "image": results["full_image"]
            })
            log_task_message(task_id, "Task completed successfully")
            print(f"Task {task_id} completed successfully. Final status: {get_task_status_spatial(task_id)}")
            
        except Exception as process_error:
            error_info = traceback.format_exc()
            log_task_message(task_id, f"Error during processing: {str(process_error)}", "ERROR")
            log_task_message(task_id, f"Detailed error: {error_info}", "ERROR")
            print(f"Error during spatial processing: {str(process_error)}\n{error_info}")
            
            update_task_status_spatial(task_id, {
                "status": "failed",
                "progress": 0,
                "message": f"Processing error: {str(process_error)}"
            })
            
    except Exception as e:
        error_info = traceback.format_exc()            
        log_task_message(task_id, f"Error in main processing flow: {str(e)}", "ERROR")
        log_task_message(task_id, f"Detailed error: {error_info}", "ERROR")
        print(f"Processing error in main try block: {str(e)}\n{error_info}")
        update_task_status_spatial(task_id, {
            "status": "failed",
            "progress": 0,
            "message": f"Processing error: {str(e)}"
        })
##csv
def validate_csv_format(file_path):
    """验证上传的CSV格式是否符合要求"""
    try:
        data = pd.read_csv(file_path)
        
        required_cols = ['id', 'X', 'Y']
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"CSV文件缺少必需列: {col}")
        
        if 'celltype' not in data.columns:
            if data.columns[-1] != 'celltype':
                raise ValueError("CSV文件必须包含celltype列，通常是最后一列")
        
        for col in ['X', 'Y']:
            non_numeric = data[col].apply(lambda x: not (pd.isna(x) or isinstance(x, (int, float)) or (isinstance(x, str) and x.replace('.', '', 1).isdigit())))
            if non_numeric.any():
                raise ValueError(f"{col}列必须包含数值或NA")
        
        protein_cols = data.columns[3:-1]  
        for col in protein_cols:
            non_numeric = data[col].apply(lambda x: not (pd.isna(x) or isinstance(x, (int, float)) or (isinstance(x, str) and x.replace('.', '', 1).isdigit())))
            if non_numeric.any():
                raise ValueError(f"蛋白质列 {col} 必须包含数值或NA")
        
        return True
    
    except Exception as e:
        raise ValueError(f"CSV格式验证失败: {str(e)}")
    
def create_pdf_from_png_files(uuid, result_dir):
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt
        from PIL import Image
        import os
        
        pdf_path = os.path.join(result_dir, f"{uuid}.pdf")
        
        plot_types = [
            {"key": "full", "title": "Spatial Analysis Overview"},
            {"key": "celltype_distribution", "title": "Cell Type Distribution"},  
            {"key": "neighborhood_enrichment", "title": "Neighborhood Enrichment"},
            {"key": "gene_spatial_autocorr", "title": "Gene Spatial Autocorrelation"},
            {"key": "co_occurrence", "title": "Cell Type Spatial Proximity"},
            {"key": "gene_expression", "title": "Gene Expression Pattern"},
            {"key": "ripley_analysis", "title": "Ripley's L Function Analysis"} 
        ]
        
        with PdfPages(pdf_path) as pdf:
            for plot_info in plot_types:
                png_path = os.path.join(result_dir, f"{plot_info['key']}.png")
                
                if os.path.exists(png_path):
                    try:
                        img = Image.open(png_path)
                        fig = plt.figure(figsize=(11.69, 8.27))
                        plt.imshow(img)
                        plt.axis('off')
                        plt.title(plot_info['title'], fontsize=16)
                        pdf.savefig(fig)
                        plt.close(fig)
                        print(f"Added {plot_info['key']} to PDF")
                    except Exception as e:
                        print(f"Error adding {plot_info['key']} to PDF: {str(e)}")
                else:
                    print(f"PNG file not found: {png_path}")
        
        print(f"Created PDF report: {pdf_path}")
        return pdf_path
        
    except Exception as e:
        print(f"Error creating PDF: {str(e)}")
        traceback.print_exc()
        return None

# def visualize_single_protein_with_clusters(adata, protein_name, show_clusters=True, cluster_alpha=0.3):
#     try:
#         plt.rcParams['font.sans-serif'] = ['Arial']
#         plt.rcParams['axes.grid'] = False
        
#         if protein_name not in adata.var_names:
#             raise ValueError(f"Protein {protein_name} not found in dataset")
#         if 'spatial' not in adata.obsm:
#             raise ValueError("Missing spatial coordinates in obsm['spatial']")
        
#         coords = adata.obsm['spatial']
#         if isinstance(protein_name, str) and protein_name in adata.var_names:
#             protein_idx = adata.var_names.get_loc(protein_name)
#             if scipy.sparse.issparse(adata.X):
#                 expression = adata.X[:, protein_idx].toarray().flatten()
#             else:
#                 expression = adata.X[:, protein_idx]
#         else:
#             expression = adata.obs[protein_name].values
        
#         POINT_SIZE = 18
#         POINT_ALPHA = 0.8
        
#         if show_clusters:
#             fig = plt.figure(figsize=(24, 12))
            
#             subplot_width = 0.35
#             subplot_height = 0.7
#             subplot_bottom = 0.15
#             colorbar_width = 0.02
#             gap = 0.08
            
#             ax_main = fig.add_axes([0.05, subplot_bottom, subplot_width, subplot_height])
#             ax_ref = fig.add_axes([0.05 + subplot_width + gap, subplot_bottom, subplot_width, subplot_height])
            
#             cax_main = fig.add_axes([0.05 + subplot_width + 0.01, subplot_bottom, colorbar_width, subplot_height])
            
#         else:
#             fig, ax_main = plt.subplots(1, 1, figsize=(12, 10))
        
#         if 'celltype' in adata.obs:
#             celltypes = adata.obs['celltype']
            
#             if not pd.api.types.is_categorical_dtype(celltypes):
#                 celltypes = celltypes.astype('category')
            
#             if 'celltype_colors' in adata.uns:
#                 celltype_colors = adata.uns['celltype_colors']
#             else:
#                 celltype_colors = plt.cm.tab20(np.linspace(0, 1, len(celltypes.cat.categories)))
            
#             scatter_main = ax_main.scatter(coords[:, 0], coords[:, 1], c=expression, 
#                                          cmap='viridis', s=POINT_SIZE, alpha=0.7)
            
#             if show_clusters:
#                 for i, celltype in enumerate(celltypes.cat.categories):
#                     mask = celltypes == celltype
#                     if mask.sum() > 0:
#                         celltype_coords = coords[mask]
#                         color = celltype_colors[i] if i < len(celltype_colors) else '#808080'
#                         ax_main.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
#                                       facecolors='none', edgecolors=color, 
#                                       s=POINT_SIZE + 2, linewidths=1.2, alpha=0.8)
                
#                 ax_main.set_title(f'{protein_name} Expression', 
#                                 fontsize=16, fontweight='bold')
                
#                 for i, celltype in enumerate(celltypes.cat.categories):
#                     mask = celltypes == celltype
#                     if mask.sum() > 0:
#                         celltype_coords = coords[mask]
#                         color = celltype_colors[i] if i < len(celltype_colors) else '#808080'
#                         ax_ref.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
#                                      c=color, s=POINT_SIZE, alpha=POINT_ALPHA,
#                                      label=f'{celltype} ({mask.sum()} cells)')
                
#                 ax_ref.set_title('Cell Types Reference', fontsize=16, fontweight='bold')
#                 ax_ref.set_xlabel('Spatial X', fontsize=12)
#                 ax_ref.set_ylabel('Spatial Y', fontsize=12)
#                 ax_ref.set_aspect('equal')
                
#                 if len(celltypes.cat.categories) <= 10:
#                     ax_ref.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
                
#                 cbar_main = plt.colorbar(scatter_main, cax=cax_main)
#                 cbar_main.set_label('Expression Level', fontsize=12)
                
#             else:
#                 ax_main.set_title(f'{protein_name} Expression', fontsize=16, fontweight='bold')
                
#                 cbar_main = plt.colorbar(scatter_main, ax=ax_main, shrink=0.8)
#                 cbar_main.set_label('Expression Level', fontsize=12)
            
#             ax_main.set_xlabel('Spatial X', fontsize=12)
#             ax_main.set_ylabel('Spatial Y', fontsize=12)
#             ax_main.set_aspect('equal')
        
#         buf = io.BytesIO()
#         plt.savefig(buf, format='png', dpi=300, bbox_inches='tight', 
#                    facecolor='white', edgecolor='none', pad_inches=0.2)
#         plt.close()
#         buf.seek(0)
#         image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        
#         return image_base64
        
#     except Exception as e:
#         print(f"Error in visualize_single_protein_with_clusters: {str(e)}")
#         traceback.print_exc()
#         raise

def generate_protein_insights(overall_stats, celltype_stats):
    """生成蛋白质分析洞察"""
    insights = []
    
    # 表达水平洞察
    expr_percentage = overall_stats['expression_percentage']
    if expr_percentage > 80:
        insights.append(f"High expression prevalence: {expr_percentage:.1f}% of cells express this protein")
    elif expr_percentage < 20:
        insights.append(f"Low expression prevalence: Only {expr_percentage:.1f}% of cells express this protein")
    else:
        insights.append(f"Moderate expression prevalence: {expr_percentage:.1f}% of cells express this protein")
    
    # 表达强度洞察
    mean_expr = overall_stats['mean_expression']
    std_expr = overall_stats['std_expression']
    cv = std_expr / mean_expr if mean_expr > 0 else 0
    
    if cv > 1:
        insights.append(f"High expression variability (CV={cv:.2f}) suggests heterogeneous protein function")
    elif cv < 0.5:
        insights.append(f"Low expression variability (CV={cv:.2f}) suggests consistent protein function")
    
    # 细胞类型特异性洞察
    if celltype_stats:
        celltype_means = [(ct, stats['mean_expression']) for ct, stats in celltype_stats.items()]
        celltype_means.sort(key=lambda x: x[1], reverse=True)
        
        highest_celltype = celltype_means[0]
        lowest_celltype = celltype_means[-1]
        
        if len(celltype_means) > 1:
            fold_change = highest_celltype[1] / lowest_celltype[1] if lowest_celltype[1] > 0 else float('inf')
            if fold_change > 5:
                insights.append(f"Strong cell type specificity: highest in {highest_celltype[0]} ({fold_change:.1f}x higher than {lowest_celltype[0]})")
            elif fold_change > 2:
                insights.append(f"Moderate cell type specificity: enriched in {highest_celltype[0]} ({fold_change:.1f}x higher than {lowest_celltype[0]})")
        
        # 高表达细胞类型
        high_expr_celltypes = [ct for ct, stats in celltype_stats.items() 
                              if stats['mean_expression'] > overall_stats['mean_expression'] * 1.5]
        if high_expr_celltypes:
            insights.append(f"Predominantly expressed in: {', '.join(high_expr_celltypes)}")
    
    return insights

def visualize_single_protein_with_clusters(adata, protein_name, show_clusters=True, cluster_alpha=0.3):
    try:
        plt.rcParams.update({
            'font.sans-serif': ['Arial'],
            'axes.grid': False,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.2,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'font.size': 12
        })
        
        if protein_name not in adata.var_names:
            raise ValueError(f"Protein {protein_name} not found in dataset")
        if 'spatial' not in adata.obsm:
            raise ValueError("Missing spatial coordinates in obsm['spatial']")
        
        coords = adata.obsm['spatial']
        
        # 获取蛋白质表达数据
        if isinstance(protein_name, str) and protein_name in adata.var_names:
            protein_idx = adata.var_names.get_loc(protein_name)
            if scipy.sparse.issparse(adata.X):
                expression = adata.X[:, protein_idx].toarray().flatten()
            else:
                expression = adata.X[:, protein_idx]
        else:
            expression = adata.obs[protein_name].values
        
        POINT_SIZE = 12
        POINT_ALPHA = 0.8
        
        # 创建2x2布局的图形
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle(f'{protein_name} Expression Analysis', fontsize=18, fontweight='bold', y=0.95)
        
        # 调整子图之间的间距
        plt.subplots_adjust(left=0.08, right=0.92, top=0.88, bottom=0.08, 
                           hspace=0.3, wspace=0.25)
        
        # 获取细胞类型信息
        if 'celltype' in adata.obs:
            celltypes = adata.obs['celltype']
            if not pd.api.types.is_categorical_dtype(celltypes):
                celltypes = celltypes.astype('category')
            
            if 'celltype_colors' in adata.uns:
                celltype_colors = adata.uns['celltype_colors']
            else:
                celltype_colors = plt.cm.tab20(np.linspace(0, 1, len(celltypes.cat.categories)))
        
        # 子图1: 纯蛋白质表达空间图 (左上) - 专注于表达强度，不显示细胞类型边界
        ax1 = plt.subplot(2, 2, 1)
        scatter_main = ax1.scatter(coords[:, 0], coords[:, 1], c=expression, 
                                  cmap='viridis', s=POINT_SIZE, alpha=0.8)
        
        ax1.set_title('Spatial Expression Pattern', fontsize=14, fontweight='bold', pad=15)
        ax1.set_xlabel('Spatial X', fontsize=12)
        ax1.set_ylabel('Spatial Y', fontsize=12)
        ax1.set_aspect('equal')
        
        # 为空间图添加颜色条
        cbar1 = plt.colorbar(scatter_main, ax=ax1, shrink=0.8, pad=0.05)
        cbar1.set_label('Expression Level', fontsize=10)
        cbar1.ax.tick_params(labelsize=9)
        
        # 子图2: 细胞类型参考图 (右上)
        ax2 = plt.subplot(2, 2, 2)
        if 'celltype' in adata.obs:
            legend_elements = []
            for i, celltype in enumerate(celltypes.cat.categories):
                mask = celltypes == celltype
                if mask.sum() > 0:
                    celltype_coords = coords[mask]
                    color = celltype_colors[i] if i < len(celltype_colors) else '#808080'
                    scatter = ax2.scatter(celltype_coords[:, 0], celltype_coords[:, 1], 
                                        c=color, s=POINT_SIZE, alpha=POINT_ALPHA,
                                        label=f'{celltype}')
                    legend_elements.append(scatter)
            
            ax2.set_title('Cell Types Reference', fontsize=14, fontweight='bold', pad=15)
            ax2.set_xlabel('Spatial X', fontsize=12)
            ax2.set_ylabel('Spatial Y', fontsize=12)
            ax2.set_aspect('equal')
            
            # 调整图例位置
            if len(celltypes.cat.categories) <= 8:
                ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9, 
                          frameon=True, fancybox=True, shadow=True)
            else:
                ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, 
                          frameon=True, fancybox=True, shadow=True, ncol=1)
        
        # 子图3: 细胞类型表达分布小提琴图 (左下)
        ax3 = plt.subplot(2, 2, 3)
        if 'celltype' in adata.obs:
            # 准备小提琴图数据
            violin_data = []
            violin_labels = []
            violin_colors = []
            
            for i, celltype in enumerate(celltypes.cat.categories):
                mask = celltypes == celltype
                if mask.sum() > 0:
                    celltype_expr = expression[mask]
                    violin_data.append(celltype_expr)
                    violin_labels.append(f'{celltype}\n(n={mask.sum()})')
                    violin_colors.append(celltype_colors[i] if i < len(celltype_colors) else '#808080')
            
            # 创建小提琴图
            if len(violin_data) > 0:
                parts = ax3.violinplot(violin_data, positions=range(len(violin_data)), 
                                      showmeans=True, showmedians=True, showextrema=True)
                
                # 设置小提琴图颜色
                for i, pc in enumerate(parts['bodies']):
                    pc.set_facecolor(violin_colors[i])
                    pc.set_alpha(0.7)
                
                # 设置其他元素颜色
                parts['cmeans'].set_colors('red')
                parts['cmedians'].set_colors('blue')
                parts['cbars'].set_colors('black')
                parts['cmins'].set_colors('black')
                parts['cmaxes'].set_colors('black')
                
                ax3.set_xticks(range(len(violin_labels)))
                ax3.set_xticklabels(violin_labels, rotation=45, ha='right', fontsize=9)
                ax3.set_ylabel('Expression Level', fontsize=12)
                ax3.set_title('Expression Distribution by Cell Type', fontsize=14, fontweight='bold', pad=15)
                ax3.grid(True, alpha=0.3, axis='y')
                
                # 添加统计信息
                stats_text = "Red line: Mean\nBlue line: Median"
                ax3.text(0.02, 0.98, stats_text, transform=ax3.transAxes, 
                        verticalalignment='top', fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        # 子图4: 细胞类型表达热图 (右下)
        ax4 = plt.subplot(2, 2, 4)
        if 'celltype' in adata.obs:
            # 计算每个细胞类型的统计数据
            celltype_stats = []
            celltype_names = []
            
            for celltype in celltypes.cat.categories:
                mask = celltypes == celltype
                if mask.sum() > 0:
                    celltype_expr = expression[mask]
                    stats = [
                        np.mean(celltype_expr),  # 平均表达
                        np.median(celltype_expr),  # 中位数表达
                        np.sum(celltype_expr > 0) / len(celltype_expr) * 100,  # 表达细胞百分比
                        np.std(celltype_expr),  # 标准差
                        mask.sum()  # 细胞数量
                    ]
                    celltype_stats.append(stats)
                    celltype_names.append(celltype)
            
            if len(celltype_stats) > 0:
                # 创建热图数据
                heatmap_data = np.array(celltype_stats).T
                metrics = ['Mean Expr', 'Median Expr', 'Expr %', 'Std Dev', 'Cell Count']
                
                # 标准化数据以便更好地显示
                heatmap_data_norm = np.zeros_like(heatmap_data)
                for i in range(heatmap_data.shape[0]):
                    row_data = heatmap_data[i]
                    if np.max(row_data) > np.min(row_data):
                        heatmap_data_norm[i] = (row_data - np.min(row_data)) / (np.max(row_data) - np.min(row_data))
                    else:
                        heatmap_data_norm[i] = row_data
                
                # 绘制热图
                im = ax4.imshow(heatmap_data_norm, cmap='RdYlBu_r', aspect='auto')
                
                # 设置标签
                ax4.set_xticks(range(len(celltype_names)))
                ax4.set_yticks(range(len(metrics)))
                ax4.set_xticklabels(celltype_names, rotation=45, ha='right', fontsize=9)
                ax4.set_yticklabels(metrics, fontsize=10)
                ax4.set_title('Expression Statistics Heatmap', fontsize=14, fontweight='bold', pad=15)
                
                # 添加数值标注
                for i in range(len(metrics)):
                    for j in range(len(celltype_names)):
                        value = heatmap_data[i, j]
                        if metrics[i] == 'Expr %':
                            text = f'{value:.1f}%'
                        elif metrics[i] == 'Cell Count':
                            text = f'{int(value)}'
                        else:
                            text = f'{value:.2f}'
                        ax4.text(j, i, text, ha='center', va='center', 
                               fontsize=8, fontweight='bold',
                               color='white' if heatmap_data_norm[i, j] > 0.5 else 'black')
                
                # 添加颜色条
                cbar4 = plt.colorbar(im, ax=ax4, shrink=0.8, pad=0.05)
                cbar4.set_label('Normalized Value', fontsize=10)
                cbar4.ax.tick_params(labelsize=9)
        
        # 保存并返回base64编码的图像
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', pad_inches=0.2)
        plt.close()
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        
        return image_base64
        
    except Exception as e:
        print(f"Error in visualize_single_protein_with_clusters: {str(e)}")
        traceback.print_exc()
        raise

# 新增：获取蛋白质详细统计信息的函数（更新现有的函数）
def get_enhanced_protein_statistics(adata, protein_name):
    """获取蛋白质的增强统计信息，包含更多细节"""
    try:
        if protein_name not in adata.var_names:
            raise ValueError(f"Protein {protein_name} not found in dataset")
        
        protein_idx = adata.var_names.get_loc(protein_name)
        if scipy.sparse.issparse(adata.X):
            expression = adata.X[:, protein_idx].toarray().flatten()
        else:
            expression = adata.X[:, protein_idx]
        
        # 整体统计
        overall_stats = {
            'protein_name': protein_name,
            'total_cells': int(len(expression)),
            'expressing_cells': int(np.sum(expression > 0)),
            'expression_percentage': float(np.sum(expression > 0) / len(expression) * 100),
            'mean_expression': float(np.mean(expression)),
            'median_expression': float(np.median(expression)),
            'std_expression': float(np.std(expression)),
            'min_expression': float(np.min(expression)),
            'max_expression': float(np.max(expression)),
            'q25_expression': float(np.percentile(expression, 25)),
            'q75_expression': float(np.percentile(expression, 75)),
        }
        
        # 按细胞类型统计
        celltype_stats = {}
        if 'celltype' in adata.obs:
            celltypes = adata.obs['celltype']
            for celltype in celltypes.cat.categories:
                mask = celltypes == celltype
                if mask.sum() > 0:
                    celltype_expr = expression[mask]
                    
                    celltype_stats[str(celltype)] = {
                        'cell_count': int(mask.sum()),
                        'expressing_cells': int(np.sum(celltype_expr > 0)),
                        'expression_percentage': float(np.sum(celltype_expr > 0) / len(celltype_expr) * 100),
                        'mean_expression': float(np.mean(celltype_expr)),
                        'median_expression': float(np.median(celltype_expr)),
                        'std_expression': float(np.std(celltype_expr)),
                        'min_expression': float(np.min(celltype_expr)),
                        'max_expression': float(np.max(celltype_expr))
                    }
        
        return {
            'status': 'success',
            'stats': overall_stats,
            'celltype_stats': celltype_stats
        }
        
    except Exception as e:
        print(f"Error getting enhanced protein stats: {str(e)}")
        return {
            'status': 'error',
            'message': str(e)
        }

def save_protein_visualization(adata, protein_name, result_dir, show_clusters=True):
    """保存蛋白质可视化结果"""
    try:
        image_base64 = visualize_single_protein_with_clusters(
            adata, protein_name, show_clusters=show_clusters
        )
        
        safe_protein_name = protein_name.replace('/', '_').replace('\\', '_')
        filename = f"protein_{safe_protein_name}_comprehensive.png"  # 更新文件名
        file_path = os.path.join(result_dir, filename)
        
        with open(file_path, 'wb') as f:
            f.write(base64.b64decode(image_base64))
        
        return file_path
        
    except Exception as e:
        print(f"Error saving protein visualization: {str(e)}")
        raise
def create_protein_expression_heatmap(adata, proteins_list=None, top_n=20):
    
    try:
        if proteins_list is None:
            if scipy.sparse.issparse(adata.X):
                mean_expression = np.array(adata.X.mean(axis=0)).flatten()
            else:
                mean_expression = adata.X.mean(axis=0)
            
            top_indices = np.argsort(mean_expression)[-top_n:]
            proteins_list = [adata.var_names[i] for i in top_indices]
        
        proteins_list = proteins_list[:min(len(proteins_list), 20)]
        
        n_proteins = len(proteins_list)
        cols = min(4, n_proteins)
        rows = (n_proteins + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
        if n_proteins == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes] if cols == 1 else list(axes)
        else:
            axes = axes.flatten()
        
        coords = adata.obsm['spatial']
        
        for i, protein in enumerate(proteins_list):
            if i < len(axes):
                ax = axes[i]
                
                protein_idx = adata.var_names.get_loc(protein)
                if scipy.sparse.issparse(adata.X):
                    expression = adata.X[:, protein_idx].toarray().flatten()
                else:
                    expression = adata.X[:, protein_idx]
                
                scatter = ax.scatter(coords[:, 0], coords[:, 1], 
                                   c=expression, cmap='viridis', s=10, alpha=0.8)
                ax.set_title(protein, fontsize=12, fontweight='bold')
                ax.set_aspect('equal')
                ax.set_xticks([])
                ax.set_yticks([])
                
                plt.colorbar(scatter, ax=ax, shrink=0.6)
        
        for i in range(n_proteins, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        
        return image_base64
        
    except Exception as e:
        print(f"Error creating protein heatmap: {str(e)}")
        traceback.print_exc()
        raise

def log_task_message(task_id, message, level='INFO'):
    """Record task processing logs"""
    try:
        from datetime import datetime
        
        task_dir = os.path.join(PathConfig.get_path('tasks'), task_id)
        os.makedirs(task_dir, exist_ok=True)
        
        log_file = os.path.join(task_dir, 'processing_log.txt')
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{timestamp}] {level}: {message}\n")
            
    except Exception as e:
        # Silent failure, don't affect main process
        print(f"Warning: Could not write task log: {str(e)}")