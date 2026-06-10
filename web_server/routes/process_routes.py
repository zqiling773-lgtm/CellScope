import base64
import csv
from pathlib import Path
import threading
import traceback
from flask import Blueprint, Flask, abort, app, current_app, request, jsonify
# from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
# from scipy import stats
import scipy
# from sklearn.decomposition import PCA
from utils.helpers import create_protein_expression_heatmap, generate_protein_insights, get_task_status_spatial, log_task_message, process_data_async, read_task_status, save_dict_to_csv,process_data, save_protein_visualization, update_task_status_spatial, validate_csv_format, visualize_single_protein_with_clusters
from utils.visualize import generate_visualization
from utils.trace_analysis import TrajectoryAnalysis
from utils.ai import call_llm_for_annotation
from utils.significant_proteins import get_significant_proteins
from utils.save_annotate import save_annotation_results
from utils.diff_analysis import get_analysis_instance
import uuid
import os
from werkzeug.utils import secure_filename
import scanpy as sc
from utils.send_contact import sendContactEmail
from utils.gene_marker import match_cell_type
from utils.uniprot import map_proteins_to_genes
from config.paths import PathConfig
from utils.spatial_annotate import _run_annotation,annotation_tasks

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = PathConfig.UPLOAD_FOLDER
app.config['SPATIAL_UPLOAD_FOLDER'] = PathConfig.SPATIAL_UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = PathConfig.RESULT_FOLDER
app.config['RESULT_CLUSTER_FOLDER'] = PathConfig.RESULT_CLUSTER_FOLDER
app.config['RESULT_SPATIAL_FOLDER'] = PathConfig.RESULT_SPATIAL_FOLDER
app.config['FEATURE_FOLDER'] = PathConfig.FEATURE_FOLDER
app.config['ANNOTATION_FOLDER'] = PathConfig.ANNOTATION_FOLDER

process_bp = Blueprint('process', __name__)
###upload.html
@process_bp.route('/file', methods=['POST'])
def only_upload_file():
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    print(file.filename)
    file.save(os.path.join(app.config['UPLOAD_FOLDER'], file.filename))
    print(os.path.join(app.config['UPLOAD_FOLDER'], file.filename))
    print(f"Response JSON: {{'fileName': {file.filename}}}")
    return jsonify({'fileName': file.filename}), 200
@process_bp.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    data['uuid'] = str(uuid.uuid4())
    log_task_message(data['uuid'], f"Task created - File: {data.get('fileName', 'unknown')}, Method: {data.get('method', 'unknown')}, Hand: {data.get('hand', 'unknown')}")
    save_dict_to_csv(data,PathConfig.get_path('test_csv_file'))

    processing_thread = threading.Thread(
        target=process_data,
        args=(data['uuid'], data['hand'], data['method'])
    )
    processing_thread.start()
    return jsonify({'uuid': data['uuid']}), 200

@process_bp.route('/status/<string:uuid>', methods=['GET'])
def status(uuid):
    task_status = read_task_status(uuid)
    if task_status:
        return jsonify({
            'status': task_status['status'],
            'results': task_status['results']
        }), 200
    else:
        return jsonify({'status': 'unknown', 'results': None}), 404

@process_bp.route('/visualize/<string:uuid>', methods=['GET'])
def get_visualization_data(uuid):
    selected_peptide = request.args.get('peptide', default=None)
    task_info = {}
    with open(PathConfig.get_path('test_csv_file'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['uuid'] == uuid:
                task_info = row
                break
    if not task_info:
        raise ValueError(f"没有找到与 uuid {uuid} 对应的任务信息")
        # print("error task_info")

    csv_file = os.path.join(app.config['UPLOAD_FOLDER'], task_info['fileName'])
    csv_data = pd.read_csv(csv_file)
    feature_file = os.path.join(app.config['FEATURE_FOLDER'], f"{uuid}.csv")
    feature_data = pd.read_csv(feature_file)

    
    file_path = os.path.join(app.config['RESULT_FOLDER'], f"{uuid}.npy")
    if os.path.exists(file_path):
        embedding = np.load(file_path, allow_pickle=True)
        graph_html,protein,label_to_protein = generate_visualization(uuid,feature_data,embedding,selected_peptide)
        return jsonify({
            'graph_html': graph_html, 
            'protein': protein,
            'protein_mapping': label_to_protein
        })
    else:
        return abort(404)

### application2.html
@process_bp.route('/run_paga', methods=['POST'])
def run_paga():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data received', 'status': 'error'}), 400
            
        uuid = data.get('uuid')
        neighbors = int(data.get('neighbors', 15))
        root_cluster = data.get('root_cluster', 'auto')
        
        if not uuid:
            return jsonify({'error': 'UUID is required', 'status': 'error'}), 400

        # Get file paths from current app config
        result_folder = Path(app.config['RESULT_FOLDER'])
        result_cluster_folder = Path(app.config['RESULT_CLUSTER_FOLDER'])
        result_annotate_folder = Path(app.config['ANNOTATION_FOLDER'])
        npy_path = result_folder / f'{uuid}.npy'
        csv_path = result_cluster_folder / f'{uuid}.csv'
        uuid_csv_path = result_annotate_folder / f'{uuid}.csv'
        
        # Check if files exist
        if not npy_path.exists():
            return jsonify({'error': 'Embedding file not found', 'status': 'error'}), 404
        if not csv_path.exists():
            return jsonify({'error': 'Cluster file not found', 'status': 'error'}), 404
        
        # Initialize analyzer and run analysis
        analyzer = TrajectoryAnalysis(str(npy_path), str(csv_path), str(uuid_csv_path))
        plot_data = analyzer.run_paga(neighbors, root_cluster)
        
        # Get cluster info for UI
        cluster_info = analyzer.get_cluster_info()
        
        return jsonify({
            'status': 'success',
            'plotData': plot_data,
            'clusterInfo': cluster_info
        })
        
    except ValueError as ve:
        return jsonify({
            'error': str(ve),
            'status': 'error'
        }), 400
    except Exception as e:
        current_app.logger.error(f"Error in run_paga: {str(e)}")
        current_app.logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Internal server error occurred',
            'status': 'error'
        }), 500

@process_bp.route('/run_velocity', methods=['POST'])
def run_velocity():
    """Handle velocity analysis request with enhanced parameters"""
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data received', 'status': 'error'}), 400
            
        uuid = data.get('uuid')
        smoothing = float(data.get('smoothing', 0.8))
        subsample = int(data.get('subsample', 100))
        scale = float(data.get('scale', 1.0))
        
        if not uuid:
            return jsonify({'error': 'UUID is required', 'status': 'error'}), 400
        
        # Get file paths from current app config
        result_folder = Path(app.config['RESULT_FOLDER'])
        result_cluster_folder = Path(app.config['RESULT_CLUSTER_FOLDER'])
        result_annotate_folder = Path(app.config['ANNOTATION_FOLDER'])
        npy_path = result_folder / f'{uuid}.npy'
        csv_path = result_cluster_folder / f'{uuid}.csv'
        uuid_csv_path = result_annotate_folder / f'{uuid}.csv'
        
        # Check if files exist
        if not npy_path.exists():
            return jsonify({'error': 'Embedding file not found', 'status': 'error'}), 404
        if not csv_path.exists():
            return jsonify({'error': 'Cluster file not found', 'status': 'error'}), 404
        
        # Initialize analyzer and run analysis
        analyzer = TrajectoryAnalysis(str(npy_path), str(csv_path), str(uuid_csv_path))
        plot_data = analyzer.run_velocity(smoothing, subsample, scale)
        
        # Get cluster info for UI as well
        cluster_info = analyzer.get_cluster_info()
        
        return jsonify({
            'status': 'success',
            'plotData': plot_data,
            'clusterInfo': cluster_info
        })
        
    except ValueError as ve:
        return jsonify({
            'error': str(ve),
            'status': 'error'
        }), 400
    except Exception as e:
        current_app.logger.error(f"Error in run_velocity: {str(e)}")
        current_app.logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Internal server error occurred',
            'status': 'error'
        }), 500


### result.html+annotation.html
@process_bp.route('/clusters/<uuid>', methods=['GET'])
def get_cluster(uuid):
    """Get cluster information for the given UUID"""
    try:
        if not uuid:
            return jsonify({'error': 'UUID is required'}), 400
        result_cluster_floder = Path(app.config['RESULT_CLUSTER_FOLDER'])
        cluster_path = result_cluster_floder/ f'{uuid}.csv'
        
        df = pd.read_csv(cluster_path)
        
        clusters = []
        for idx, group in df.groupby('leiden'):
            clusters.append({
                "cluster": str(idx),
                "cell_count": len(group),
                "cell_ids": group['cell_id'].tolist()
            })
        return jsonify({
            "success": True,
            "data": clusters
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Error processing cluster data: {str(e)}"
        }), 500

@process_bp.route('/significant_protein/<uuid>', methods=['POST'])
def get_significant_proteins_route(uuid):
    """Get high expression proteins for each cluster via the route"""
    try:
        # Get request data
        request_data = request.get_json()
        if not request_data or 'clusters' not in request_data:
            return jsonify({
                "success": False,
                "message": "Missing cluster data in request"
            }), 400
            
        clusters = request_data['clusters']
        
        # Get the feature folder from your app configuration
        feature_file = os.path.join(app.config['FEATURE_FOLDER'], f"{uuid}.csv")
        
        # Call the function to get significant proteins
        return get_significant_proteins(uuid, clusters, feature_file)
        
    except Exception as e:
        print(f"Error in get_significant_proteins_route: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"Error processing significant proteins: {str(e)}"
        }), 500
        
#cell_type.html
@process_bp.route('/annotate', methods=['POST'])
def annotate_cell_type():
    """Annotate cell type based on protein expression"""
    try:
        request_data = request.get_json()
        if not request_data or 'proteins' not in request_data:
            return jsonify({
                "success": False,
                "message": "Missing protein data in request"
            }), 400

        proteins = request_data['proteins']
        scores = request_data.get('scores', [])
        cluster_size = request_data.get('clusterSize', 0)

        # UniProt
        protein_list = proteins if isinstance(proteins, list) else proteins.split(", ")
        protein_to_gene = map_proteins_to_genes(protein_list)
        gene_names = [protein_to_gene.get(p, "") for p in protein_list]

        # Gene Marker
        annotation_result = match_cell_type(gene_names)

        if annotation_result:
            print(f"[marker_db] {annotation_result['cellType']} "
                  f"(confidence={annotation_result['confidence']}, "
                  f"matched={annotation_result['matched_genes']})")
        else:
            # LLM
            print("[marker_db] No confident match, falling back to LLM...")
            annotation_result = call_llm_for_annotation(proteins, scores, cluster_size)
            annotation_result["method"] = "llm"

        return jsonify(annotation_result)

    except Exception as e:
        import traceback
        print(f"Error during annotation: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            "success": False,
            "message": f"Error during annotation: {str(e)}"
        }), 500
# @process_bp.route('/annotate', methods=['POST'])
# def annotate_cell_type():
#     """Annotate cell type based on protein expression"""
#     try:
#         request_data = request.get_json()
#         if not request_data or 'proteins' not in request_data:
#             return jsonify({
#                 "success": False,
#                 "message": "Missing protein data in request"
#             }), 400
            
#         proteins = request_data['proteins']
#         scores = request_data.get('scores', [])
#         cluster_size = request_data.get('clusterSize', 0)
        
#         # print(f"Annotation request received: proteins={proteins}, scores={scores}, cluster_size={cluster_size}")
        
#         annotation_result = call_llm_for_annotation(proteins, scores, cluster_size)
#         # print(f"Annotation result: {annotation_result}")
        
#         return jsonify(annotation_result)
        
#     except Exception as e:
#         import traceback
#         print(f"Error during annotation: {str(e)}")
#         print(traceback.format_exc())
#         return jsonify({
#             "success": False,
#             "message": f"Error during annotation: {str(e)}"
#         }), 500

        
@process_bp.route('/save_annotations', methods=['POST'])
def save_annotations():
    """Save cluster annotations to file"""
    try:
        request_data = request.get_json()
        if not request_data or 'uuid' not in request_data or 'clusters' not in request_data:
            return jsonify({
                "success": False,
                "message": "Missing required data in request"
            }), 400
            
        uuid = request_data['uuid']
        clusters = request_data['clusters']
        
        base_path = app.config.get('RESULT_BASE_PATH', 'results')
        success = save_annotation_results(uuid, clusters, base_path)
        
        if not success:
            return jsonify({
                "success": False,
                "message": "Failed to save annotation results"
            }), 500
            
        return jsonify({
            "success": True,
            "message": "Annotation results saved successfully"
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Error saving annotations: {str(e)}"
        }), 500

#diff_analysis.html
@process_bp.route('/load_cluster')
def load_cluster():
    try:
        uuid = request.args.get('uuid')
        if not uuid:
            return jsonify({'status': 'error', 'message': 'No UUID provided'})
        
        analysis = get_analysis_instance(uuid)
        if not analysis:
            return jsonify({'status': 'error', 'message': 'Invalid UUID or missing files'})
        
        cluster_metadata = analysis.get_cluster_metadata()
        
        return jsonify({
            'status': 'success',
            'cluster_metadata': cluster_metadata
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})

@process_bp.route('/diff_analysis', methods=['POST'])
def enhanced_diff_analysis():
    try:
        data = request.json
        uuid = data.get('uuid')
        target_cluster = data.get('target_cluster')
        control_cluster = data.get('control_cluster', 'all')
        
        if not uuid or not target_cluster:
            return jsonify({'status': 'error', 'message': 'Missing required parameters'})
        
        analysis = get_analysis_instance(uuid)
        if not analysis:
            return jsonify({'status': 'error', 'message': 'Invalid UUID or missing files'})
        
        result = analysis.perform_differential_analysis(target_cluster, control_cluster)
        
        if isinstance(result, dict) and 'status' in result and result['status'] == 'error':
            return jsonify(result)
        
        return jsonify({
            'status': 'success',
            'results': result
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})

@process_bp.route('/get_heatmap', methods=['POST'])
def get_heatmap():
    try:
        data = request.json
        uuid = data.get('uuid')
        result_id = data.get('result_id')
        count = int(data.get('count', 20))
        
        if not uuid or not result_id:
            return jsonify({'status': 'error', 'message': 'Missing required parameters'})
        
        analysis = get_analysis_instance(uuid)
        if not analysis:
            return jsonify({'status': 'error', 'message': 'Invalid UUID or missing files'})
        
        heatmap_plot = analysis.generate_heatmap(result_id, count)
        if not heatmap_plot:
            return jsonify({'status': 'error', 'message': 'Invalid result ID'})
        
        return jsonify({
            'status': 'success',
            'plot': heatmap_plot
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})
    
@process_bp.route('/get_go_enrichment', methods=['POST'])
def get_go_enrichment():
    try:
        data = request.json
        uuid = data.get('uuid')
        result_id = data.get('result_id')
        
        if not uuid or not result_id:
            return jsonify({'status': 'error', 'message': 'Missing required parameters'})
        
        analysis = get_analysis_instance(uuid)
        if not analysis:
            return jsonify({'status': 'error', 'message': 'Invalid UUID or missing files'})
        
        if result_id not in analysis.analysis_results:
            return jsonify({'status': 'error', 'message': 'Invalid result ID'})
        
        result = analysis.analysis_results[result_id]
        
        significant_proteins = [p['name'] for p in result['proteins'] if p['significant']]
        
        go_enrichment_plot = analysis._generate_go_enrichment_plot(significant_proteins)
        
        return jsonify({
            'status': 'success',
            'plot': go_enrichment_plot
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})

@process_bp.route('/get_pathway_enrichment', methods=['POST'])
def get_pathway_enrichment():
    try:
        data = request.json
        uuid = data.get('uuid')
        result_id = data.get('result_id')
        
        if not uuid or not result_id:
            return jsonify({'status': 'error', 'message': 'Missing required parameters'})
        
        analysis = get_analysis_instance(uuid)
        if not analysis:
            return jsonify({'status': 'error', 'message': 'Invalid UUID or missing files'})
        
        if result_id not in analysis.analysis_results:
            return jsonify({'status': 'error', 'message': 'Invalid result ID'})
        
        result = analysis.analysis_results[result_id]
        
        significant_proteins = [p['name'] for p in result['proteins'] if p['significant']]
        
        pathway_enrichment_plot = analysis._generate_pathway_enrichment_plot(significant_proteins)
        
        return jsonify({
            'status': 'success',
            'plot': pathway_enrichment_plot
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})


spatial_status = {}
@process_bp.route('/spatial', methods=['POST'])
def spatial():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['SPATIAL_UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        try:
            validate_csv_format(file_path)
            
            return jsonify({
                'status': 'success',
                'message': 'File uploaded successfully',
                'fileName': filename
            })
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({'error': str(e)}), 400

@process_bp.route('/initiate_spatial_processing', methods=['POST'])
def initiate_spatial_processing():
    try:
        file = request.files.get('spatialFile')
        # resolution = float(request.form.get('resolution', 0.8))
        
        if not file:
            return jsonify({
                'status': 'error',
                'message': 'No file provided'
            }), 400
        
        task_id = str(uuid.uuid4())
        print(f"Created new task: {task_id}")
        
        filename = secure_filename(file.filename)
        log_task_message(task_id, f"Spatial analysis task created - File: {filename}")
        file_path = os.path.join(app.config['SPATIAL_UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        try:
            validate_csv_format(file_path)
        except ValueError as e:
            return jsonify({
                'status': 'error',
                'message': str(e)
            }), 400
        
        global spatial_status
        spatial_status[task_id] = {
            "status": "initialized",
            "progress": 0,
            "message": "Task initialized"
        }
        
        def process_with_logging(*args, **kwargs):
            try:
                print(f"Starting processing for task {args[0]}")
                process_data_async(*args, **kwargs)
                print(f"Processing completed for task {args[0]}")
            except Exception as e:
                import traceback
                error_info = traceback.format_exc()
                print(f"Error in processing thread: {str(e)}\n{error_info}")
                
                global spatial_status
                spatial_status[args[0]] = {
                    "status": "failed",
                    "message": f"Processing error: {str(e)}"
                }
        
        processing_thread = threading.Thread(
            target=process_with_logging,
            args=(task_id, file_path)
        )
        processing_thread.daemon = True  
        processing_thread.start()
        
        return jsonify({
            'status': 'success',
            'message': 'Processing started',
            'taskId': task_id
        })
        
    except Exception as e:
        import traceback
        error_info = traceback.format_exc()
        print(f"Error in initiate_spatial_processing: {str(e)}\n{error_info}")
        
        return jsonify({
            'status': 'error',
            'message': f'Error: {str(e)}'
        }), 500

@process_bp.route('/check_spatial_status', methods=['GET'])
def check_spatial_status():
    task_id = request.args.get('taskId')
    
    print(f"Checking status for task {task_id}")
    
    status = get_task_status_spatial(task_id)
    if status is None:
        print(f"Task {task_id} not found in spatial_status dictionary")
        return jsonify({
            'status': 'failed',
            'message': 'Task not found'
        })
    
    print(f"Current task status: {status}")
    
    if status.get('progress', 0) >= 100 and status.get('status') != 'completed':
        print(f"Task {task_id} progress is 100% but status is not 'completed', fixing...")
        update_task_status_spatial(task_id, {'status': 'completed'})
        status = get_task_status_spatial(task_id)
    
    return jsonify(status)

@process_bp.route('/get_celltype_colors', methods=['GET'])
def get_celltype_colors():
    uuid = request.args.get('uuid')
    
    if not uuid:
        return jsonify({
            'status': 'error',
            'message': 'Missing UUID parameter'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        adata = sc.read(result_path)
        
        if 'celltype' in adata.obs and 'celltype_colors' in adata.uns:
            celltypes = adata.obs['celltype']
            colors = adata.uns['celltype_colors']
            
            celltype_counts = celltypes.value_counts()
            
            color_mapping = []
            for i, celltype in enumerate(celltypes.cat.categories):
                color = colors[i] if i < len(colors) else '#808080'
                cell_count = celltype_counts.get(celltype, 0)
                color_mapping.append({
                    'celltype': str(celltype),  
                    'color': color,
                    'cell_count': int(cell_count)
                })
            
            return jsonify({
                'status': 'success',
                'color_mapping': color_mapping,
                'total_celltypes': len(celltype_counts),  
                'total_cells': len(celltypes)
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Cell type information not found in data'  
            }), 404
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error retrieving cell type colors: {str(e)}' 
        }), 500

@process_bp.route('/get_individual_plots', methods=['GET'])
def get_individual_plots():
    uuid = request.args.get('uuid')
    
    if not uuid:
        return jsonify({
            'status': 'error',
            'message': 'Missing UUID parameter'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        
        if not os.path.isdir(result_dir):
            return jsonify({
                'status': 'error',
                'message': f'Result directory not found for UUID: {uuid}'
            }), 404

        individual_plots = {}
        plot_types = [
            "celltype_distribution",  
            "neighborhood_enrichment",
            "gene_spatial_autocorr",
            "co_occurrence",
            "gene_expression",
            "ripley_analysis"
        ]
        
        for plot_type in plot_types:
            plot_path = os.path.join(result_dir, f"{plot_type}.png")
            if os.path.exists(plot_path):
                with open(plot_path, 'rb') as f:
                    individual_plots[plot_type] = base64.b64encode(f.read()).decode('utf-8')
            else:
                print(f"Warning: Plot file not found: {plot_path}")
        
        return jsonify({
            'status': 'success',
            'uuid': uuid,
            'plots': individual_plots
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error retrieving plot images: {str(e)}'
        }), 500
# @process_bp.route('/get_protein_stats', methods=['GET'])
# def get_protein_stats():
#     uuid = request.args.get('uuid')
#     protein_name = request.args.get('protein_name')
    
#     if not uuid or not protein_name:
#         return jsonify({
#             'status': 'error',
#             'message': 'Missing required parameters'
#         }), 400
    
#     try:
#         result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
#         result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
#         if not os.path.exists(result_path):
#             return jsonify({
#                 'status': 'error',
#                 'message': f'Result file not found for UUID: {uuid}'
#             }), 404
        
#         adata = sc.read(result_path)
        
#         if protein_name not in adata.var_names:
#             return jsonify({
#                 'status': 'error',
#                 'message': f'Protein {protein_name} not found in dataset'
#             }), 404
        
#         protein_idx = adata.var_names.get_loc(protein_name)
#         if scipy.sparse.issparse(adata.X):
#             expression = adata.X[:, protein_idx].toarray().flatten()
#         else:
#             expression = adata.X[:, protein_idx]
        
#         stats = {
#             'protein_name': protein_name,
#             'mean_expression': float(np.mean(expression)),
#             'median_expression': float(np.median(expression)),
#             'std_expression': float(np.std(expression)),
#             'min_expression': float(np.min(expression)),
#             'max_expression': float(np.max(expression)),
#             'total_cells': len(expression),
#             'expressing_cells': int(np.sum(expression > 0)),
#             'expression_percentage': float(np.sum(expression > 0) / len(expression) * 100)
#         }
        
#         celltype_stats = {}
#         if 'celltype' in adata.obs:
#             celltypes = adata.obs['celltype']
#             for celltype in celltypes.cat.categories:
#                 mask = celltypes == celltype
#                 celltype_expression = expression[mask]
#                 celltype_stats[str(celltype)] = {
#                     'mean_expression': float(np.mean(celltype_expression)),
#                     'cell_count': int(mask.sum()),
#                     'expressing_cells': int(np.sum(celltype_expression > 0)),
#                     'expression_percentage': float(np.sum(celltype_expression > 0) / len(celltype_expression) * 100) if len(celltype_expression) > 0 else 0
#                 }
        
#         return jsonify({
#             'status': 'success',
#             'stats': stats,
#             'celltype_stats': celltype_stats  
#         })
        
#     except Exception as e:
#         print(f"Error getting protein stats: {str(e)}")
#         traceback.print_exc()
#         return jsonify({
#             'status': 'error',
#             'message': f'Error retrieving protein statistics: {str(e)}'
#         }), 500

@process_bp.route('/proceed_to_spatial', methods=['POST'])
def proceed_to_spatial():
    try:
        data = request.get_json()
        annotation_task_id = data.get('annotation_task_id')

        if not annotation_task_id:
            return jsonify({'error': 'Missing annotation_task_id'}), 400

        ann_task = annotation_tasks.get(annotation_task_id)

        if not ann_task:
            return jsonify({'error': 'Annotation task not found or expired'}), 404
        if ann_task.get('status') != 'done':
            return jsonify({'error': 'Annotation task not completed yet'}), 400

        csv_bytes = ann_task.get('result_csv')
        if not csv_bytes:
            return jsonify({'error': 'No annotated CSV found in task'}), 404

        # 生成新 task_id，文件名复用 annotation_task_id 保证唯一
        task_id = str(uuid.uuid4())
        filename = f"annotated_{annotation_task_id}.csv"
        file_path = os.path.join(app.config['SPATIAL_UPLOAD_FOLDER'], filename)

        # 把 bytes 写到磁盘，和正常上传流程完全一致
        with open(file_path, 'wb') as f:
            f.write(csv_bytes)

        # 校验格式（和 initiate_spatial_processing 保持一致）
        try:
            validate_csv_format(file_path)
        except ValueError as e:
            os.remove(file_path)
            return jsonify({'error': str(e)}), 400

        # 初始化任务状态
        global spatial_status
        spatial_status[task_id] = {
            'status': 'initialized',
            'progress': 0,
            'message': 'Task initialized'
        }

        log_task_message(task_id, f"Spatial analysis from annotation - File: {filename}")

        # 启动处理线程（和 initiate_spatial_processing 完全相同的逻辑）
        def process_with_logging(*args, **kwargs):
            try:
                print(f"Starting processing for task {args[0]}")
                process_data_async(*args, **kwargs)
                print(f"Processing completed for task {args[0]}")
            except Exception as e:
                import traceback
                error_info = traceback.format_exc()
                print(f"Error in processing thread: {str(e)}\n{error_info}")
                global spatial_status
                spatial_status[args[0]] = {
                    'status': 'failed',
                    'message': f'Processing error: {str(e)}'
                }

        processing_thread = threading.Thread(
            target=process_with_logging,
            args=(task_id, file_path),
            daemon=True
        )
        processing_thread.start()

        return jsonify({
            'status': 'success',
            'taskId': task_id
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error: {str(e)}'}), 500

@process_bp.route('/get_protein_stats', methods=['GET'])
def get_protein_stats():
    uuid = request.args.get('uuid')
    protein_name = request.args.get('protein_name')
    
    if not uuid or not protein_name:
        return jsonify({
            'status': 'error',
            'message': 'Missing required parameters'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        adata = sc.read(result_path)
        
        # 使用增强的统计函数
        from utils.helpers import get_enhanced_protein_statistics
        result = get_enhanced_protein_statistics(adata, protein_name)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error getting protein stats: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error retrieving protein statistics: {str(e)}'
        }), 500
@process_bp.route('/get_spatial_results', methods=['GET'])
def get_spatial_results():
    uuid = request.args.get('uuid')
    
    if not uuid:
        return jsonify({
            'status': 'error',
            'message': 'Missing UUID parameter'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        
        if not os.path.isdir(result_dir):
            return jsonify({
                'status': 'error',
                'message': f'Result directory not found for UUID: {uuid}'
            }), 404

        result_path = os.path.join(result_dir, f"full.png")
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        with open(result_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        individual_plots = {}
        plot_types = [
            "celltype_distribution",
            "neighborhood_enrichment",
            "gene_spatial_autocorr",
            "co_occurrence",
            "gene_expression",
            "ripley_analysis"
        ]
        
        for plot_type in plot_types:
            plot_path = os.path.join(result_dir, f"{plot_type}.png")
            if os.path.exists(plot_path):
                with open(plot_path, 'rb') as f:
                    individual_plots[plot_type] = base64.b64encode(f.read()).decode('utf-8')
        
        return jsonify({
            'status': 'success',
            'uuid': uuid,
            'image': image_data,
            'individual_plots': individual_plots
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error retrieving results: {str(e)}'
        }), 500
    
##proteins list
@process_bp.route('/available_proteins', methods=['GET'])
def get_available_proteins():
    uuid = request.args.get('uuid')
    
    if not uuid:
        return jsonify({
            'status': 'error',
            'message': 'Missing UUID parameter'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        adata = sc.read(result_path)
        
        proteins = list(adata.var_names)
        
        return jsonify({
            'status': 'success',
            'proteins': proteins
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error retrieving protein list: {str(e)}'
        }), 500

# @process_bp.route('/visualize_protein', methods=['POST'])
# def visualize_protein():
#     data = request.get_json()
#     uuid = data.get('uuid')
#     protein_name = data.get('protein_name')
#     show_clusters = data.get('show_clusters', True) 
    
#     # print(f"接收到蛋白质可视化请求: uuid={uuid}, protein={protein_name}, show_clusters={show_clusters}")
    
#     if not uuid or not protein_name:
#         return jsonify({
#             'status': 'error',
#             'message': 'Missing required parameters'
#         }), 400
    
#     try:
#         result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
#         result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
#         if not os.path.exists(result_path):
#             return jsonify({
#                 'status': 'error',
#                 'message': f'Result file not found for UUID: {uuid}'
#             }), 404
        
#         adata = sc.read(result_path)
        
#         if protein_name not in adata.var_names:
#             return jsonify({
#                 'status': 'error',
#                 'message': f'Protein {protein_name} not found in dataset'
#             }), 404
        
#         image_base64 = visualize_single_protein_with_clusters(
#             adata, protein_name, show_clusters=show_clusters
#         )
        
#         try:
#             saved_path = save_protein_visualization(
#                 adata, protein_name, result_dir, show_clusters=show_clusters
#             )
#             print(f"Protein visualization saved to: {saved_path}")
#         except Exception as save_error:
#             print(f"Warning: Could not save protein visualization: {str(save_error)}")
        
#         return jsonify({
#             'status': 'success',
#             'image': image_base64,
#             'protein_name': protein_name,
#             'show_clusters': show_clusters
#         })
        
#     except Exception as e:
#         print(f"蛋白质可视化错误: {str(e)}")
#         import traceback
#         traceback.print_exc()
#         return jsonify({
#             'status': 'error',
#             'message': f'Error visualizing protein: {str(e)}'
#         }), 500
@process_bp.route('/visualize_protein', methods=['POST'])
def visualize_protein():
    data = request.get_json()
    uuid = data.get('uuid')
    protein_name = data.get('protein_name')
    # 不再使用 show_clusters 参数，始终显示细胞类型边界
    
    print(f"接收到蛋白质可视化请求: uuid={uuid}, protein={protein_name}")
    
    if not uuid or not protein_name:
        return jsonify({
            'status': 'error',
            'message': 'Missing required parameters'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        adata = sc.read(result_path)
        
        if protein_name not in adata.var_names:
            return jsonify({
                'status': 'error',
                'message': f'Protein {protein_name} not found in dataset'
            }), 404
        
        # 始终生成2x2布局的可视化，包含细胞类型边界
        image_base64 = visualize_single_protein_with_clusters(
            adata, protein_name, show_clusters=True
        )
        
        # 保存可视化结果
        try:
            saved_path = save_protein_visualization(
                adata, protein_name, result_dir, show_clusters=True
            )
            print(f"Protein visualization saved to: {saved_path}")
        except Exception as save_error:
            print(f"Warning: Could not save protein visualization: {str(save_error)}")
        
        # 获取增强的统计信息
        from utils.helpers import get_enhanced_protein_statistics
        stats_result = get_enhanced_protein_statistics(adata, protein_name)
        
        response_data = {
            'status': 'success',
            'image': image_base64,
            'protein_name': protein_name,
            'analysis_type': '2x2_comprehensive'
        }
        
        # 如果统计信息获取成功，添加到响应中
        if stats_result['status'] == 'success':
            response_data['enhanced_stats'] = stats_result
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"蛋白质可视化错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error visualizing protein: {str(e)}'
        }), 500

# 新增：获取蛋白质详细分析报告的路由
@process_bp.route('/get_protein_analysis_report', methods=['GET'])
def get_protein_analysis_report():
    """获取蛋白质的详细分析报告"""
    uuid = request.args.get('uuid')
    protein_name = request.args.get('protein_name')
    
    if not uuid or not protein_name:
        return jsonify({
            'status': 'error',
            'message': 'Missing required parameters'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        adata = sc.read(result_path)
        
        from utils.helpers import get_enhanced_protein_statistics
        stats_result = get_enhanced_protein_statistics(adata, protein_name)
        
        if stats_result['status'] != 'success':
            return jsonify(stats_result), 400
        
        # 生成分析洞察
        insights = generate_protein_insights(stats_result['stats'], stats_result['celltype_stats'])
        
        return jsonify({
            'status': 'success',
            'protein_name': protein_name,
            'statistics': stats_result['stats'],
            'celltype_statistics': stats_result['celltype_stats'],
            'insights': insights
        })
        
    except Exception as e:
        print(f"Error getting protein analysis report: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error generating analysis report: {str(e)}'
        }), 500
    
@process_bp.route('/generate_protein_heatmap', methods=['POST'])
def generate_protein_heatmap():
    data = request.get_json()
    uuid = data.get('uuid')
    proteins_list = data.get('proteins', [])
    top_n = data.get('top_n', 20)
    
    if not uuid:
        return jsonify({
            'status': 'error',
            'message': 'Missing UUID parameter'
        }), 400
    
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        result_path = os.path.join(result_dir, f"{uuid}.h5ad")
        
        if not os.path.exists(result_path):
            return jsonify({
                'status': 'error',
                'message': f'Result file not found for UUID: {uuid}'
            }), 404
        
        adata = sc.read(result_path)
        
        if proteins_list:
            valid_proteins = [p for p in proteins_list if p in adata.var_names]
            if not valid_proteins:
                return jsonify({
                    'status': 'error',
                    'message': 'None of the specified proteins found in dataset'
                }), 404
            proteins_list = valid_proteins
        
        image_base64 = create_protein_expression_heatmap(
            adata, proteins_list=proteins_list, top_n=top_n
        )
        
        return jsonify({
            'status': 'success',
            'image': image_base64,
            'proteins_used': proteins_list if proteins_list else f'Top {top_n} proteins'
        })
        
    except Exception as e:
        print(f"Error generating protein heatmap: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Error generating heatmap: {str(e)}'
        }), 500


###send email
@process_bp.route('/sendContact', methods=['POST'])
def handle_contact():
    try:
        data = request.get_json()

        required_fields = ['name', 'email', 'phone', 'message']
        if not all(field in data for field in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400

        sendContactEmail(data)
        return jsonify({'success': True, 'message': 'Email sent successfully!'}), 200

    except Exception as e:
        print('Error:', e)
        return jsonify({'error': str(e)}), 500

# spatial_annotate
@process_bp.route('/annotate_celltype', methods=['POST'])
def annotate_celltype():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f      = request.files["file"]
    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "请提供细胞类型提示词"}), 400

    csv_bytes = f.read()
    task_id   = str(uuid.uuid4())
    annotation_tasks[task_id] = {
        "status": "running", "step": 0, "pct": 0, "message": "任务已创建"
    }
    threading.Thread(
        target=_run_annotation, args=(task_id, csv_bytes, prompt), daemon=True
    ).start()
    return jsonify({"taskId": task_id}), 202


@process_bp.route('/check_annotation_status', methods=['GET'])
def check_annotation_status():
    task_id = request.args.get("taskId")
    task    = annotation_tasks.get(task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404
    return jsonify({
        "status": task["status"], "step": task["step"],
        "pct": task["pct"],       "message": task["message"],
    })


@process_bp.route('/get_annotation_results', methods=['GET'])
def get_annotation_results():
    uid  = request.args.get("uuid")
    task = annotation_tasks.get(uid)
    if not task:
        return jsonify({"error": "Task not found"}), 404
    if task["status"] != "done":
        return jsonify({"error": "Task not finished"}), 400
    return jsonify({
        "n_cells":          task["result_n_cells"],
        "n_clusters":       task["result_n_clusters"],
        "cluster_celltype": task["result_cluster_celltype"],
        "celltypes":        task["result_celltypes"],
        "markers":          task["result_markers"],
        "figs":             task["result_figs"],
    })