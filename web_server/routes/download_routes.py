# import base64
# import csv
import os
from pathlib import Path
import traceback
from flask import Blueprint, Flask, app, current_app, jsonify, request, send_file, send_from_directory, abort
import io
from utils.diff_analysis import get_analysis_instance
from utils.pdf_report import create_analysis_pdf_report,generate_pdf_report
from utils.trace_analysis import TrajectoryAnalysis
# from PIL import Image, ImageDraw, ImageFont
import scanpy as sc
from config.paths import PathConfig
from utils.spatial_annotate import annotation_tasks 
from utils.helpers import create_pdf_from_png_files, save_protein_visualization

download_bp = Blueprint('download', __name__)

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = PathConfig.UPLOAD_FOLDER
app.config['SPATIAL_UPLOAD_FOLDER'] = PathConfig.SPATIAL_UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = PathConfig.RESULT_FOLDER
app.config['RESULT_CLUSTER_FOLDER'] = PathConfig.RESULT_CLUSTER_FOLDER
app.config['RESULT_SPATIAL_FOLDER'] = PathConfig.RESULT_SPATIAL_FOLDER
app.config['FEATURE_FOLDER'] = PathConfig.FEATURE_FOLDER
app.config['ANNOTATION_FOLDER'] = PathConfig.ANNOTATION_FOLDER
###example
@download_bp.route('/download_example')
def download_example():
    try:
        return send_from_directory('static', 'data_example.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)

@download_bp.route('/download/<string:uuid>', methods=['GET'])
def download_file(uuid):
    try:
        result_path = os.path.join(app.config['RESULT_FOLDER'], f"{uuid}.npy")
        return send_file(result_path, as_attachment=True)
    except FileNotFoundError:
        abort(404)
### dataset
@download_bp.route('/download_SCoPE2_Specht')
def download_SCoPE2_Specht():
    try:
        return send_from_directory('static', 'dataset_file/SCoPE2_Specht.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)

@download_bp.route('/download_N2')
def download_N2():
    try:
        return send_from_directory('static', 'dataset_file/N2.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)

@download_bp.route('/download_nanoPOTS')
def download_nanoPOTS():
    try:
        return send_from_directory('static', 'dataset_file/nanoPOTS.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)

@download_bp.route('/download_plexDIA')
def download_plexDIA():
    try:
        return send_from_directory('static', 'dataset_file/plexDIA.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)
@download_bp.route('/download_SCoPE2_Leduc')
def download_SCoPE2_Leduc():
    try:
        return send_from_directory('static', 'dataset_file/SCoPE2_Leduc.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)
@download_bp.route('/download_pSCoPE_Huffman')
def download_pSCoPE_Huffman():
    try:
        return send_from_directory('static', 'dataset_file/pSCoPE_Huffman.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)
@download_bp.route('/download_pSCoPE_Leduc')
def download_pSCoPE_Leduc():
    try:
        return send_from_directory('static', 'dataset_file/pSCoPE_Leduc.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)
@download_bp.route('/download_ECCITE_seq')
def download_ECCITE_seq():
    try:
        return send_from_directory('static', 'dataset_file/ECCITE_seq.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)

@download_bp.route('/download_T_SCP')
def download_T_SCP():
    try:
        return send_from_directory('static', 'dataset_file/T-SCP.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)





###spatial_example
@download_bp.route('/download_example_spatial')
def download_example_spatial():
    try:
        return send_from_directory('static', 'data_example_spatial.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)

@download_bp.route('/download_example_spatial_withoutcelltype')
def download_example_spatial_withoutcelltype():
    try:
        return send_from_directory('static', 'data_example_spatial_withoutcelltype.csv', as_attachment=True)
    except FileNotFoundError:
        abort(404)
        
@download_bp.route('/download_spatial_pdf/<string:uuid>', methods=['GET'])
def download_spatial_pdf(uuid):
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        pdf_path = os.path.join(result_dir, f"{uuid}.pdf")
        
        if not os.path.exists(pdf_path):
            print(f"PDF file not found, attempting to generate: {pdf_path}")
            create_pdf_from_png_files(uuid, result_dir)
            
            if not os.path.exists(pdf_path):
                return "PDF file could not be generated", 404
        return send_file(
            pdf_path, 
            as_attachment=True, 
            download_name=f"spatial_analysis_{uuid}.pdf",
            mimetype='application/pdf'
        )
    except FileNotFoundError:
        abort(404)
    except Exception as e:
        print(f"Error downloading PDF: {str(e)}")
        traceback.print_exc()
        return str(e), 500
@download_bp.route('/download_plot/<uuid>/<plot_type>', methods=['GET'])
def download_plot(uuid, plot_type):
    try:
        valid_plot_types = [
            'celltype_distribution', 
            'neighborhood_enrichment', 
            'gene_spatial_autocorr',
            'co_occurrence', 
            'gene_expression', 
            'ripley_analysis'
        ]

        if plot_type not in valid_plot_types:
            return "Invalid plot type", 400

        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        plot_path = os.path.join(result_dir, f"{plot_type}.png")
        if not os.path.exists(plot_path):
            return "Plot file not found", 404

        return send_file(plot_path, as_attachment=True, download_name=f"{plot_type}.png")
        
    except Exception as e:
        print(f"Error downloading plot {plot_type}: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500
    
@download_bp.route('/download_protein_plot/<uuid>/<protein_name>', methods=['GET'])
def download_protein_plot(uuid, protein_name):
    try:
        result_dir = os.path.join(app.config['RESULT_SPATIAL_FOLDER'], uuid)
        
        safe_protein_name = protein_name.replace('/', '_').replace('\\', '_')
        plot_path = os.path.join(result_dir, f"protein_{safe_protein_name}_comprehensive.png")
        
        if not os.path.exists(plot_path):
            print(f"Protein plot not found, generating: {plot_path}")
            
            result_file = os.path.join(result_dir, f"{uuid}.h5ad")
            if not os.path.exists(result_file):
                return "Data file not found", 404
            
            adata = sc.read(result_file)
            
            if protein_name not in adata.var_names:
                return "Protein not found in dataset", 404
            
            save_protein_visualization(adata, protein_name, result_dir, show_clusters=True)
            
            if not os.path.exists(plot_path):
                return "Failed to generate protein visualization", 500
        
        return send_file(
            plot_path, 
            as_attachment=True, 
            download_name=f"{safe_protein_name}_comprehensive.png",
            mimetype='image/png'
        )
        
    except Exception as e:
        print(f"Error downloading protein plot {protein_name}: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500
###
@download_bp.route('/download_cluster/<string:uuid>', methods=['GET'])
def download_cluster(uuid):
    try:
        cluster_path = os.path.join(app.config['RESULT_CLUSTER_FOLDER'], f"{uuid}.npy")
        if not os.path.exists(cluster_path):
            return "Result file not found", 404
        return send_file(cluster_path, as_attachment=True)
    except FileNotFoundError:
        abort(404)
###report
@download_bp.route('/pdf_report1', methods=['POST'])
def generate_pdf_report1():
    try:
        data = request.json
        uuid = data.get('uuid')
        result_id = data.get('result_id')
        
        if not uuid or not result_id:
            return jsonify({'status': 'error', 'message': 'Missing required parameters'}), 400
        
        analysis = get_analysis_instance(uuid)
        if not analysis:
            return jsonify({'status': 'error', 'message': 'Invalid UUID or missing files'}), 404
        
        if result_id not in analysis.analysis_results:
            return jsonify({'status': 'error', 'message': 'Invalid result ID'}), 404
        
        # Generate PDF
        pdf_data = create_analysis_pdf_report(analysis, result_id)
        
        memory_file = io.BytesIO(pdf_data)
        memory_file.seek(0)
        
        return send_file(
            memory_file,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'differential_analysis_report_{result_id}.pdf'
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500
    
@download_bp.route('/pdf_report2', methods=['POST'])
def generate_pdf_report2():
    """Generate and download a PDF report with all visualizations"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data received', 'status': 'error'}), 400
            
        uuid = data.get('uuid')
        paga_params = data.get('pagaParams', {})
        velocity_params = data.get('velocityParams', {})
        
        if not uuid:
            return jsonify({'error': 'UUID is required', 'status': 'error'}), 400
        
        result_folder = Path(app.config['RESULT_FOLDER'])
        result_cluster_folder = Path(app.config['RESULT_CLUSTER_FOLDER'])
        result_annotate_folder = Path(app.config['ANNOTATION_FOLDER'])
        npy_path = result_folder / f'{uuid}.npy'
        csv_path = result_cluster_folder / f'{uuid}.csv'
        uuid_csv_path = result_annotate_folder / f'{uuid}.csv'
        
        if not npy_path.exists() or not csv_path.exists():
            return jsonify({'error': 'Required files not found', 'status': 'error'}), 404
        
        analyzer = TrajectoryAnalysis(str(npy_path), str(csv_path), str(uuid_csv_path))
        
        neighbors = int(paga_params.get('neighbors', 15))
        root_cluster = paga_params.get('root_cluster', 'auto')
        paga_data = analyzer.run_paga(neighbors, root_cluster)
        
        smoothing = float(velocity_params.get('smoothing', 0.8))
        subsample = int(velocity_params.get('subsample', 100))
        scale = float(velocity_params.get('scale', 1.0))
        velocity_data = analyzer.run_velocity(smoothing, subsample, scale)
        
        cluster_info = analyzer.get_cluster_info()
        
        pdf_buffer = generate_pdf_report(uuid, paga_data, velocity_data, cluster_info, paga_params, velocity_params)
        
        pdf_buffer.seek(0)
        return send_file(
            pdf_buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'trajectory_report_{uuid}.pdf'
        )
        
    except Exception as e:
        current_app.logger.error(f"Error generating reports: {str(e)}")
        current_app.logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Error generating reports: ' + str(e),
            'status': 'error'
        }), 500

@download_bp.route('/download_annotated_csv/<task_id>', methods=['GET'])
def download_annotated_csv(task_id):
    task = annotation_tasks.get(task_id)
    if not task or task["status"] != "done":
        return jsonify({"error": "Result not ready"}), 404
    buf = io.BytesIO(task["result_csv"])
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name=f"annotated_{task_id[:8]}.csv")



