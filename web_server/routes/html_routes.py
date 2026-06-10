from flask import Blueprint, render_template

html_bp = Blueprint('main', __name__)

@html_bp.route('/')
def index():
    return render_template('index.html')

@html_bp.route('/upload')
def upload():
    return render_template('upload.html')

@html_bp.route('/dataset')
def dataset():
    return render_template('dataset.html')

@html_bp.route('/method')
def help_page():
    return render_template('method.html')

@html_bp.route('/contact')
def contact():
    return render_template('contact.html')

@html_bp.route('/result')
def result():
    return render_template('result.html')

@html_bp.route('/spatial')
def spatial():
    return render_template('spatial.html')

@html_bp.route('/application')
def application():
    return render_template('application.html')
@html_bp.route('/application1')
def application1():
    return render_template('diff_analysis.html')

@html_bp.route('/application2')
def application2():
    return render_template('trace_analysis.html')

@html_bp.route('/type')
def type():
    return render_template('cell_type.html')

@html_bp.route('/spatial_result')
def spatial_results():
    return render_template('spatial_result.html')

@html_bp.route('/spatial_annotate')
def spatial_annotate():
    return render_template('spatial_annotate.html')