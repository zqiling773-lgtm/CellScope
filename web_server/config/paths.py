import os
from pathlib import Path

BASE_DATA_DIR = os.getenv('WEB_STORE_DATA_DIR', '/data/singlecell/web_store')
PROJECT_ROOT = Path(__file__).parent.parent.parent

def _build_path(*paths):
    
    return os.path.join(BASE_DATA_DIR, *paths)


class PathConfig:
    ALLOWED_EXTENSIONS = {'csv'}  
    # 上传相关路径
    #helpers.py
    UPLOAD_FOLDER = _build_path('upload')#process_r.py
    SPATIAL_UPLOAD_FOLDER = _build_path('upload_spatial')#helpers.py,process_routes.py
    
    #analysis_proteins.py
    RESULT_CLUSTER_FOLDER = _build_path('result_cluster')#diff_analysis.py,visualize.py,process_routes.py
    ANNOTATION_FOLDER = _build_path('result_annotate')#diff_analysis.py,save_annotate.py,process_routes.py
    FEATURE_FOLDER = _build_path('feature')#dff_analysis.py，stage2.py,process_routes.py
    
    #visual_spatial.py
    RESULT_SPATIAL_FOLDER = _build_path('result_spatial')#process_routes.py
    # SPATIAL_RESULTS_FOLDER = _build_path('result_spatial')

    #diff_analysis.py
    PROTEIN_CACHE_FOLDER = _build_path('protein_gene_cache')#stage2.py
    RESULT_FOLDER = _build_path('result')#stage2.py,process_routes.py

    #stage1.py
    RESULT_STAGE1_FOLDER = _build_path('result_stage1')

    #email.py
    RESULT_ZIP_FOLDER  = _build_path('result_zip')

    #task
    TASK_FOLDER = _build_path('task')

    # RESULT_SPATIAL_FOLDER = _build_path('result_spatial')

    # Web服务器相关路径
    WEB_SERVER_STATIC = "/data/singlecell/web_server/static"
    STATUS_FILE = os.path.join(WEB_SERVER_STATIC, "status.csv")#helpers.py
    TEST_CSV_FILE = os.path.join(WEB_SERVER_STATIC, "test.csv")#helpers.py,stage2.py
    #visit.html
    # VISITS_FILE = os.path.join(WEB_SERVER_STATIC, "visit.csv")
    # COUNT_FILE = os.path.join(WEB_SERVER_STATIC, "count.csv")
    # 新增 visit
    GEOIP_CITY_DB = os.path.join(WEB_SERVER_STATIC,"geolite/GeoLite2-City.mmdb")
    VISIT_RECORD_FILE = os.path.join(WEB_SERVER_STATIC, "visit_records.csv")  
    TOTAL_UV_FILE = os.path.join(WEB_SERVER_STATIC,"total_uv.csv" ) 
    #AutoClass
    AUTOCLASS_FOLDER = str(PROJECT_ROOT / "web_server" / "utils" / "AutoClass")

    PATHS = {
        'upload': UPLOAD_FOLDER,
        'spatial_upload': SPATIAL_UPLOAD_FOLDER,
        'result': RESULT_FOLDER,
        'result_cluster': RESULT_CLUSTER_FOLDER,
        'result_spatial': RESULT_SPATIAL_FOLDER,
        'annotation': ANNOTATION_FOLDER,
        'feature': FEATURE_FOLDER,
        'protein_cache': PROTEIN_CACHE_FOLDER,
        'static': WEB_SERVER_STATIC,
        'status_file':  STATUS_FILE,
        'test_csv_file': TEST_CSV_FILE,
        # 'spatial_results': SPATIAL_RESULTS_FOLDER,
        'autoclass': AUTOCLASS_FOLDER,
        'result_stage1': RESULT_STAGE1_FOLDER,
        'result_zip':  RESULT_ZIP_FOLDER,
        'tasks': TASK_FOLDER,
    }

    @classmethod
    def get_path(cls, path_type):
        
        return cls.PATHS.get(path_type)

    @classmethod
    def ensure_directories(cls):

        for path in cls.PATHS.values():
            if path != cls.WEB_SERVER_STATIC:  
                os.makedirs(path, exist_ok=True)
        os.makedirs(cls.WEB_SERVER_STATIC, exist_ok=True)