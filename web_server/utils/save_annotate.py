import pandas as pd
from pathlib import Path
from config.paths import PathConfig

def save_annotation_results(uuid: str, cluster_data: list, base_path: str) -> bool:
    try:
        result_path = Path(PathConfig.get_path('annotation'))
        result_path.mkdir(parents=True, exist_ok=True)
        
        results = []
        for cluster in cluster_data:
            sig_proteins = ','.join([p['name'] for p in cluster.get('significantProteins', [])])
            
            results.append({
                'cluster_id': cluster['id'],
                'significant_proteins': sig_proteins,
                'cell_type': cluster.get('cellType', 'Unassigned'),
                'evidence': cluster.get('evidence', '')
            })
            
        df = pd.DataFrame(results)
        file_path = result_path / f'{uuid}.csv'
        df.to_csv(file_path, index=False)
        return True
        
    except Exception as e:
        print(f"Error saving annotation results: {str(e)}")
        return False