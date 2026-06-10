import json
import os
from time import sleep
from pathlib import Path
import numpy as np
import requests
from config.paths import PathConfig
def map_proteins_to_genes(protein_ids):
    cache_dir = Path(PathConfig.get_path('protein_cache'))
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = cache_dir / "protein_gene_mapping.json"
    
    protein_to_gene = {}
    if cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                protein_to_gene = json.load(f)
            print(f"Loaded {len(protein_to_gene)} cached protein-gene mappings")
        except Exception as e:
            print(f"Error loading cache: {e}")
            protein_to_gene = {}
    
    if isinstance(protein_ids, np.ndarray):
        protein_ids = protein_ids.tolist()
    
    # Filter proteins that need to be queried
    proteins_to_query = [p for p in protein_ids if p not in protein_to_gene]
    
    if not proteins_to_query:
        print("All proteins found in cache")
        return protein_to_gene
    
    print(f"Querying {len(proteins_to_query)} proteins from UniProt")
    
    batch_size = 50
    
    for i in range(0, len(proteins_to_query), batch_size):
        batch = proteins_to_query[i:i+batch_size]
        
        try:
            query = " OR ".join(f"accession:{p}" for p in batch)
            url = "https://rest.uniprot.org/uniprotkb/search"
            params = {
                "query": query,
                "format": "json",
                "fields": "accession,gene_names",
                "size": batch_size
            }
            
            response = requests.get(url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                
                if 'results' in data:
                    for entry in data['results']:
                        accession = entry.get('primaryAccession')
                        if not accession:
                            continue
                        
                        gene_name = None
                        if 'genes' in entry and entry['genes'] and len(entry['genes']) > 0:
                            if 'geneName' in entry['genes'][0]:
                                gene_name = entry['genes'][0]['geneName'].get('value')
                        
                        # Store mapping
                        protein_to_gene[accession] = gene_name if gene_name else accession
                
                response_accessions = [entry.get('primaryAccession') for entry in data.get('results', [])]
                for protein_id in batch:
                    if protein_id not in response_accessions and protein_id not in protein_to_gene:
                        protein_to_gene[protein_id] = protein_id
            
            else:
                print(f"Error from UniProt API: {response.status_code}, {response.text}")
                for protein_id in batch:
                    if protein_id not in protein_to_gene:
                        protein_to_gene[protein_id] = protein_id
            
            try:
                with open(cache_file, 'w') as f:
                    json.dump(protein_to_gene, f)
            except Exception as e:
                print(f"Error saving cache: {e}")
            
            # Respect API rate limits with a shorter delay for batch requests
            sleep(0.2)
            
        except Exception as e:
            print(f"Error processing batch: {e}")
            # In case of exception, use original IDs
            for protein_id in batch:
                if protein_id not in protein_to_gene:
                    protein_to_gene[protein_id] = protein_id
    
    # For any proteins not yet mapped, use the protein ID
    for protein_id in protein_ids:
        if protein_id not in protein_to_gene:
            protein_to_gene[protein_id] = protein_id
    
    print(f"Mapped {sum(1 for p, g in protein_to_gene.items() if p != g)} proteins to genes")
    return protein_to_gene