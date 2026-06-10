import json
import requests
from typing import Dict, List

API_URL = "https://api.deepseek.com/v1/chat/completions"
API_KEY =os.getenv("DEEPSEEK_API_KEY")
def call_llm_for_annotation(proteins, scores, cluster_size: int) -> Dict:
   
    def generate_error_response(message: str) -> Dict:
        """Generate error response template"""
        return {
            "cellType": "Annotation Error",
            "confidence": 0.0,
            "evidence": message,
            "error": True
        }
    
    headers = {
        "Content-Type": "application/json",
        "Authorization":f"Bearer {API_KEY}"
    }

    # Process input data
    if isinstance(proteins, str):
        protein_list = proteins.split(", ")
    else:
        protein_list = proteins
        
    if isinstance(scores, str):
        score_list = []
        for score_str in scores.split(", "):
            try:
                if ":" in score_str:
                    score_list.append(float(score_str.split(":")[1].strip()))
                else:
                    score_list.append(float(score_str.strip()))
            except (ValueError, IndexError):
                score_list.append(0.0)
    else:
        score_list = scores
    
    min_length = min(len(protein_list), len(score_list))
    protein_list = protein_list[:min_length]
    score_list = score_list[:min_length]

    protein_score_pairs = "\n".join(
        [f"- {prot}: {float(score):.2f}" for prot, score in zip(protein_list, score_list)]
    )

    prompt = f"""As a bioinformatics expert, please analyze the protein expression data from a cell cluster containing {cluster_size} cells 
to determine the most likely cell type.

Protein expression profile (sorted by expression level from highest to lowest):
{protein_score_pairs}

Based on the known functions and expression patterns of these protein markers, please determine the most probable cell type.
Focus on cell-specific markers and the proteins with highest expression levels.

Please provide your analysis in the following JSON format:
{{
    "cellType": "inferred cell type",
    "confidence": 0.XX, // confidence level between 0-1
    "evidence": "evidence supporting this annotation, specifically explaining how key proteins indicate this cell type"
}}"""

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.3,
        "max_tokens": 250
    }
    
    print(json.dumps(payload, indent=2))

    try:
        response = requests.post( 
            API_URL,
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()

        print(f"HTTP Status Code: {response.status_code}")
        print(f"Response Body: {response.text}")

        resp_json = response.json()
        if 'choices' not in resp_json or not resp_json['choices']:
            return generate_error_response("API response missing choices field")
            
        content = resp_json['choices'][0]['message']['content'].strip()
        print(f"Raw content: {content}")
        
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            try:
                import re
                # json_pattern = r'\{[\s\S]*"cellType"\s*:\s*"[^"]+"\s*,[\s\S]*"confidence"\s*:\s*[0-9.]+\s*,[\s\S]*"evidence"\s*:\s*"[^"]+"\s*\}'
                json_pattern = r'\{[\s\S]*?"cellType"\s*:\s*"(?:\\.|[^"\\])*"\s*,\s*"confidence"\s*:\s*[0-9.]+\s*,\s*"evidence"\s*:\s*"(?:\\.|[^"\\])*"[\s\S]*?\}'
                json_match = re.search(json_pattern, content)
                
                if json_match:
                    json_str = json_match.group(0)
                    json_str = json_str.replace('\n', '\\n').replace('\r', '\\r')
                    result = json.loads(json_str)
                else:
                    cell_type_match = re.search(r'"cellType"\s*:\s*"([^"]+)"', content)
                    confidence_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', content)
                    evidence_match = re.search(r'"evidence"\s*:\s*"([^"]+)', content)
                    
                    if cell_type_match and confidence_match:
                        result = {
                            "cellType": cell_type_match.group(1),
                            "confidence": float(confidence_match.group(1)),
                            "evidence": evidence_match.group(1) if evidence_match else "No detailed evidence provided"
                        }
                    else:
                        return generate_error_response(f"Unable to parse response content: {content}")
            except Exception as e:
                print(f"JSON repair attempt failed: {str(e)}")
                return generate_error_response(f"Response parsing failed: {str(e)}")

        required_keys = {'cellType', 'confidence', 'evidence'}
        if not all(key in result for key in required_keys):
            return generate_error_response("Response missing required fields")
            
        result['confidence'] = max(0.0, min(1.0, float(result['confidence'])))
        
        result['cellType'] = str(result['cellType'])
        result['evidence'] = str(result['evidence'])
        
        return result
            
    except requests.exceptions.RequestException as req_error:
        print(f"Request error: {req_error}")
        return generate_error_response(f"API request failed: {str(req_error)}")
    except Exception as e:
        print(f"Unexpected error: {e}")
        return generate_error_response(f"Unexpected error: {str(e)}")