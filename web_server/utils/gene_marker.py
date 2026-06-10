import os
import pandas as pd
from typing import Dict, List, Optional
from collections import defaultdict

# Cell_marker_Seq.xlsx路径
CELLMARKER_FILE = f"/data/singlecell/web_server/static/gene_marker/Cell_marker_All.xlsx"

MATCH_THRESHOLD = 3

def _load_marker_db(filepath: str) -> Dict[str, List[str]]:
    """
    从 CellMarker xlsx 构建 {cell_name: [gene_symbols]} 字典
    只取 Human、Symbol 非空的行
    """
    df = pd.read_excel(filepath)
    df = df[df["species"] == "Human"]
    df = df[df["Symbol"].notna() & (df["Symbol"].str.strip() != "")]
    
    db = defaultdict(set)
    for _, row in df.iterrows():
        cell = str(row["cell_name"]).strip()
        gene = str(row["Symbol"]).strip().upper()
        db[cell].add(gene)
    
    print(f"[marker_db] Loaded {len(db)} cell types from CellMarker "
          f"({sum(len(v) for v in db.values())} total marker entries)")
    return {k: list(v) for k, v in db.items()}


# 模块加载时只读一次，后续请求复用
_MARKER_DB: Optional[Dict[str, List[str]]] = None

def get_marker_db() -> Dict[str, List[str]]:
    global _MARKER_DB
    if _MARKER_DB is None:
        _MARKER_DB = _load_marker_db(CELLMARKER_FILE)
    return _MARKER_DB


def match_cell_type(
    gene_names: List[str],
    threshold: int = MATCH_THRESHOLD
) -> Optional[Dict]:
    """
    用基因名列表与 CellMarker 数据库匹配。
    命中数 >= threshold → 返回结果（method=marker_db）
    否则 → 返回 None，交由 LLM 兜底
    """
    db = get_marker_db()
    gene_set = set(g.upper() for g in gene_names if g and g.strip())

    if not gene_set:
        return None

    best_match = None
    best_count = 0

    for cell_type, markers in db.items():
        matched = gene_set & set(markers)   # markers 已在加载时 upper()
        count = len(matched)
        if count > best_count:
            best_count = count
            best_match = {
                "cellType": cell_type,
                "confidence": round(min(0.97, 0.55 + count * 0.05), 2),
                "evidence": f"Matched {count} marker gene(s) from CellMarker DB: "
                            f"{', '.join(sorted(matched))}",
                "matched_genes": sorted(matched),
                "method": "marker_db"
            }

    if best_match and best_count >= threshold:
        return best_match

    print(f"[marker_db] Best match only hit {best_count} gene(s) "
          f"(threshold={threshold}), falling back to LLM")
    return None