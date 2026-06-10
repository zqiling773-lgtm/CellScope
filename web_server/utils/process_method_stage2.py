import argparse
import csv
from pathlib import Path
import random
from flask import app
import numpy as np 
import scipy.sparse as sp
import os
from sklearn import metrics
from sklearn.metrics import silhouette_score,adjusted_rand_score,normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
import warnings
from scprotein import *
from sklearn.impute import KNNImputer
import anndata as ad
# import magic
import magic.magic as mg
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA  
from harmony import harmonize
import scanorama
import anndata as ad
import anndata
import scanpy as sc
from bbknn import bbknn
import numpy as np
from utils.scprotein_stage1 import process_with_scprotein_stage1
from config.paths import PathConfig
warnings.filterwarnings('ignore')
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

parser = argparse.ArgumentParser()

parser.add_argument("--use_trained_scPROTEIN", type=bool, default=False, help='if use trained scPROTEIN model')
parser.add_argument("--stage1", type=bool, default=False, help='if scPROTEIN starts from stage1')
parser.add_argument("--learning_rate", type=float, default=1e-3, help='learning rate')
parser.add_argument("--num_hidden", type=int, default=400, help='hidden dimension') 
parser.add_argument("--num_proj_hidden", type=int, default=256, help='dimension of projection head')
parser.add_argument("--activation", type=str, default='prelu', help='activation function') 
parser.add_argument("--num_layers", type=int, default=2, help='num of GCN layers')
parser.add_argument("--num_protos", type=int, default=2, help='num of prototypes')
parser.add_argument("--num_changed_edges", type=int, default=10, help='num of added/removed edges')
parser.add_argument("--topology_denoising", type=bool, default=False, help='if scPROTEIN uses topology denoising')
parser.add_argument("--drop_edge_rate_1", type=float, default=0.2, help='dropedge rate for view1')
parser.add_argument("--drop_edge_rate_2", type=float, default=0.4, help='dropedge rate for view2')
parser.add_argument("--drop_feature_rate_1", type=float, default=0.4, help='mask_feature rate for view1')
parser.add_argument("--drop_feature_rate_2", type=float, default=0.2, help='mask_feature rate for view2')
parser.add_argument("--alpha", type=float, default=0.05, help='balance factor')
parser.add_argument("--tau", type=float, default=0.4, help='temperature coefficient')
parser.add_argument("--weight_decay", type=float, default=0.00001, help='weight_decay')
parser.add_argument("--num_epochs", type=int, default=500, help='Number of epochs.')
parser.add_argument("--seed", type=int, default=39788, help='Random seed.') 
parser.add_argument("--threshold", type=float, default=0.15, help='threshold of graph construct')
parser.add_argument("--feature_preprocess", type=bool, default=True, help='feature preprocess')
args = parser.parse_args()
setup_seed(args.seed)
activation = nn.PReLU() if args.activation == 'prelu' else F.relu

def process_scprotein(features):
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    data = graph_generation(features, args.threshold, args.feature_preprocess).to(device)
    torch.cuda.empty_cache()
    encoder = Encoder(data.num_features, args.num_hidden, activation, k=args.num_layers).to(device)
    model = Model(encoder, args.num_hidden, args.num_proj_hidden, args.tau).to(device)
    scPROTEIN = scPROTEIN_learning(model,device, data, args.drop_feature_rate_1,args.drop_feature_rate_2,args.drop_edge_rate_1,args.drop_edge_rate_2,
                    args.learning_rate, args.weight_decay, args.num_protos, args.topology_denoising, args.num_epochs, args.alpha, args.num_changed_edges,args.seed)
    scPROTEIN.train()
    embedding = scPROTEIN.embedding_generation()
    print(embedding.shape)
    
    return embedding
def process_knn_combat(batch_label, features):
    imputer = KNNImputer(n_neighbors=5) 
    features = imputer.fit_transform(features)
    cell_nums, protein_nums = features.shape[0], features.shape[1]
    cell_name = list(range(cell_nums))
    protein_name = list(range(protein_nums))
    var = pd.DataFrame(index = protein_name)
    obs = pd.DataFrame(index = cell_name)
    adata = ad.AnnData(features,obs=obs,var=var)
    adata.obs['batch'] = list(batch_label)

    combat_data = adata.copy()
    sc.pp.combat(combat_data)
    features_combat = combat_data.X
    print(features_combat.shape)
    print(features_combat)
    return features_combat
def process_magic(features):
    # magic_operator = mg.MAGIC()
    # features_magic = magic_operator.fit_transform(features)
    # print(features_magic.shape)
    
    # return features_magic
        # 1. 转成 DataFrame，保证列名/索引不影响
    features_df = pd.DataFrame(features)

    # 2. 强制所有列为数值型，无法转换的变 NaN
    features_df = features_df.apply(pd.to_numeric, errors='coerce')

    # 3. 填充 NaN 为 0
    features_df = features_df.fillna(0.0)

    # 4. 打印检查
    print("MAGIC input shape:", features_df.shape)
    print("MAGIC input dtypes:\n", features_df.dtypes)

    # 5. 运行 MAGIC
    magic_operator = mg.MAGIC()
    features_magic = magic_operator.fit_transform(features_df)

    print("MAGIC completed, output shape:", features_magic.shape)
    return features_magic

def process_harmony(batch_label, features):
    batch_labels_pd = pd.DataFrame(batch_label,columns=['batch_labels'])
    pca = PCA(n_components = 50)
    features_pca = pca.fit_transform(features)
    features_harmony = harmonize(features_pca, batch_labels_pd, batch_key = 'batch_labels')
    print(features_harmony.shape)
    return features_harmony

def process_autoclass(features):
    import sys
    AUTOCLASS_PATH = PathConfig.get_path('autoclass')
    sys.path.append(AUTOCLASS_PATH) 
    from AutoClass.AutoClass import AutoClassImpute
    X = features
    res = AutoClassImpute(X,cellwise_norm=False,log1p=False,num_cluster = [3,4,5])
    features_autoclass = res['imp'] 
    return features_autoclass

def process_scanorama(batch_label, features):
    features = features.astype(float)
    adata_raw = ad.AnnData(features)
    adata_raw.obs['batch_label'] = pd.Categorical(batch_label)
    
    batches = adata_raw.obs['batch_label'].cat.categories.tolist()
    alldata = []
    for batch in batches:
        alldata.append(adata_raw[adata_raw.obs['batch_label'] == batch,])

    scanorama.integrate_scanpy(alldata)

    corrected = scanorama.correct_scanpy(alldata, dimred = 50, sigma = 15)
    scanorama_int = [ad.obsm['X_scanorama'] for ad in corrected]

    all_s = np.concatenate(scanorama_int)
    print(all_s.shape)
    return all_s

def process_bbknn(batch_label, features):
    adata = anndata.AnnData(features)
    adata.obs['batch'] = list(batch_label)
    pca = PCA(n_components=50)
    adata.obsm['X_pca'] = pca.fit_transform(adata.X)
    pca = PCA(n_components=50)
    adata.obsm['X_pca'] = pca.fit_transform(adata.X)
    bbknn(adata,batch_key='batch',
        use_rep='X_pca',
        neighbors_within_batch=3,
        n_pcs=50,
        copy=True
    )
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    features_bbknn = adata.obsm['X_umap'] 
    return features_bbknn

def process_csv(uuid,hand,intial_file_path):
    feature_file = pd.read_csv(intial_file_path)
    task_info = {}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
    with open(PathConfig.get_path('test_csv_file'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['uuid'] == uuid:
                task_info = row
                break
    if not task_info:
        raise ValueError(f"没有找到与 uuid {uuid} 对应的任务信息")
        print("error task_info")
    if hand == "Fill Missing Values with Zero":

        feature_fill = feature_file.fillna(0.)
        features = feature_fill.groupby('protein').sum()
        proteins_all = list(features.index)
        features = np.array(features.values)
        features = np.delete(features,0,axis=1)
        
    else:
        num_epochs = int(task_info['epochNumber'])
        learning_rate = float(task_info['learningRate'])
        batch_size = int(task_info['batchSize'])
        npy_path = process_with_scprotein_stage1(uuid, intial_file_path,num_epochs,learning_rate, batch_size)
        if os.path.exists(npy_path):
            peptide_uncertainty = np.load(npy_path)
        else:
            raise Exception('-----error-----')

        feature_fill = feature_file.fillna(0.)
        proteins_all = list(pd.unique(feature_fill['protein']))
        features_all = feature_fill.values[:,2:]
        weighted_protein_feature_all = []

        # obtain the uncertainty-guided protein-level data
        for i in proteins_all:
            protein_index = feature_fill[(feature_fill.protein==i)].index.tolist()
            peptide_uncertainty_subset = peptide_uncertainty[protein_index,:]
            peptide_scores = 1./peptide_uncertainty_subset
            peptide_features_subset = features_all[protein_index,:]

            weighted_peptide_features_subset = np.multiply(peptide_features_subset, peptide_scores)
            weighted_protein_feature = np.sum(weighted_peptide_features_subset, axis=0)
            weighted_protein_feature_all.append(weighted_protein_feature)
        
        features = np.array(weighted_protein_feature_all)
    batch_label = np.zeros(features.shape[1])

    cell_list = feature_file.columns.tolist()[2:]
    df = pd.DataFrame(features, index=proteins_all, columns=cell_list )
    feature_dir = Path(PathConfig.get_path('feature'))
    df.to_csv(feature_dir /f'{uuid}.csv',index_label='protein') 

    return batch_label, features.T

def process_method(method, uuid, batch_label,features):
    if method == 'SCPROTEIN':
        embedding = process_scprotein(features)
    elif method == 'MAGIC':
        embedding = process_magic(features)
    elif method == 'KNN-combat':
        embedding = process_knn_combat(batch_label, features)
    elif method == 'BBKNN':
        embedding = process_bbknn(batch_label, features)
    elif method == 'Harmony':
        embedding = process_harmony(batch_label, features)
    elif method == 'AutoClass':
        embedding = process_autoclass(features)
    elif method == 'Scanorama':
        embedding = process_scanorama(batch_label, features)
    else:
        return {'message': '不支持的方法', 'status': 'error'}
    result_dir = Path(PathConfig.get_path('result'))
    embedding_path = result_dir/f'{uuid}.npy'
    np.save(embedding_path, embedding)
    print("Embedding saved to:", embedding_path)
    return embedding_path
    
                    

    
