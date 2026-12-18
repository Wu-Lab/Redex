import os
import ot
import torch
import random
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from torch.backends import cudnn
from scipy.sparse import issparse
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from sklearn.neighbors import NearestNeighbors 
import pandas as pd





def _tree_neighbors(coords, k, block_size=128):
    """Exact Euclidean search. Resolve tied orders by the original full-row sort."""
    import numpy as np
    import ot
    from scipy.spatial import cKDTree

    if coords.dtype != np.float64 or not np.isfinite(coords).all():
        raise ValueError("Expected finite float64 coordinates")
    tree = cKDTree(coords)
    n = len(coords)
    out = np.empty((n, k), dtype=np.intp)
    fallback = 0
    for start in range(0, n, 8192):
        stop = min(n, start + 8192)
        distance, index = tree.query(coords[start:stop], k=min(n, k + 2), eps=0)
        out[start:stop] = index[:, 1:k + 1]
        # Guard also against rounding in the original norm/dot-product distance.
        scale = np.max(np.abs(coords[start:stop]), axis=1) + distance[:, -1]
        bound = 128 * np.finfo(float).eps * np.maximum(1, scale ** 2)
        ambiguous = (np.diff(distance ** 2, axis=1) <= bound[:, None]).any(axis=1)
        ambiguous |= index[:, 0] != np.arange(start, stop)
        for i in np.flatnonzero(ambiguous) + start:
            row = ot.dist(coords[i:i + 1], coords, metric="euclidean")[0]
            row[i] = 0
            out[i] = row.argsort()[1:k + 1]
            fallback += 1
    print(f"Exact KNN: k={k}, rows={n}, legacy tie/roundoff fallbacks={fallback}", flush=True)
    return out


def _ordered_neighbors(coords, k, block_size=128):
    """Keep the original full argsort, including its behavior under ties."""
    n_spots = len(coords)
    if not 1 <= k < n_spots or block_size < 1:
        raise ValueError("Expected 1 <= k < n_spots and a positive block size")
    if n_spots >= 10000 and coords.dtype == np.float64:
        return _tree_neighbors(coords, k)
    ordered = np.empty((n_spots, k), dtype=np.intp)
    for start in range(0, n_spots, block_size):
        stop = min(start + block_size, n_spots)
        distances = ot.dist(coords[start:stop], coords, metric="euclidean")
        # POT zeroes the diagonal when the legacy call receives the same object.
        distances[np.arange(stop - start), np.arange(start, stop)] = 0
        for spot, row in enumerate(distances, start):
            ordered[spot] = row.argsort()[1 : k + 1]
    return ordered


def _store_graph(adata, x, y):
    shape = (adata.n_obs, adata.n_obs)
    directed = sp.csr_matrix((np.ones(len(y)), (x, y)), shape=shape)
    directed.data.fill(1)
    symmetric = directed.maximum(directed.T).tocsr()
    symmetric.sort_indices()
    adata.obsm['graph_neigh'] = directed
    adata.obsm['adj'] = symmetric


def construct_interaction(adata, n_neighbors=3):
    """Build the original symmetric graph without storing pairwise distances."""
    neighbors = _ordered_neighbors(adata.obsm['spatial'], n_neighbors)
    _store_graph(adata, np.repeat(np.arange(adata.n_obs), n_neighbors), neighbors.ravel())


def construct_interaction_KNN(adata, n_neighbors=3):
    position = adata.obsm['spatial']
    n_spot = position.shape[0]
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1).fit(position)  
    _ , indices = nbrs.kneighbors(position)
    x = indices[:, 0].repeat(n_neighbors)
    y = indices[:, 1:].flatten()
    _store_graph(adata, x, y)
    print('Graph constructed!')   




def min_max_scale(data, feature_range=(0, 1)):
    if issparse(data):
        data = data.toarray()
    min_val = np.min(data, axis=0)
    max_val = np.max(data, axis=0)
    diff = max_val - min_val  
    scale = np.zeros_like(diff)
    scale[diff != 0] = (feature_range[1] - feature_range[0]) / diff[diff != 0]
    
    scaled_data = scale * (data - min_val) + feature_range[0]
    scaled_data[:, diff == 0] = feature_range[0]
    
    if isinstance(data, csr_matrix):
        scaled_data = csr_matrix(scaled_data)
        
    return scaled_data

# def preprocess(adata,dataset_name,gene_path):
#     sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
#     sc.pp.normalize_total(adata, target_sum=1e4)
#     sc.pp.log1p(adata)
#     sc.pp.scale(adata, zero_center=False, max_value=10)
#     #adata.X = min_max_scale(adata.X)
#     print('preprocess  gene use seuratv3-3000')

def preprocess(adata, dataset_name,gene_path):
    # 根据 dataset_name 动态构建 CSV 文件的路径
    #file_path = f'D:/Users/jtyu/新建文件夹/NEW MODEL WITH NEW GENE COMBINE/SVG/results/{dataset_name}/three_top_rg-results_df.csv'
    #file_path= os.path.join(gene_path, 'SPARX.csv')
    #file_path= os.path.join(gene_path, 'PI.csv')
   # file_path= os.path.join(gene_path, 'SPA.csv')
    file_path= os.path.join(gene_path, 'three_top_rg-results_df.csv')
    # 读取 CSV 文件中的基因列表
    gene_list_df = pd.read_csv(file_path)
    # 假设 CSV 文件中包含一个名为 'Gene' 的列，包含了基因名
    gene_list = gene_list_df['Gene'].values[:3000]  # 获取前3000个基因名
    #gene_list = gene_list_df['Gene'].values[:100]  # 获取前3000个基因名
   # gene_list = gene_list_df['gene_name'].values[:500]  # 获取前3000个基因名
    #gene_list = gene_list_df['gene'].values[:500]  # 获取前3000个基因名
    # 设置这些基因为高变异基因
    adata.var['highly_variable'] = adata.var_names.isin(gene_list)
    # 标准的预处理步骤
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    adata.X = min_max_scale(adata.X)
    print(f'processed {dataset_name} our gene 3000')







def get_feature(adata, deconvolution=False):
    if deconvolution:
       adata_Vars = adata
    else:   
       adata_Vars =  adata[:, adata.var['highly_variable']]
       
    if isinstance(adata_Vars.X, csc_matrix) or isinstance(adata_Vars.X, csr_matrix):
       feat = adata_Vars.X.toarray()[:, ]
    else:
       feat = adata_Vars.X[:, ] 
    
    adata.obsm['feat'] = feat
      
    

    
def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    return adj.toarray()

def preprocess_adj(adj):
    """Preprocessing of adjacency matrix for simple GCN model and conversion to tuple representation."""
    adj_normalized = normalize_adj(adj)+np.eye(adj.shape[0])
    return adj_normalized 



def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 
    
    
