from geneformer import TranscriptomeTokenizer
import os
import scanpy as sc
from collections import Counter
from geneformer import EmbExtractor
import pandas as pd
import numpy as np
def data_preparation_geneformer(input_adata):
    #tk = TranscriptomeTokenizer({"cell_type": "cell_type", "tissue_general": "organ","donor_id":"donor_id","index":"index"}, nproc=16)
    
    tk = TranscriptomeTokenizer({'cell_type': "celltype","index":"index"}, nproc=16)
    file_name = input_adata.split('/')[-1]
    adata = sc.read(input_adata)
    adata.obs['index'] = list(adata.obs.index)
    #qc = sc.pp.calculate_qc_metrics(adata)
    #adata.obs['n_counts'] = qc[0]['total_counts']
    
    #organ = list(Counter(adata.obs['tissue_general']).keys())[0]
    adata_name = file_name.split('.')[0]
    try: 
        os.mkdir("./model/{}".format(adata_name))
        adata.write("./model/{}/{}".format(adata_name,file_name))   
        tk.tokenize_data("./model/{}".format(adata_name), 
                        "./model/{}".format(adata_name), 
                        "{}".format(adata_name), 
                        file_format="h5ad")
    except OSError as error: 
        print("The h5ad file was already processed")
    
    return "./model/{}/{}.dataset".format(adata_name,adata_name), adata_name,adata
def extract_emb_geneformer(original_index_list,num_classes,output_dir,dataset_path,dataset_organ,output_adata,adata):
    # Note: in Geneformer's EmbExtractor, emb_layer=-1 selects the penultimate
    # transformer hidden layer (hidden_states[-2]), matching Manuscript/Response Table R6.
    embex = EmbExtractor(model_type="Pretrained",
                     max_ncells=1000000,
                     emb_layer=-1,
                     emb_label=["celltype","index"],
                     labels_to_plot=["celltype"],
                     forward_batch_size=10,
                     nproc=10,
                     )
    embs = embex.extract_embs(output_dir,
                            dataset_path,
                            "{}".format(output_dir),
                            "{}".format(dataset_organ))
    embs = pd.DataFrame(embs)
    print(embs)
    embs['index'] = embs['index'].astype("category")
    embs['index'] = embs['index'].cat.set_categories(original_index_list)
    embs = embs.sort_values(["index"])
    embs.index = original_index_list
    embs.columns = [str(i) for i in embs.columns]
    print(embs)
    # Retained as iloc[:, :-3] for exact backward parity with precomputed 511-dim
    # benchmark embeddings (emb_label appends 2 label columns at the end).
    npy_output = embs.iloc[:,:-3].to_numpy()
    np.save(output_adata,npy_output)
