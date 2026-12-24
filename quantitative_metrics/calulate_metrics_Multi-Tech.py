from pathlib import Path
import pandas as pd
Path('./metric').mkdir(exist_ok=True)
from metrics import compute_cell_type_matching_metrics,compute_batch_diversity_metrics,compute_balanced_metrics,load_reference_metadata
models = ["cellfishing","pca","scvi","linearscvi","cellblast","scfoundation","scgpt","scimilarity","uce","geneformer","scmulan","cellplm"]
for dataset in ['Arterial-RCA','Arterial-Aortia','Limb-Embryo']:
    for cross in ["st_sc"]:
        all_result_df = dict()
        for model in models:
            res_dir = Path(f'../data/{dataset}/{cross}/{model}')
            if not (res_dir / 'cell_type.csv').exists():
                alt_dir = Path(f'../data/{dataset}/{model}/{cross}')
                if (alt_dir / 'cell_type.csv').exists():
                    res_dir = alt_dir
                else:
                    continue
            method_df = dict()
            celltype = pd.read_csv(res_dir / 'cell_type.csv')    
            method = pd.read_csv(res_dir / 'batch.csv')
            reference_labels, reference_batches = load_reference_metadata(
                (res_dir / 'batch.csv').with_name('reference_obs.csv'), 'cell_type', 'batch')
            query = celltype['Query']
            query_method = method['Query']
            del celltype['Query']
            if 'Unnamed: 0' in celltype.columns:
                del celltype['Unnamed: 0']
            del method['Query']
            if 'Unnamed: 0' in method.columns:
                del method['Unnamed: 0']
            
            for k in [50]:
                ct_metrics = compute_cell_type_matching_metrics(list(query), celltype.values[:,0:k],k, reference_labels=reference_labels)
                print("ct_metrics")
                batch_metrics = compute_batch_diversity_metrics(list(query), celltype.values[:,0:k], method.values[:,0:k], alpha=0.5, k=k, reference_labels=reference_labels, reference_batches=reference_batches)
                print("batch_metrics")
                balanced_metrics = compute_balanced_metrics(list(query), celltype.values[:,0:k],k, reference_labels=reference_labels)
                print("balanced_metrics")
                combined_metrics = {**ct_metrics, **batch_metrics, **balanced_metrics}
                method_df['method_top_' + str(k)] = combined_metrics
            method_df_mean = pd.DataFrame(method_df).mean(axis=1)
            all_result_df[model] = method_df_mean
        if all_result_df:
            all_result_df = pd.DataFrame(all_result_df)
            all_result_df.to_csv(f"./metric/result_all_metric_{dataset}_{cross}_l2_norm_top_50.csv")
