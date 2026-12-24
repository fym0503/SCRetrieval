# Run CellFishing.jl retrieval and export both neighbor indices and estimated
# cosine similarities (used by Supplementary Figure S16 adaptive neighborhood evaluation).
#
# Usage:
#   julia model_inference/cellfishing/run_cellfishing_with_similarities.jl \
#       <ref_csc.h5> <qry_csc.h5> <out_idx.tsv> <out_sim.tsv> [k=50]

using HDF5, SparseArrays, CellFishing, Random

function load_csc(path)
    h5open(path, "r") do f
        indptr = Int64.(read(f["indptr"])) .+ 1
        indices = Int64.(read(f["indices"])) .+ 1
        data = Int32.(read(f["data"]))
        n_cells = Int(read(attributes(f)["n_cells"]))
        n_genes = Int(read(attributes(f)["n_genes"]))
        # Ensure per-column row indices are strictly sorted (HDF5 sparse arrays may be unsorted)
        for j in 1:n_cells
            s = indptr[j]
            e = indptr[j + 1] - 1
            if e > s
                sub_idx = @view indices[s:e]
                if !issorted(sub_idx)
                    p = sortperm(sub_idx)
                    indices[s:e] .= sub_idx[p]
                    data[s:e] .= (@view data[s:e])[p]
                end
            end
        end
        mat = SparseMatrixCSC{Int32, Int64}(n_genes, n_cells, indptr, indices, data)
        genes = String.(read(f["var_names"]))
        cells = String.(read(f["obs_names"]))
        return mat, genes, cells
    end
end

if length(ARGS) < 4
    error("Usage: julia run_cellfishing_with_similarities.jl <ref.h5> <qry.h5> <out_idx.tsv> <out_sim.tsv> [k=50]")
end

ref_h5, qry_h5, out_idx_tsv, out_sim_tsv = ARGS[1], ARGS[2], ARGS[3], ARGS[4]
k = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 50

ref_mat, ref_genes, ref_cells = load_csc(ref_h5)
qry_mat, qry_genes, qry_cells = load_csc(qry_h5)
@assert ref_genes == qry_genes "Reference and query HDF5 feature lists must match."

# Filter low-detection genes with safe fallback if any cell would become all-zero
min_cells = max(10, div(size(ref_mat, 2), 200))
nz_counts = vec(sum(ref_mat .> 0, dims=2))
nz_mask = nz_counts .>= min_cells
if sum(nz_mask) >= 500
    ref_mat = ref_mat[nz_mask, :]
    qry_mat = qry_mat[nz_mask, :]
    ref_genes = ref_genes[nz_mask]
    qry_genes = qry_genes[nz_mask]
end

features = CellFishing.selectfeatures(ref_mat, ref_genes)
ref_sel_zero = any(vec(sum(ref_mat[features.selected, :], dims=1)) .== 0)
qry_sel_zero = any(vec(sum(qry_mat[features.selected, :], dims=1)) .== 0)
if ref_sel_zero || qry_sel_zero
    features.selected .= true
end

db = CellFishing.CellIndex(ref_mat, features, metadata=ref_cells, randomize=false)
neighbors = CellFishing.findneighbors(k, qry_mat, qry_genes, db)
sims = CellFishing.similarities(neighbors, db)

open(out_idx_tsv, "w") do io
    println(io, join(["cell"; string.("n", 1:k)], "\t"))
    for j in 1:size(qry_mat, 2)
        print(io, j - 1)
        for i in 1:k
            print(io, "\t", neighbors.indexes[i, j] - 1)
        end
        println(io)
    end
end

open(out_sim_tsv, "w") do io
    println(io, join(["cell"; string.("s", 1:k)], "\t"))
    for j in 1:size(qry_mat, 2)
        print(io, j - 1)
        for i in 1:k
            print(io, "\t", round(Float64(sims[i, j]), digits=6))
        end
        println(io)
    end
end
println("Wrote CellFishing.jl neighbors & similarities -> ", out_idx_tsv, ", ", out_sim_tsv)
