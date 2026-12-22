using HDF5
using SparseArrays
using CellFishing

ref_path = length(ARGS) >= 1 ? ARGS[1] : "../../data/Limb-Embryo/sc_hindlimb.h5ad"
qry_path = length(ARGS) >= 2 ? ARGS[2] : "../../data/Limb-Embryo/st_hindlimb.h5ad"
out_dir  = length(ARGS) >= 3 ? ARGS[3] : "../../data/Limb-Embryo/cellfishing/st_sc"
mkpath(out_dir)

function read_var_names(grp)
    if haskey(grp, "feature_name")
        fn = grp["feature_name"]
        if isa(fn, HDF5.Group) && haskey(fn, "categories") && haskey(fn, "codes")
            cats = string.(read(fn["categories"]))
            codes = read(fn["codes"])
            return [uppercase(cats[c + 1]) for c in codes]
        else
            return uppercase.(string.(read(fn)))
        end
    end
    for k in ("_index", "gene_ids", "index")
        if haskey(grp, k)
            return uppercase.(string.(read(grp[k])))
        end
    end
    error("Could not find gene names in var group")
end

function read_h5ad_counts(path)
    h5open(path, "r") do fid
        obs_grp = fid["obs"]
        cellnames = haskey(obs_grp, "_index") ? string.(read(obs_grp["_index"])) : string.(read(obs_grp["index"]))
        var_names = read_var_names(fid["var"])
        n_cells = length(cellnames)
        n_genes = length(var_names)

        # Prefer raw integer counts if X is non-integer (e.g. log1p floats) and raw/X matches var_names
        use_raw = false
        x_grp = fid["X"]
        if isa(x_grp, HDF5.Group)
            sample_vals = read(x_grp["data"])[1:min(100, length(x_grp["data"]))]
        else
            sample_vals = vec(read(x_grp)[:, 1:min(5, size(x_grp, 2))])
        end
        is_int = all(v -> isapprox(v, round(v); atol=1e-4), sample_vals)

        qc_var_set = Set(var_names)
        if !is_int && haskey(fid, "raw") && haskey(fid["raw"], "X") && haskey(fid["raw"], "var")
            x_grp = fid["raw"]["X"]
            var_names = read_var_names(fid["raw"]["var"])
            n_genes = length(var_names)
            use_raw = true
        end

        if isa(x_grp, HDF5.Group)
            indptr = Int.(read(x_grp["indptr"]))
            indices = Int.(read(x_grp["indices"]))
            vals = Float64.(read(x_grp["data"]))
            int_vals = (!is_int && !use_raw) ? round.(Int, max.(expm1.(vals), 0.0)) : round.(Int, max.(vals, 0.0))
            # AnnData CSR (n_cells x n_genes) -> CSC (n_genes x n_cells), strictly sorting rowval per column
            # (SciPy CSR can store unsorted indices, which breaks Julia SparseMatrixCSC row-slicing!)
            colptr = indptr .+ 1
            rowval = indices .+ 1
            for j in 1:n_cells
                s = colptr[j]; e = colptr[j+1] - 1
                if e > s
                    rv = @view rowval[s:e]
                    if !issorted(rv)
                        perm = sortperm(rv)
                        rv .= rv[perm]
                        nv = @view int_vals[s:e]
                        nv .= nv[perm]
                    end
                end
            end
            mat_gc = SparseMatrixCSC(n_genes, n_cells, colptr, rowval, int_vals)
        else
            raw_mat = Float64.(read(x_grp))
            if size(raw_mat, 1) == n_cells && size(raw_mat, 2) == n_genes
                raw_mat = permutedims(raw_mat)
            end
            int_mat = (!is_int && !use_raw) ? round.(Int, max.(expm1.(raw_mat), 0.0)) : round.(Int, max.(raw_mat, 0.0))
            mat_gc = sparse(int_mat)
        end
        if use_raw
            keep_qc = [i for (i, g) in enumerate(var_names) if g in qc_var_set]
            if length(keep_qc) >= 100
                mat_gc = mat_gc[keep_qc, :]
                var_names = var_names[keep_qc]
            end
        end
        return mat_gc, var_names, cellnames
    end
end

ref_mat, ref_genes, ref_cells = read_h5ad_counts(ref_path)
qry_mat, qry_genes, qry_cells = read_h5ad_counts(qry_path)

# Align genes by shared uppercase gene symbols (O(N), deduplicating first occurrence)
ref_map = Dict{String, Int}()
for (i, g) in enumerate(ref_genes)
    haskey(ref_map, g) || (ref_map[g] = i)
end
qry_map = Dict{String, Int}()
for (i, g) in enumerate(qry_genes)
    haskey(qry_map, g) || (qry_map[g] = i)
end
seen = Set{String}()
shared_genes = String[]
for g in ref_genes
    if haskey(qry_map, g) && !(g in seen)
        push!(seen, g)
        push!(shared_genes, g)
    end
end
ref_idx = [ref_map[g] for g in shared_genes]
qry_idx = [qry_map[g] for g in shared_genes]
println("Aligned shared genes: ", length(shared_genes), " (ref=", length(ref_genes), ", qry=", length(qry_genes), ")")

ref_aligned = Matrix{Int}(ref_mat[ref_idx, :])
qry_aligned = Matrix{Int}(qry_mat[qry_idx, :])
featurenames = shared_genes
min_cells = max(10, div(size(ref_aligned, 2), 200))
nz_mask = vec(sum(ref_aligned .> 0, dims=2)) .>= min_cells
if sum(nz_mask) >= 500
    println("Filtered ultra-sparse genes (>=", min_cells, " ref cells): ", sum(nz_mask), " / ", length(nz_mask))
    ref_aligned = ref_aligned[nz_mask, :]
    qry_aligned = qry_aligned[nz_mask, :]
    featurenames = featurenames[nz_mask]
end

features = CellFishing.selectfeatures(ref_aligned, featurenames)
# Guard against any ref or query cell having zero counts across selected features (which causes 0/0 NaN in normalize!)
ref_sel_zero = any(vec(sum(ref_aligned[features.selected, :], dims=1)) .== 0)
qry_sel_zero = any(vec(sum(qry_aligned[features.selected, :], dims=1)) .== 0)
if ref_sel_zero || qry_sel_zero
    println("Relaxing feature selection to all expressed shared genes (ref_zero=", ref_sel_zero, ", qry_zero=", qry_sel_zero, ")")
    features.selected .= true
end
println("ref_aligned min_colsum=", minimum(sum(ref_aligned, dims=1)), " qry_aligned min_colsum=", minimum(sum(qry_aligned, dims=1)), " n_sel=", sum(features.selected))
database = CellFishing.CellIndex(ref_aligned, features, metadata=ref_cells, randomize=false)

for k in [100]
  neighbors = CellFishing.findneighbors(k, qry_aligned, featurenames, database)

  open(joinpath(out_dir, string("neighbors_index_", k, ".tsv")), "w") do file
      println(file, join(["cell"; string.("n", 1:k)], '\t'))
      for j in 1:length(qry_cells)
          print(file, qry_cells[j])
          for i in 1:k
              print(file, '\t', database.metadata[neighbors.indexes[i,j]])
          end
          println(file)
      end
  end
end
