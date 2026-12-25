"""Pipeline integrity & regression tests: python -m unittest discover -s tests -v."""
import ast
import csv
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Forbidden machine-local or personal path patterns outside this test file.
FORBIDDEN_PATH_PATTERNS = (
    "/workspace/",
    "/Users/",
    "/home/",
    "/mnt/nas/",
    "/research/",
    "/croot/",
    "/opt/conda/",
    "/ailab/",
    "file:///",
)


class PipelineIntegrityTests(unittest.TestCase):
    def test_shell_scripts_syntax_and_no_duplicate_models(self):
        scripts_dir = ROOT / "scripts"
        sh_files = sorted(scripts_dir.glob("*_retrieval.sh"))
        self.assertGreaterEqual(len(sh_files), 10)
        for sh in sh_files:
            res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Syntax error in {sh.name}: {res.stderr}")
            text = sh.read_text()
            self.assertIn("set -euo pipefail", text, f"Missing strict mode in {sh.name}")
            if sh.name not in ("COVID_retrieval.sh", "Ionoctye_retrieval.sh"):
                self.assertIn("scfoundation", text, f"Missing scfoundation in {sh.name}")
                for line in text.splitlines():
                    if line.strip().startswith("for "):
                        tokens = [t.strip('"') for t in line.split()]
                        self.assertLessEqual(tokens.count("scimilarity"), 1, f"Duplicate scimilarity in {sh.name}: {line}")

    def test_all_scripts_and_environments_bash_syntax_and_lf(self):
        for sub in ("scripts", "scripts/figures", "scripts/reproduce", "environments"):
            for sh in sorted((ROOT / sub).glob("*.sh")):
                raw = sh.read_bytes()
                self.assertNotIn(b"\r", raw, f"CRLF line ending found in {sh.relative_to(ROOT)}")
                res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"Syntax error in {sh.relative_to(ROOT)}: {res.stderr}")
                text = raw.decode("utf-8")
                if sh.name != "Retrieval_Template.sh":
                    self.assertIn("set -euo pipefail", text, f"Missing strict mode in {sh.relative_to(ROOT)}")
        for txt in sorted((ROOT / "environments").glob("*.txt")):
            self.assertNotIn(b"\r", txt.read_bytes(), f"CRLF line ending found in {txt.relative_to(ROOT)}")

    def test_metric_drivers_no_casing_or_nicheformer_bugs(self):
        qm_dir = ROOT / "quantitative_metrics"
        for py in sorted(qm_dir.glob("calulate_metrics_*.py")):
            text = py.read_text()
            ast.parse(text)
            self.assertNotIn("scMulan", text, f"Wrong scMulan casing in {py.name}")
            self.assertNotIn("nicheformer", text, f"Unlisted nicheformer in {py.name}")
            self.assertIn("scmulan", text, f"Missing scmulan in {py.name}")

    def test_no_hardcoded_personal_paths_across_repo(self):
        scan_dirs = (
            "scripts",
            "retrieval",
            "quantitative_metrics",
            "model_inference",
            "r2_benchmarks",
            "downstream_analysis",
            "in_house_data",
            "environments",
        )
        for sub in scan_dirs:
            base = ROOT / sub
            if not base.exists():
                continue
            for path in base.rglob("*"):
                if path.is_file() and path.suffix in (".py", ".sh", ".jl", ".txt", ".ipynb") and "__pycache__" not in path.parts:
                    text = path.read_text(errors="ignore")
                    for bad in FORBIDDEN_PATH_PATTERNS:
                        self.assertNotIn(bad, text, f"Hardcoded path {bad!r} found in {path.relative_to(ROOT)}")

    def test_model_inference_figures_and_r2_scripts_compile(self):
        for sub in ("model_inference", "r2_benchmarks", "scripts/figures", "scripts/aggregation"):
            py_files = sorted((ROOT / sub).rglob("*.py"))
            self.assertGreater(len(py_files), 0, f"No Python scripts found in {sub}")
            for py in py_files:
                if "__pycache__" in py.parts:
                    continue
                ast.parse(py.read_text(), filename=str(py))

    def test_per_subpanel_figure_scripts_and_source_data_present(self):
        expected_scripts = (
            "scripts/figures/fig2/fig2a_dataset_bars.py",
            "scripts/figures/fig2/fig2b_overall_boxplots.py",
            "scripts/figures/fig3/fig3b_top100_recall.py",
            "scripts/figures/fig3/fig3c_critical_difference.py",
            "scripts/figures/fig3/fig3d_consistency_heatmap.py",
            "scripts/figures/fig3/fig3e_deg_proportions.py",
            "scripts/figures/fig4/fig4c_auroc_benchmarks.py",
            "scripts/figures/fig4/fig4d_wilcoxon_heatmap.py",
            "scripts/figures/fig5/fig5a_abundance_corr.py",
            "scripts/figures/fig5/fig5b_abundance_tertiles.py",
            "scripts/figures/fig5/fig5c_protocol_variance.py",
            "scripts/figures/fig5/fig5d_sciplex_umap.py",
            "scripts/figures/fig5/fig5f_compress_adapt_acc.py",
            "scripts/figures/fig5/fig5g_compress_adapt_div.py",
            "scripts/figures/fig5/fig5h_compress_adapt_fair.py",
            "scripts/figures/fig5/fig5i_finetune_acc_3d.py",
            "scripts/figures/fig5/fig5j_finetune_div_3d.py",
            "scripts/figures/fig5/fig5k_finetune_fair_3d.py",
            "scripts/figures/fig6/fig6b_inhouse_accuracy.py",
            "scripts/figures/fig6/fig6c_100m_neuron_dist.py",
            "scripts/figures/fig6/fig6e_embedding_time.py",
            "scripts/figures/fig6/fig6f_faiss_100m_time.py",
            "scripts/figures/fig6/fig6g_spatial_sim_1m.py",
            "scripts/figures/fig6/fig6h_novel_volcano.py",
            "scripts/figures/fig6/fig6i_novel_pathways.py",
            "scripts/figures/fig6/fig6j_spatial_sim_100m.py",
            "r2_benchmarks/figures/figr3_major2_diagnostics.py",
            "r2_benchmarks/figures/figr5_minor4_diversity.py",
        )
        for rel in expected_scripts:
            self.assertTrue((ROOT / rel).is_file(), f"Missing per-subpanel script: {rel}")

        expected_csvs = (
            "results/source_data/fig2/fig2_benchmark_8ds_12methods.csv",
            "results/source_data/fig3/fig3bc_top100_recall.csv",
            "results/source_data/fig3/fig3d_deg_overlap.csv",
            "results/source_data/fig3/fig3d_marker_overlap.csv",
            "results/source_data/fig4/fig4c_PBMC_auroc.csv",
            "results/source_data/fig4/fig4c_COVID_auroc.csv",
            "results/source_data/fig4/fig4c_Pancreas_auroc.csv",
            "results/source_data/fig4/fig4c_Ionocyte_auroc.csv",
            "results/source_data/fig4/fig4d_PBMC_p_raw_matrix.csv",
            "results/source_data/fig4/fig4d_Pancreas_p_raw_matrix.csv",
            "results/source_data/fig5/fig5a_abundance_map_corr.csv",
            "results/source_data/fig5/fig5b_abundance_tertiles_map.csv",
            "results/source_data/fig5/fig5c_protocol_variance.csv",
            "results/source_data/fig5/fig5f_compress_adapt_acc.csv",
            "results/source_data/fig5/fig5g_compress_adapt_div.csv",
            "results/source_data/fig5/fig5h_compress_adapt_fair.csv",
            "results/source_data/fig5/fig5i_scgpt_finetune_acc.csv",
            "results/source_data/fig5/fig5j_scgpt_finetune_div.csv",
            "results/source_data/fig5/fig5k_scgpt_finetune_fair_gini.csv",
            "results/source_data/fig6/fig6b_inhouse_sc_acc.csv",
            "results/source_data/fig6/fig6b_inhouse_st_acc.csv",
            "results/source_data/fig6/fig6c_100m_neuron_sc.csv",
            "results/source_data/fig6/fig6c_100m_neuron_st.csv",
            "results/source_data/fig6/fig6e_embedding_time_scale.csv",
            "results/source_data/fig6/fig6f_faiss_build_search_time.csv",
            "results/source_data/fig6/fig6h_novel_group_deg.csv",
            "results/source_data/fig6/fig6i_hypergeometric_scimilarity.csv",
        )
        for rel in expected_csvs:
            p = ROOT / rel
            self.assertTrue(p.is_file() and p.stat().st_size > 20, f"Missing or empty source CSV: {rel}")

    def test_bundled_fig2_source_data_complete(self):
        src = ROOT / "results/source_data/major2/fig2_benchmark_8ds_12methods.csv"
        self.assertTrue(src.is_file(), f"Missing bundled source data: {src}")
        with src.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 96, "Expected exactly 8 datasets x 12 methods = 96 rows")
        datasets = {r["dataset"] for r in rows}
        methods = {r["method"] for r in rows}
        self.assertEqual(len(datasets), 8)
        self.assertEqual(len(methods), 12)

    def test_reproduce_benchmark_synthetic_exact(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import reproduce_benchmark as rb
        rng = np.random.default_rng(42)
        ref_emb = np.vstack([
            rng.normal(0.0, 0.05, size=(60, 8)) + np.eye(8)[0] * 3.0,
            rng.normal(0.0, 0.05, size=(60, 8)) + np.eye(8)[1] * 3.0,
        ]).astype(np.float32)
        qry_emb = np.vstack([
            rng.normal(0.0, 0.05, size=(20, 8)) + np.eye(8)[0] * 3.0,
            rng.normal(0.0, 0.05, size=(20, 8)) + np.eye(8)[1] * 3.0,
        ]).astype(np.float32)
        ref_ct = np.array(["A"] * 60 + ["B"] * 60)
        ref_ba = np.array(["b1", "b2"] * 60)
        qry_ct = np.array(["A"] * 20 + ["B"] * 20)

        I = rb.search_top_k(ref_emb, qry_emb, k=10, backend="exact")
        res = rb.evaluate_official_metrics(qry_ct, ref_ct[I], ref_ba[I], ref_ct, ref_ba, k=10)
        self.assertAlmostEqual(res["accuracy_composite"], 1.0, places=4)
        self.assertAlmostEqual(rb.exact_random_baseline(qry_ct, ref_ct), 0.5, places=6)

    def test_docs_structure_and_conf_valid(self):
        rtd = ROOT / ".readthedocs.yaml"
        docs = ROOT / "docs"
        self.assertTrue(rtd.is_file(), "Missing .readthedocs.yaml")
        self.assertTrue((docs / "conf.py").is_file(), "Missing docs/conf.py")
        self.assertTrue((docs / "requirements.txt").is_file(), "Missing docs/requirements.txt")
        self.assertTrue((docs / "_static" / "scretrieval.png").is_file(), "Missing docs/_static/scretrieval.png")
        ast.parse((docs / "conf.py").read_text(), filename="docs/conf.py")
        expected_pages = (
            "index.md",
            "getting_started/installation.md",
            "getting_started/quickstart.md",
            "benchmark/datasets.md",
            "benchmark/methods.md",
            "benchmark/metrics.md",
            "reproducibility/end_to_end.md",
            "reproducibility/figures.md",
            "reproducibility/figure2/index.md",
            "reproducibility/figure2/fig2a.md",
            "reproducibility/figure2/fig2b.md",
            "reproducibility/figure3/index.md",
            "reproducibility/figure3/fig3b.md",
            "reproducibility/figure3/fig3c.md",
            "reproducibility/figure3/fig3d.md",
            "reproducibility/figure3/fig3e.md",
            "reproducibility/figure4/index.md",
            "reproducibility/figure4/fig4c.md",
            "reproducibility/figure4/fig4d.md",
            "reproducibility/figure5/index.md",
            "reproducibility/figure5/fig5a.md",
            "reproducibility/figure5/fig5b.md",
            "reproducibility/figure5/fig5c.md",
            "reproducibility/figure5/fig5d.md",
            "reproducibility/figure5/fig5f.md",
            "reproducibility/figure5/fig5g.md",
            "reproducibility/figure5/fig5h.md",
            "reproducibility/figure5/fig5i.md",
            "reproducibility/figure5/fig5j.md",
            "reproducibility/figure5/fig5k.md",
            "reproducibility/figure6/index.md",
            "reproducibility/figure6/fig6b.md",
            "reproducibility/figure6/fig6c.md",
            "reproducibility/figure6/fig6e.md",
            "reproducibility/figure6/fig6f.md",
            "reproducibility/figure6/fig6g.md",
            "reproducibility/figure6/fig6h.md",
            "reproducibility/figure6/fig6i.md",
            "reproducibility/figure6/fig6j.md",
            "reproducibility/supplementary/index.md",
            "reproducibility/supplementary/supp_s01_s03.md",
            "reproducibility/supplementary/supp_s04.md",
            "reproducibility/supplementary/supp_s05_s06.md",
            "reproducibility/supplementary/supp_s11_s13.md",
            "reproducibility/supplementary/supp_s14.md",
            "reproducibility/supplementary/supp_s15.md",
            "reproducibility/supplementary/supp_s16.md",
            "reproducibility/supplementary/supp_s17.md",
            "reproducibility/supplementary/supp_s18_s19.md",
            "reproducibility/supplementary/supp_s20_s21.md",
            "reproducibility/supplementary/supp_s23.md",
            "reproducibility/supplementary/supp_s27.md",
            "reproducibility/supplementary/supp_s28_s29.md",
            "reproducibility/supplementary/supp_r19_novel_ext.md",
            "reproducibility/supplementary/supp_s30_s31.md",
            "reproducibility/supplementary/supp_s32_s33.md",
            "reproducibility/supplementary/supp_s39_s40.md",
            "reproducibility/supplementary/supp_r2_end2end.md",
            "reproducibility/supplementary/supp_r2_merfish.md",
            "reproducibility/supplementary/supp_r2_diversity.md",
            "reproducibility/supplementary/supp_r2_ad_validation.md",
            "reproducibility/r2_validations.md",
            "downstream/tasks.md",
            "cli_reference.md",
        )
        for rel in expected_pages:
            self.assertTrue((docs / rel).is_file(), f"Missing docs page: docs/{rel}")
        repro_pngs = list((docs / "_static" / "reproduced").rglob("*.png"))
        self.assertGreaterEqual(len(repro_pngs), 50, f"Expected >=50 reproduced PNGs in docs/_static/reproduced, found {len(repro_pngs)}")

    def test_all_supp_docs_include_upstream_data_generation(self):
        supp_docs = sorted((ROOT / "docs" / "reproducibility" / "supplementary").glob("supp_*.md"))
        self.assertEqual(len(supp_docs), 21, f"Expected 21 supplementary figure docs, found {len(supp_docs)}")
        for md in supp_docs:
            text = md.read_text()
            self.assertIn(
                "Regenerate Source Data from Raw Inputs",
                text,
                f"Missing upstream data-generation tab in {md.name}",
            )
            self.assertIn(
                "Upstream ",
                text,
                f"Missing expandable upstream source code dropdown in {md.name}",
            )

    def test_fig4_novel_integrity_and_cellfishing_polarity(self):
        # 1. Fig 4c Pancreas must match per-celltype mean of Fig 4d paired inputs (<1e-12)
        with (ROOT / "results/source_data/fig4/fig4c_Pancreas_auroc.csv").open() as f:
            c_rows = list(csv.DictReader(f))
        models = [k for k in c_rows[0] if k != "unit"]
        c_map = {r["unit"]: {m: float(r[m]) for m in models} for r in c_rows}
        with (ROOT / "results/source_data/fig4/fig4d_Pancreas_paired_input.csv").open() as f:
            d_rows = list(csv.DictReader(f))
        grouped = {}
        for r in d_rows:
            u = r["experiment"].split(" | ")[0]
            grouped.setdefault(u, {m: [] for m in models})
            for m in models:
                grouped[u][m].append(float(r[m]))
        for u, mvals in c_map.items():
            for m, v in mvals.items():
                expected = sum(grouped[u][m]) / len(grouped[u][m])
                self.assertAlmostEqual(v, expected, places=10, msg=f"Fig4c Pancreas mismatch at {u}/{m}")

        # 2. PBMC and COVID Fig 4c unit labels must be biological cell types (not numeric placeholders)
        for fn in ("fig4c_PBMC_auroc.csv", "fig4c_COVID_auroc.csv"):
            with (ROOT / "results/source_data/fig4" / fn).open() as f:
                units = [r["unit"] for r in csv.DictReader(f)]
            self.assertTrue(all(not u.replace(".", "", 1).isdigit() for u in units), f"Numeric unit label in {fn}: {units}")

        # 3. aggregate_fig4_novel.top1_auroc must invert CellFishing.jl distance polarity
        sys.path.insert(0, str(ROOT / "scripts" / "aggregation"))
        import aggregate_fig4_novel as af4
        seen_dist = np.array([1.0, 2.0, 3.0])
        unseen_dist = np.array([10.0, 20.0, 30.0])
        self.assertAlmostEqual(af4.top1_auroc(seen_dist, unseen_dist, is_distance=True), 1.0, places=6)

        # 4. Exact S16 rare count (74) and newly integrated S23/S27/S28/S29/R19 tables present
        with (ROOT / "results/source_data/supp/supp_s16efg_rare_summary.csv").open() as f:
            s16_rows = list(csv.DictReader(f))
        self.assertTrue(all(int(r["n_rare_queries"]) == 74 for r in s16_rows))
        for fn in (
            "supp_s23_novel_topk_auroc.csv",
            "supp_s27_novel_fixed_ratios.csv",
            "supp_s28_adaptive_cases.csv",
            "supp_s28_ranked_cells.csv.gz",
            "supp_s29_adaptive_delta_pp.csv",
            "supp_s29_adaptive_model_means.csv",
            "supp_r19_novel_extension_3ds.csv",
        ):
            self.assertTrue((ROOT / "results/source_data/supp" / fn).is_file(), f"Missing {fn}")


if __name__ == "__main__":
    unittest.main()
