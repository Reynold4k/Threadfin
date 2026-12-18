"""Tests for Threadfin v1.0.0: hybrid ORF+mean representation, spatial V(D)J (tf.sp),
geodesic trajectories, feature interpretability, and v1.0 plotting helpers.
"""

from __future__ import annotations

import anndata
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import threadfin as tf


def _make_bridging_adata(seed: int = 0) -> anndata.AnnData:
    """Synthetic AnnData with pure GC, pure ASC, and bimodal GC+ASC bridging clones."""
    rng = np.random.default_rng(seed)
    rows, clones, donors, samples, states = [], [], [], [], []
    # Two donors, two samples per donor
    for d_idx in range(2):
        donor = f"D{d_idx}"
        for s_idx in range(2):
            sample = f"{donor}_S{s_idx}"
            # 12 pure GC clones at (-4, 0, ...)
            for k in range(12):
                cid = f"{sample}_GC_{k}"
                n = int(rng.integers(3, 8))
                x = rng.normal(loc=[-4.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.6, size=(n, 6))
                rows.append(x)
                clones += [cid] * n
                donors += [donor] * n
                samples += [sample] * n
                states += ["GC"] * n
            # 12 pure ASC clones at (+4, 0, ...)
            for k in range(12):
                cid = f"{sample}_ASC_{k}"
                n = int(rng.integers(3, 8))
                x = rng.normal(loc=[4.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.6, size=(n, 6))
                rows.append(x)
                clones += [cid] * n
                donors += [donor] * n
                samples += [sample] * n
                states += ["ASC"] * n
            # 8 intermediate unimodal clones at (0, 0, ...)
            for k in range(8):
                cid = f"{sample}_MID_{k}"
                n = 6
                x = rng.normal(loc=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.5, size=(n, 6))
                rows.append(x)
                clones += [cid] * n
                donors += [donor] * n
                samples += [sample] * n
                states += ["Intermediate"] * n
            # 8 bimodal bridging clones (half GC at -4, half ASC at +4 -> exact same mean 0 as MID!)
            for k in range(8):
                cid = f"{sample}_BRIDGE_{k}"
                x_gc = rng.normal(loc=[-4.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.5, size=(3, 6))
                x_asc = rng.normal(loc=[4.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.5, size=(3, 6))
                rows.append(np.vstack([x_gc, x_asc]))
                clones += [cid] * 6
                donors += [donor] * 6
                samples += [sample] * 6
                states += ["GC"] * 3 + ["ASC"] * 3

    X_emb = np.vstack(rows)
    n_obs = X_emb.shape[0]
    # Gene matrix with clear positive/negative drivers along axis 0 + an IG gene to be masked
    G = np.zeros((n_obs, 12), dtype=np.float32)
    G[:, 0] = np.clip(X_emb[:, 0] + rng.normal(0, 0.3, n_obs), 0, None)   # PRDM1-like (ASC+)
    G[:, 1] = np.clip(X_emb[:, 0] * 0.8 + rng.normal(0, 0.4, n_obs), 0, None)  # XBP1-like
    G[:, 2] = np.clip(-X_emb[:, 0] + rng.normal(0, 0.3, n_obs), 0, None)  # BCL6-like (GC+)
    G[:, 3] = np.clip(-X_emb[:, 0] * 0.8 + rng.normal(0, 0.4, n_obs), 0, None)  # AICDA-like
    G[:, 4:10] = np.clip(rng.normal(1.0, 0.5, (n_obs, 6)), 0, None)
    G[:, 10] = np.clip(X_emb[:, 0] + 4.0, 0, None)  # IGHG1 (receptor gene)
    G[:, 11] = np.clip(rng.normal(2.0, 0.5, n_obs), 0, None)  # IGHM

    var_names = ["PRDM1", "XBP1", "BCL6", "AICDA", "G1", "G2", "G3", "G4", "G5", "G6", "IGHG1", "IGHM"]
    obs = pd.DataFrame({
        "clone_id": clones,
        "donor": donors,
        "sample": samples,
        "state": states,
    }, index=[f"cell_{i}" for i in range(n_obs)])
    ad = anndata.AnnData(X=G, obs=obs, var=pd.DataFrame(index=var_names))
    ad.layers["log_norm"] = G.copy()
    ad.obsm["X_emb"] = X_emb
    return ad


def _make_spatial_adata(seed: int = 42) -> anndata.AnnData:
    """Synthetic two-section spatial V(D)J tissue with follicle (x<0) vs extrafollicular (x>0) zones."""
    rng = np.random.default_rng(seed)
    n_genes = 24
    gene_names = [f"BGENE_{i}" for i in range(18)] + ["IGHG1", "IGHA1", "IGHM", "IGKC", "TRBC1", "NONB_0"]
    rows_counts, obs_rows = [], []

    # 30 shared clones across 2 serial sections + 20 section-specific clones
    clone_specs = []
    for cid in range(50):
        if cid < 20:
            zone, z_x = "Follicle", rng.uniform(-120, -20)
        elif cid < 40:
            zone, z_x = "Extrafollicular", rng.uniform(20, 120)
        else:
            zone, z_x = "Bridging", 0.0
        clone_specs.append((f"sp_cl_{cid}", zone, z_x, rng.uniform(-80, 80)))

    spot_i = 0
    for sec in ("sec_A", "sec_B"):
        for idx, (cid, zone, cx, cy) in enumerate(clone_specs):
            # First 30 clones shared across both sections; rest split
            if idx >= 30 and ((idx % 2 == 0 and sec == "sec_B") or (idx % 2 == 1 and sec == "sec_A")):
                continue
            n_sp = 4 if zone == "Bridging" else 3
            for j in range(n_sp):
                if zone == "Bridging":
                    is_ef = j >= 2
                    sx = rng.uniform(30, 90) if is_ef else rng.uniform(-90, -30)
                    sy = cy + rng.normal(0, 8)
                    comp = "Extrafollicular" if is_ef else "Follicle"
                else:
                    sx = cx + rng.normal(0, 8)
                    sy = cy + rng.normal(0, 8)
                    comp = zone
                # Counts: BGENE_0..8 high in Follicle, BGENE_9..17 high in Extrafollicular
                lam = np.full(n_genes, 1.0)
                if comp == "Follicle":
                    lam[:9] = 14.0
                    lam[9:18] = 1.5
                else:
                    lam[:9] = 1.5
                    lam[9:18] = 14.0
                lam[18:22] = 20.0  # IG counts (must be excluded!)
                counts = rng.poisson(lam).astype(np.float32)
                rows_counts.append(counts)
                obs_rows.append({
                    "spot_id": f"spot_{spot_i}",
                    "clone_id": cid,
                    "section": sec,
                    "x_um": float(sx),
                    "y_um": float(sy),
                    "compartment": comp,
                })
                spot_i += 1

    X = np.vstack(rows_counts)
    obs = pd.DataFrame(obs_rows).set_index("spot_id")
    ad = anndata.AnnData(X=X, obs=obs, var=pd.DataFrame(index=gene_names))
    ad.obsm["spatial"] = obs[["x_um", "y_um"]].to_numpy(dtype=np.float64)
    return ad


def test_hybrid_profile_separates_bridging_clones_and_roundtrips(tmp_path):
    ad = _make_bridging_adata(0)
    tab = tf.tl.clone_profiles(
        ad, clone_key="clone_id", basis="X_emb", context_key="sample", donor_key="donor",
        representation="hybrid", random_state=0, verbose=False,
    )
    assert {"n_cells", "reliability", "state_spread", "bridging_score"} <= set(tab.columns)

    # Bridging clones have much larger state_spread & bridging_score than unimodal MID clones
    mid_mask = tab.index.str.contains("_MID_")
    br_mask = tab.index.str.contains("_BRIDGE_")
    assert tab.loc[br_mask, "state_spread"].median() > 3.0 * tab.loc[mid_mask, "state_spread"].median()
    assert tab.loc[br_mask, "bridging_score"].median() > 3.0 * tab.loc[mid_mask, "bridging_score"].median()

    # In hybrid profile space, BRIDGE clones are well separated from MID clones (unlike pure mean!)
    feats = ad.uns["threadfin"]["profiles"]["features"]
    d_br_mid = np.linalg.norm(feats.loc[br_mask].mean(axis=0) - feats.loc[mid_mask].mean(axis=0))
    d_mid_within = np.linalg.norm(feats.loc[mid_mask] - feats.loc[mid_mask].mean(axis=0), axis=1).mean()
    assert d_br_mid > 2.5 * d_mid_within

    # model_from_adata + h5ad round-trip reproduces exact profiles
    h5 = tmp_path / "hybrid_roundtrip.h5ad"
    ad.write_h5ad(h5)
    ad2 = anndata.read_h5ad(h5)
    model = tf.profiles.model_from_adata(ad2)
    blup, _, _ = model.group_blups(model.clone_codes, len(model.clone_index))
    idx = pd.Index(model.clone_index.astype(str)).get_indexer(feats.index.astype(str))
    feats2 = tf.profiles.project_features(ad2, blup[idx])
    np.testing.assert_allclose(feats2, feats.to_numpy(), rtol=1e-5, atol=1e-5)

    # n_jobs invariance for clone_profiles & clonal_coherence
    ad_p1 = _make_bridging_adata(0)
    ad_p2 = _make_bridging_adata(0)
    tf.tl.clone_profiles(ad_p1, basis="X_emb", context_key="sample", donor_key="donor",
                         representation="hybrid", n_jobs=1, random_state=0, verbose=False)
    tf.tl.clone_profiles(ad_p2, basis="X_emb", context_key="sample", donor_key="donor",
                         representation="hybrid", n_jobs=2, random_state=0, verbose=False)
    np.testing.assert_allclose(
        ad_p1.uns["threadfin"]["profiles"]["features"].to_numpy(),
        ad_p2.uns["threadfin"]["profiles"]["features"].to_numpy(),
        rtol=1e-6, atol=1e-6,
    )
    c1 = tf.tl.clonal_coherence(ad_p1, strata_key="sample", n_perm=50, random_state=0, n_jobs=1, verbose=False)
    c2 = tf.tl.clonal_coherence(ad_p2, strata_key="sample", n_perm=50, random_state=0, n_jobs=2, verbose=False)
    assert c1["icc"] == pytest.approx(c2["icc"])
    assert c1["p_value"] == pytest.approx(c2["p_value"])


def test_explain_profiles_diversity_and_compare_representations(tmp_path):
    ad = _make_bridging_adata(1)
    tf.tl.clone_profiles(ad, basis="X_emb", context_key="sample", donor_key="donor",
                         representation="hybrid", random_state=0, verbose=False)

    exp = tf.tl.explain_profiles(ad, n_axes=3, state_key="state", top_genes=4, verbose=False)
    assert exp["linear_explainability_r2"] > 0.70
    tg = exp["top_genes"]
    assert "IGHG1" not in set(tg["gene"])  # receptor gene masked!
    pc1_genes = set(tg[tg["axis"] == "PC1"]["gene"])
    assert {"PRDM1", "BCL6"} <= pc1_genes
    assert not exp["state_correlations"].empty

    fig_exp = tf.pl.profile_explanation(exp, axis="PC1", top_n=4, save=str(tmp_path / "exp.png"))
    assert (tmp_path / "exp.png").exists()
    assert fig_exp is not None

    ent = tf.tl.clone_diversity(ad, state_key="state", rarefy_n=4, n_resamples=40, verbose=False)
    br_ent = ent[ent.index.str.contains("_BRIDGE_")].median()
    gc_ent = ent[ent.index.str.contains("_GC_")].median()
    assert br_ent > gc_ent + 0.5

    ad.obs["is_asc"] = (ad.obs["state"] == "ASC").astype(float)
    cmp_df = tf.tl.compare_representations(ad, "is_asc", verbose=False)
    assert set(cmp_df["representation"]) == {"hybrid", "kernel", "mean"}
    assert cmp_df.loc[cmp_df["representation"] == "hybrid", "oof_knn_r2"].iloc[0] > 0.80


def test_geodesic_pseudotime_and_branch_dynamics(tmp_path):
    ad = _make_bridging_adata(2)
    tf.tl.clone_profiles(ad, basis="X_emb", context_key="sample", donor_key="donor",
                         representation="hybrid", random_state=0, verbose=False)
    tf.tl.embed_clones(ad, n_neighbors=12, min_dist=0.4, random_state=0, verbose=False)

    tab = ad.uns["threadfin"]["profiles"]["clone_table"]
    # Add mock target increasing from GC -> ASC
    tab["asc_score"] = np.where(tab.index.str.contains("_ASC_"), 1.0,
                                np.where(tab.index.str.contains("_GC_"), 0.0, 0.5))
    root_mask = tab.index.str.contains("_GC_")
    pt = tf.tl.clone_pseudotime(ad, root_mask=root_mask, basis="profiles", k=10, verbose=False)
    assert pt.min() >= 0.0 and pt.max() <= 1.0
    assert pt[tab.index.str.contains("_ASC_")].median() > pt[root_mask].median()

    dyn = tf.tl.branch_dynamics(ad, "geodesic_pseudotime", targets=["asc_score"], n_bins=5, n_boot=100)
    assert dyn["stats"]["rho"].iloc[0] > 0.65
    fig_tr = tf.pl.trajectory_curve(dyn, target="asc_score", save=str(tmp_path / "traj.png"))
    assert (tmp_path / "traj.png").exists()
    assert fig_tr is not None


def test_spatial_vdj_end_to_end_pipeline(tmp_path):
    ad = _make_spatial_adata(42)

    # Test dominant-clone assignment from multi-clone spot table
    rec_rows = []
    for sp_id, cid in zip(ad.obs_names, ad.obs["clone_id"]):
        rec_rows.append({"spot_id": sp_id, "clone_id": cid, "umi": 10})
        rec_rows.append({"spot_id": sp_id, "clone_id": "noise_minor_clone", "umi": 1})
    rec_df = pd.DataFrame(rec_rows)
    ad.obs.drop(columns=["clone_id"], inplace=True)

    panel = [f"BGENE_{i}" for i in range(18)] + ["IGHG1"]  # includes IG gene to verify auto-stripping
    sp_res = tf.sp.run_spatial(
        ad,
        receptor_df=rec_df,
        spot_key="spot_id",
        clone_key="clone_id",
        count_key="umi",
        section_key="section",
        coord_keys=("x_um", "y_um"),
        gene_panel=panel,
        min_panel_umi=5.0,
        compartment_key="compartment",
        representation="hybrid",
        embed_method="umap",
        n_perm_coherence=50,
        n_perm_spatial=200,
        random_state=0,
        verbose=False,
    )
    assert "IGHG1" not in ad.uns["threadfin"]["spatial_embedding"]["panel_genes"]
    assert sp_res["coherence"]["icc"] > 0.3
    assert sp_res["colocalization"]["spearman_rho"] > 0.4
    assert sp_res["colocalization"]["p_value"] < 0.05
    assert sp_res["cross_section"] is not None
    assert sp_res["cross_section"]["spearman_rho"] > 0.5
    assert int(sp_res["bridges"]["is_bridging"].sum()) >= 8

    # Plot spatial clones and spatial bridges
    fig1 = tf.pl.spatial_clones(ad, section_key="section", section="sec_A",
                                save=str(tmp_path / "sp_clones.png"))
    fig2 = tf.pl.spatial_bridges(ad, sp_res["bridges"], section_key="section", section="sec_A",
                                 top_n=4, save=str(tmp_path / "sp_bridges.png"))
    assert (tmp_path / "sp_clones.png").exists()
    assert (tmp_path / "sp_bridges.png").exists()
    assert fig1 is not None and fig2 is not None


def test_run_default_hybrid_and_methods_text():
    ad = _make_bridging_adata(3)
    res = tf.run(ad, clone_key="clone_id", donor_key="donor", sample_key="sample",
                 state_key="state", basis="X_emb", n_perm=40, n_boot=10,
                 map_n_neighbors=12, map_min_dist=0.5, random_state=0, verbose=False)
    assert res.settings["representation"] == "hybrid"
    mtxt = res.methods()
    assert "multi-scale orthogonal random Fourier features" in mtxt
    assert "Yu FX" in mtxt
    assert f"Threadfin {tf.__version__}" in mtxt
