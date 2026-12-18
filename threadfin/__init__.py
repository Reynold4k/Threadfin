"""Threadfin: clone-level representation and inference for single-cell and spatial V(D)J repertoires.

Quick start
-----------
>>> import threadfin as tf
>>> result = tf.run(adata, bcr="filtered_contig_annotations.csv",
...                 donor_key="donor", sample_key="sample")
>>> print(result.summary())

Spatial V(D)J quick start
-------------------------
>>> sp_res = tf.sp.run_spatial(adata, clone_key="clone_id", section_key="section")
>>> print(sp_res["colocalization"])

Namespaces
----------
``tf.run`` / ``tf.read_bcr``   one-call single-cell analysis and BCR reader
``tf.sp``                      spatial V(D)J biology (co-localization, 3D persistence, tissue bridges)
``tf.tl``                      individual analysis steps, trajectories, and profile interpretability
``tf.pp``                      preprocessing (receptor-blind embedding & reference projection)
``tf.pl``                      publication-ready figures
``tf.sim``                     simulated repertoires with known ground truth

Legacy v3 functions (``clonotype_recluster``, ``joint_embedding``, ...) remain
importable for backward compatibility.
"""

from . import export, interpret, phylo, plotting, pp, reclustering, simulate, spatial, tl, trajectory
from .dandelion import define_clones_dandelion, read_contigs
from .api import ThreadfinResult, read_bcr, run
from .density import DensityResult, StateDensityModel
from .clones import define_clones
from .io import attach_bcr, build_clone_key, read_10x_vdj, read_airr

pl = plotting
sim = simulate
sp = spatial

from ._utils import check_neighbour_stack as _check_neighbour_stack  # noqa: E402

_check_neighbour_stack()  # warns when scanpy cannot read the installed pynndescent's neighbour graphs

# v3 API, kept for backward compatibility
from . import clones, metrics, migration, programs, sequence, specificity  # noqa: E402
from .bcrgraph import bcr_similarity_graph  # noqa: E402
from .core import bcr_reclustering, clonal_pseudotime, clone_centroids, clonotype_recluster  # noqa: E402
from .integrate import integration_diagnostics, joint_embedding  # noqa: E402
from .migration import clone_distribution, expansion_index, migration_index, transition_index  # noqa: E402
from .programs import community_markers, community_score  # noqa: E402
from .reclustering import reclustering_presets  # noqa: E402
from .specificity import annotate_specificity, specificity_enrichment  # noqa: E402

__version__ = "1.0.0"
__all__ = [
    "ThreadfinResult",
    "DensityResult",
    "StateDensityModel",
    "attach_bcr",
    "build_clone_key",
    "define_clones",
    "define_clones_dandelion",
    "export",
    "interpret",
    "phylo",
    "pl",
    "pp",
    "read_10x_vdj",
    "read_airr",
    "read_bcr",
    "reclustering",
    "reclustering_presets",
    "run",
    "sim",
    "sp",
    "spatial",
    "tl",
    "trajectory",
    # v3 (legacy)
    "annotate_specificity",
    "bcr_reclustering",
    "bcr_similarity_graph",
    "clonal_pseudotime",
    "clone_centroids",
    "clone_distribution",
    "clones",
    "clonotype_recluster",
    "community_markers",
    "community_score",
    "expansion_index",
    "integration_diagnostics",
    "joint_embedding",
    "metrics",
    "migration",
    "migration_index",
    "plotting",
    "programs",
    "sequence",
    "specificity",
    "specificity_enrichment",
    "transition_index",
]
