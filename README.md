# birch-analysis

Rotation project in the Knight Lab, Fall 2026.
 
Analysis of the microbiome of Birch Aquarium (Scripps Institution of Oceanography) tank systems, as part of the Minderoo ocean-microbiome project. Compares aquarium tank water to itself (intra-aquarium) and to real seawater, and compares a reference-based relative-abundance method (sylph) against an absolute-quantification method built from MAG assembly.
 
**Core question:** does the aquarium microbiome mimic its source ocean environment, and is that driven more by the fauna/flora living in a tank or by the engineered water system it's plumbed into? Separately: does absolute-quantification data add information that relative-abundance data loses, and does MAG-based absolute quant outperform reference-based alignment at detecting taxa missing from standard databases?
 
## Status
 
Exploratory / in progress. In `absolute-quant-analysis.ipynb`, the MAG-tree work (Section 9 onward) and the final narrative synthesis (Section 12) are not finished. Two samples (`MD1000`, `MD1001`) are flagged `dna_extracted=False` in metadata but have nonzero counts in the abs-quant table. This hasn't been resolved.
 
## Results
 
- **Tank water system, not tank biology, is the main driver of intra-aquarium community structure.** `host_richness_bin` (the original fauna/flora hypothesis) is a significant but weak driver (PERMANOVA on weighted UniFrac, p=0.019, R²≈0.08). `tank_source` (which water loop a tank is plumbed into) is a far stronger driver (p=0.0001, R²=0.36–0.48 depending on how many systems are compared).
- **Aquarium water diverges from the real seawater it's sourced from.** La Jolla tanks vs. real La Jolla seawater (Adams/Bowman samples): PERMANOVA R²=0.41, p=0.0001, with PERMDISP non-significant (p=0.16) — a clean compositional difference, not a dispersion artifact. Pacific Northwest tanks vs. Monterey Wharf seawater show a similar centroid shift (R²=0.41, p=0.0003), but PERMDISP is also significant here (p=0.0008), so some of that separation may reflect a spread difference rather than a pure shift — a weaker, more ambiguous result than the La Jolla comparison.
- **Abs-quant's larger raw feature count is mostly strain-level redundancy, not new taxonomic breadth.** 18,618 abs-quant bins collapse to only 1,223 unique genera, versus 10,049 sylph features collapsing to 2,366 genera. A handful of genera absorb huge numbers of bins (top genus `Luminiphilus` = 419 bins; median is 2 bins/genus).
- **Total absolute biomass differs significantly across tank systems** (Kruskal-Wallis, p=0.009) — a fact relative-abundance data cannot represent at all, since it's renormalized to 100% per sample. Importance of abundance quantitative data.
- **A small number of taxa show genuine (non-artifactual) abs-vs-relative disagreement.** Of ~470 species tested, only 2 (*Aquipseudomonas protegens*, *Sphingomonas sp000797515*) show a real disagreement between methods that survives a CLR-transform check for compositional artifacts. Both correlate with total community biomass, consistent with their relative abundance appearing to drop simply because something else in the tank bloomed — not because they actually declined.

- TODO -- fix this section
- **Abs-quant does not detect taxa that sylph misses** Comparing species detected by each method, abs-quant finds zero species that sylph misses entirely, for both bacteria (sylph uniquely detects 791 species) and archaea (sylph uniquely detects 106). The premise that MAG assembly would reveal taxa absent from standard reference databases is not supported by this dataset; if anything, the reference-based method is more sensitive here.
- Alpha diversity differs systematically between methods: abs-quant shows higher richness (chao1/observed OTUs: 426 vs. 401, paired Wilcoxon p=0.013) but lower evenness (Pielou's e: 0.64 vs. 0.69, p=0.0014) than relative abundance — consistent with the redundancy point above (a few blooming genera get split into many strain-level bins).
 
See **Status** below and in-notebook TODOs for what's still preliminary (in particular, everything downstream of Section 9 in `absolute-quant-analysis.ipynb`).
 
## Data
 
61 samples from Birch Aquarium, each tagged with:
- **`tank_source`**: the water system a tank is plumbed into (Warm Water Loop, La Jolla, Pacific Northwest, Raw, Ozonated Raw, Gulf System, Chilled Raw/PNW) — an engineering/plumbing label, not a biological one.
- **`host_richness`** / **`host_richness_bin`**: number of animal/plant species living in that tank (low/mid/high tercile), derived from Birch's eDNA organism inventory (`birch_edna_tank_organisms_long.tsv`, `birch_edna_unique_organisms.tsv`).
 
Two profiling methods are used on (overlapping, but not identical) sets of these samples:
- **Relative abundance**: shotgun metagenomic reads profiled with [sylph](https://github.com/bluenote-1337/sylph) against a GTDB reference database (`feature-table.biom`, `bac120_metadata.tsv.gz`).
- **Absolute quantification**: per-sample MAG assembly, binned and taxonomically classified against GTDB, scaled to cells/L (`mindaroo_y1_report_602_samples_..._cell_counts_per_liter_combined_birch_aquarium.biom`).
 
Seawater comparison sets (not from Birch) are pulled in from the broader Minderoo 602-sample set:
- **Adams/Bowman** La Jolla seawater (real-ocean reference for the La Jolla tank system)
- **Monterey Wharf / Monterey Bay (offshore)** seawater (real-ocean reference for the Pacific Northwest tank system)
 
Large reference files (biom tables, GTDB taxonomy/tree, raw metadata) live on the lab filesystem rather than being committed here. Small derived tables this analysis produces (e.g. `total_cells_per_L.tsv`, `relative_shannons_metric.tsv`, `per_tank_top_taxa.tsv`) are written out alongside the notebooks.
 
## Notebooks
 
- **`emma-birch.ipynb`** — Builds the merged sample metadata file (`metadata_full.tsv`) by joining Birch's raw study metadata, derived sample categories, and the tank-level organism inventory; also preps/filters the sylph BIOM table to the sample set that has usable metadata. Run this first — later notebooks depend on its output.
- **`sylph-birch-analysis.ipynb`** — Relative-abundance (sylph) analysis of the 61 Birch samples on their own: maps sylph features onto the GTDB bacterial reference tree, computes weighted/unweighted UniFrac, and tests whether `host_richness_bin` or `tank_source` structure the community (PERMANOVA/PERMDISP), plus top-taxa and ANCOM-BC2 differential-abundance plots between tank sources.
- **`birch-ocean-comparison.ipynb`** — Extends the relative-abundance analysis to include real seawater samples (Adams/Bowman and Monterey Wharf), to test whether aquarium tank water resembles the actual ocean water it's sourced from. Builds the combined UniFrac distance matrices, PCoA plots, and cross-group ANCOM-BC2/similarity comparisons used for the aquarium-vs-seawater results.
- **`absolute-quant-analysis.ipynb`** — The main abs-quant vs. relative-abundance comparison, and the biggest/most complete notebook. Walks through: sample-alignment QC, taxonomy collapse of MAG bins to genus/species, alpha and beta diversity on both tables, per-species correlation between the two methods (with a CLR-based check for compositional artifacts vs. real disagreement), MAG-tree coverage and placement, and detection overlap between the two methods. Numbered sections (1–12) track an informal checklist; see in-notebook TODOs for what's still open.
- **`birch-tank-figures.ipynb`** — Builds a heatmap overlay on Birch's actual exhibit floor map, coloring each tank/system by a chosen metric (total cells/L, Shannon diversity, or relative abundance of a specific taxon). Useful as an orienting figure — ties statistical results back to physical tank layout.
