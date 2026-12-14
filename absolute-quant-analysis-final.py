import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import biom
from biom.util import biom_open
import skbio
from skbio import DNA, TreeNode
from skbio.diversity import alpha_diversity, beta_diversity
from skbio.stats.composition import clr, closure, multi_replace
from skbio.stats.distance import permanova, permdisp
from skbio.stats.ordination import pcoa
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import kendalltau, spearmanr
import re
from importlib.util import find_spec

# read in files
birch_metadata = pd.read_csv("/home/jokirkland/scripts/knight_lab_tools/jupyter_notebooks/16188_20260928_cleaned_study-specific.tsv", sep="\t")
derived_categories_for_metadata = pd.read_csv("/home/eclift/birch-data/derived_categories_for_metadata_birch_aquarium.tsv", sep="\t")
derived_categories_for_metadata = derived_categories_for_metadata.drop(columns='sample_name')

biom_table = biom.load_table("/home/jokirkland/scripts/knight_lab_tools/jupyter_notebooks/sylph_merged_species_fixed_birch_aquarium.biom")
biom_table2 = biom.load_table("/home/eclift/birch-data/mindaroo_y1_report_602_samples_20260928_cell_counts_per_liter_combined_birch_aquarium.biom")
# biom_table2 = absolute counts (cells per liter), but only covers ~5% of the
# data -- only the bins with complete/near-complete MAG assemblies get a
# count here, so it's a small, high-confidence subset rather than the full
# community. biom_table = sylph's relative abundance against a reference db
# (broader coverage, but no absolute scale).

# tank data
long_tank_metadata = pd.read_csv("/home/eclift/birch-data/birch_edna_tank_organisms_long.tsv", sep="\t")
tank_metadata = pd.read_csv("/home/eclift/birch-data/birch_edna_unique_organisms.tsv", sep="\t")
BASE = "/home/eclift/birch-analysis"

# map quant ids to full metadata
quant_ids_metadata = pd.read_csv("/home/eclift/birch-analysis/production_biosample_ledger_birch_aquarium.csv", sep=",")
meta_with_hosts = pd.read_csv("/home/eclift/birch-analysis/birch_metadata_with_hosts.tsv", sep="\t")

# aligning biom_table2 to the metadata
final_meta = pd.merge(meta_with_hosts, quant_ids_metadata, left_on='full_sample_name', right_on='old_sample_name', how='outer')

quant_biom_ids = biom_table2.ids(axis='sample')
quant_biom_ids_dict = {name: name.replace('_other.fastq.gz', '') for name in quant_biom_ids}
biom_table2 = biom_table2.update_ids(quant_biom_ids_dict, axis='sample')
quant_biom_ids = biom_table2.ids(axis='sample')

# before any filtering to samples-with-metadata happens
raw_biom2_sample_ids = set(quant_biom_ids)

final_meta_filtered = final_meta[final_meta['biosample_accession'].notna()].copy()
final_meta_filtered = final_meta_filtered.rename(columns={'id': 'biosample_accession'})

quant_metadata_ids = set(final_meta_filtered['biosample_accession'])
quant_intersection = list(set(quant_biom_ids).intersection(quant_metadata_ids))
quant_filtered_biom = biom_table2.filter(quant_intersection, axis='sample', inplace=False)
quant_filtered_biom.remove_empty()

with biom_open('quant_filtered.biom', 'w') as f:
    quant_filtered_biom.to_hdf5(f, 'quant filtered to samples with metadata')

# sample IDs that survived the metadata-intersection filter above
quant_filtered_biom_ids = set(quant_filtered_biom.ids(axis='sample'))
final_meta_filtered = final_meta_filtered[final_meta_filtered['biosample_accession'].isin(set(quant_filtered_biom.ids(axis='sample')))].copy()
final_meta_filtered.to_csv('final_meta_filtered.tsv', sep='\t', index=False)

# load in gtdb taxonomy calls for the abs-quant bins
gtdb_qiime = pd.read_csv("/home/jokirkland/repos/minderoo-proteomics-ml/data/raw/metagenomics/gtdbtk_taxonomy_qiime.tsv", sep="\t")

print("qiime columns:", gtdb_qiime.columns.tolist())
print("qiime shape:", gtdb_qiime.shape)
id_col_qiime = "Feature ID" if "Feature ID" in gtdb_qiime.columns else gtdb_qiime.columns[0]
print("Sample qiime IDs:", gtdb_qiime[id_col_qiime].head(10).tolist())

# raw bin-level absolute count table: samples x bins
df2_bins_raw = biom_table2.to_dataframe(dense=True).T
print(df2_bins_raw.shape, "samples x bins (raw, before metadata intersection)")
meta_hosts = pd.read_csv(f"{BASE}/final_meta_filtered.tsv", sep="\t", index_col="biosample_accession")

# metadata's sample-ID set, independent of df2
meta_hosts_ids = set(meta_hosts.index)
shared_ids = df2_bins_raw.index.intersection(meta_hosts.index)
print(f"{len(shared_ids)} of {df2_bins_raw.shape[0]} biom_table2 samples have metadata")
df2_bins = df2_bins_raw.loc[shared_ids]
meta2 = meta_hosts.loc[shared_ids].copy()

def parse_level(classification, prefix, sep=";"):
    # parses a GTDB-style taxonomy string, e.g. "d__Bacteria;..."
    for part in classification.split(sep):
        part = part.strip()
        if part.startswith(prefix):
            val = part[len(prefix):].strip()
            return val if val else None
    return None

gtdb_qiime["genus"] = gtdb_qiime["Taxon"].apply(lambda t: parse_level(t, "g__"))
gtdb_qiime["species"] = gtdb_qiime["Taxon"].apply(lambda t: parse_level(t, "s__"))
gtdb_qiime["family"] = gtdb_qiime["Taxon"].apply(lambda t: parse_level(t, "f__"))

print(f"Genus resolved: {gtdb_qiime['genus'].notna().sum()} / {len(gtdb_qiime)}")
print(f"Species resolved: {gtdb_qiime['species'].notna().sum()} / {len(gtdb_qiime)}")
print(f"Family resolved: {gtdb_qiime['family'].notna().sum()} / {len(gtdb_qiime)}")

# genus-level collapse label: fall back to family rather than dropping the bin
gtdb_qiime["collapse_level_genus"] = gtdb_qiime["genus"].fillna(
    gtdb_qiime["family"].apply(lambda f: f"f__{f}_unresolved_genus" if pd.notna(f) else None)
)

# species-level collapse label: species -> genus-unresolved -> family-unresolved
# THIS is the canonical species label df2_species is built from below --
# do not redefine this column anywhere else in the notebook (see Section 10).
gtdb_qiime["collapse_level_species"] = gtdb_qiime["species"].fillna(
    gtdb_qiime["genus"].apply(lambda g: f"g__{g}_unresolved_species" if pd.notna(g) else None)
).fillna(
    gtdb_qiime["family"].apply(lambda f: f"f__{f}_unresolved_species" if pd.notna(f) else None)
)

def collapse_counts(df, bin_to_taxon, label):
    # collapse a bin-level count table to a taxon-level one via a bin->taxon map
    col_taxon = pd.Series({col: bin_to_taxon.get(col) for col in df.columns}).dropna()
    print(f"{df.shape[1] - len(col_taxon)} of {df.shape[1]} bins had no usable classification (dropped)")
    df_classified = df[col_taxon.index]
    df_collapsed = df_classified.T.groupby(col_taxon).sum().T
    df_collapsed = df_collapsed.loc[:, (df_collapsed > 0).any(axis=0)]
    print(df_collapsed.shape, f"samples x collapsed {label}")
    return df_collapsed, col_taxon

bin_to_taxon_genus = dict(zip(gtdb_qiime["Feature ID"], gtdb_qiime["collapse_level_genus"]))
bin_to_taxon_species = dict(zip(gtdb_qiime["Feature ID"], gtdb_qiime["collapse_level_species"]))

df2_genus, col_taxon_genus = collapse_counts(df2_bins, bin_to_taxon_genus, "genera")
df2_species, col_taxon_species = collapse_counts(df2_bins, bin_to_taxon_species, "species")

# df2_genus is the table the rest of the notebook calls "df2" at genus level
# df2_species is its species-level counterpart

print("=== 4a. Sample alignment trace (pre-intersection sets) ===")
print(f"Raw biom_table2 samples:              {len(raw_biom2_sample_ids)}")
print(f"...surviving metadata-ledger join:     {len(quant_filtered_biom_ids)}")
print(f"meta_hosts (final_meta_filtered) ids:  {len(meta_hosts_ids)}")
print(f"df2_bins (post shared_ids) samples:    {df2_bins.shape[0]}")

print("\nDropped going from raw biom_table2 -> metadata-ledger join:")
print(raw_biom2_sample_ids - quant_filtered_biom_ids)

print("\nIn the ledger-joined set but missing from meta_hosts "
      "(i.e. dropped when final_meta_filtered.tsv was written/reloaded):")
print(quant_filtered_biom_ids - meta_hosts_ids)

print("\nIn meta_hosts but never had a biom_table2 record at all:")
print(meta_hosts_ids - raw_biom2_sample_ids)

# sample-specific check: did this one survive each stage, and where did it fall out?
sample_id = "SAMEA123412786"
print(f"\n{sample_id}:")
print(f"  in raw biom_table2:         {sample_id in raw_biom2_sample_ids}")
print(f"  in ledger-joined set:       {sample_id in quant_filtered_biom_ids}")
print(f"  in meta_hosts:              {sample_id in meta_hosts_ids}")
print(f"  in df2_bins (final table):  {sample_id in df2_bins.index}")

# case/whitespace mismatch check across whichever stage shows a gap above
for name_a, set_a, name_b, set_b in [
    ("raw biom_table2", raw_biom2_sample_ids, "ledger-joined", quant_filtered_biom_ids),
    ("ledger-joined", quant_filtered_biom_ids, "meta_hosts", meta_hosts_ids),
]:
    only_a = set_a - set_b
    only_b = set_b - set_a
    if only_a or only_b:
        norm_a = {s.strip().lower(): s for s in set_a}
        norm_b = {s.strip().lower(): s for s in set_b}
        near = set(norm_a) & set(norm_b)
        mismatches = {norm_a[k]: norm_b[k] for k in near if norm_a[k] != norm_b[k]}
        if mismatches:
            print(f"\nPossible case/whitespace mismatches between {name_a} and {name_b}:")
            for a, b in mismatches.items():
                print(f"  '{a}' vs '{b}'")

md_label_col = "sample-id"
suspect_labels = ["MD1000", "MD1001"]

print(f"meta2['{md_label_col}'] preview:")
print(meta2[md_label_col].head())

suspect_rows = meta2[meta2[md_label_col].isin(suspect_labels)]
print(f"\n{len(suspect_rows)} metadata row(s) matched {suspect_labels}:")
print(suspect_rows[[md_label_col, "dna_extracted"]])

# check for duplicate/conflicting metadata rows under the same label
for label in suspect_labels:
    dupes = meta2[meta2[md_label_col] == label]
    print(f"\n{label}: {len(dupes)} matching row(s)")
    if len(dupes) > 1:
        print(dupes)

suspect_ids = suspect_rows.index.tolist()
print(f"\nResolved biosample IDs for {suspect_labels}: {suspect_ids}")

print("\n=== Sequence presence + profile shape for the suspect samples ===")
for s in suspect_ids:
    in_df2 = s in df2_bins.index
    total_count = df2_bins.loc[s].sum() if in_df2 else None
    dna_extracted = meta2.loc[s, "dna_extracted"] if s in meta2.index else None
    print(f"{s}: dna_extracted={dna_extracted}, in df2_bins={in_df2}, total raw bin counts={total_count}")
    if in_df2 and total_count == 0:
        print("  -> all-zero counts: genuinely empty/failed, not a join artifact. Exclude explicitly downstream.")
    elif in_df2 and dna_extracted is False:
        row = df2_bins.loc[s]
        nonzero = (row > 0).sum()
        top_frac = row.max() / row.sum() if row.sum() > 0 else None
        print(f"  -> dna_extracted=False but counts are nonzero (nonzero_bins={nonzero}, "
              f"top single bin fraction={top_frac}). Investigate -- see below.")

# is dna_extracted=False a one-off anomaly for these two, or a systematic labeling
# convention affecting many samples? (decides whether this is "exclude 2 samples"
# or "the whole False-labeled cohort needs a methods footnote")
false_extracted = meta2[meta2["dna_extracted"] == False]
false_but_present = [s for s in false_extracted.index if s in df2_bins.index]
print(f"\ndna_extracted=False total: {len(false_extracted)}; "
      f"of which present in df2_bins anyway: {len(false_but_present)}")
if false_but_present:
    print(false_but_present)

# any other status/flag columns that clarify what dna_extracted actually governs?
flag_cols = [c for c in meta2.columns if any(
    kw in c.lower() for kw in ["extract", "sequenc", "status", "qc", "pass", "fail"]
)]
print(f"\nOther status/flag-like columns in meta2: {flag_cols}")

# compare the two suspects against a few known-good samples, for reference
good_ids = [s for s in meta2[meta2["dna_extracted"] == True].index if s in df2_bins.index][:5]
print("\nFor comparison, 5 known dna_extracted=True samples:")
for s in good_ids:
    row = df2_bins.loc[s]
    nonzero = (row > 0).sum()
    top_frac = row.max() / row.sum() if row.sum() > 0 else None
    print(f"{s}: total={row.sum():.0f}, nonzero_bins={nonzero}, top single bin fraction={top_frac:.3f}")

bins_per_genus = (
    gtdb_qiime.dropna(subset=["genus"])
    .groupby("genus")["Feature ID"]
    .nunique()
    .sort_values(ascending=False)
)

print("=== 4c. Bins per collapsed genus (abs-quant) ===")
print(f"Total genera with >=1 bin: {len(bins_per_genus)}")
print(f"Max bins mapped to a single genus: {bins_per_genus.max()}")
print(f"Median bins per genus: {bins_per_genus.median()}")
print("\nTop 10 genera by bin count (candidates for the 'redundancy' explanation):")
print(bins_per_genus.head(10))

fig, ax = plt.subplots(figsize=(8, 4))
plt.plot(range(1, len(bins_per_genus) + 1), bins_per_genus.values, marker=".", linestyle="none")
plt.yscale("log")
plt.title("Bins per genus (abs-quant), log scale")
plt.xlabel("Genus rank")
plt.ylabel("# bins (log scale)")
plt.tight_layout()
plt.show()

print(f"\nGenera with only 1 bin: {(bins_per_genus == 1).sum()} / {len(bins_per_genus)}")
print(f"Genera with >=5 bins: {(bins_per_genus >= 5).sum()}")
print(f"Genera with >=10 bins: {(bins_per_genus >= 10).sum()}")
# If a small top-N absorbs most of the raw-bin surplus over sylph's unique-genus
# count, that's the direct confirmation the checklist asks for.

# Categorize genera by number of MAG bins
bin_categories = pd.cut(
    bins_per_genus,
    bins=[0, 1, 4, 9, float("inf")],
    labels=["1 bin", "2–4 bins", "5–9 bins", "10+ bins"]
)

# Count genera in each category
category_counts = bin_categories.value_counts().reindex(
    ["1 bin", "2–4 bins", "5–9 bins", "10+ bins"]
)

# Plot
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    category_counts.index.astype(str),
    category_counts.values,
    color="steelblue",
    edgecolor="black"
)

# Add counts above bars
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2,
        height,
        str(int(height)),
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_title("Number of MAG Bins per Genus", fontsize=14)
ax.set_xlabel("Number of MAG bins")
ax.set_ylabel("Number of genera")

plt.tight_layout()
plt.show()

print(category_counts)
print(f"\nTotal genera: {category_counts.sum()}")

# Count unique MAG bins per species
#bins_per_species = (
#    gtdb_qiime.dropna(subset=["collapse_level_species"])
#    .groupby("collapse_level_species")["Feature ID"]
#    .nunique()
#    .sort_values(ascending=False)
#)

gtdb_species = set(
    gtdb_qiime["collapse_level_species"].dropna()
)

# Species detected in absolute quantification
abs_species = set(df2_species.columns)

bins_per_species = (
    gtdb_qiime[
        gtdb_qiime["collapse_level_species"].isin(abs_species)
    ]
    .dropna(subset=["collapse_level_species"])
    .groupby("collapse_level_species")["Feature ID"]
    .nunique()
    .sort_values(ascending=False)
)

print("=== MAG bins per species (abs-quant) ===")
print(f"Total species with >=1 bin: {len(bins_per_species)}")
print(f"Max bins mapped to a single species: {bins_per_species.max()}")
print(f"Median bins per species: {bins_per_species.median()}")

# Categorize species by number of MAG bins
bin_categories = pd.cut(
    bins_per_species,
    bins=[0, 1, 4, 9, float("inf")],
    labels=["1 bin", "2–4 bins", "5–9 bins", "10+ bins"]
)

# Count species in each category
category_counts = bin_categories.value_counts().reindex(
    ["1 bin", "2–4 bins", "5–9 bins", "10+ bins"]
)

# Plot
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    category_counts.index.astype(str),
    category_counts.values,
    color="steelblue",
    edgecolor="black"
)

# Add counts above bars
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2,
        height,
        str(int(height)),
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_title("Number of MAG Bins per Species", fontsize=14)
ax.set_xlabel("Number of MAG bins")
ax.set_ylabel("Number of species")

plt.tight_layout()
plt.show()

print("\nSpecies distribution:")
print(category_counts)

print(f"\nSpecies with only 1 bin: {(bins_per_species == 1).sum()}")
print(f"Species with >=5 bins: {(bins_per_species >= 5).sum()}")
print(f"Species with >=10 bins: {(bins_per_species >= 10).sum()}")

rel_df_raw = biom_table.to_dataframe(dense=True).T   # samples x sylph features (lineage strings)

# genus-level parse
rel_df_genus = rel_df_raw.copy()
rel_df_genus.columns = [parse_level(c, "g__", sep="|") for c in rel_df_genus.columns]
rel_df_genus = rel_df_genus.loc[:, rel_df_genus.columns.notna()]
rel_df_genus = rel_df_genus.T.groupby(rel_df_genus.columns).sum().T

# species-level parse (bring sylph to the same resolution as abs-quant)
rel_df_species = rel_df_raw.copy()
rel_df_species.columns = [parse_level(c, "s__", sep="|") for c in rel_df_species.columns]
rel_df_species = rel_df_species.loc[:, rel_df_species.columns.notna()]
rel_df_species = rel_df_species.T.groupby(rel_df_species.columns).sum().T

# -- species-name overlap diagnostic (does GTDB subclade suffixing hide matches?) --
df2_species_set, rel_species_set = set(df2_species.columns), set(rel_df_species.columns)
exact_overlap = df2_species_set & rel_species_set
print(f"Exact species overlap: {len(exact_overlap)}")

def strip_suffix(s):
    return re.sub(r"_[A-Z]$", "", s)

fuzzy_overlap = set(strip_suffix(s) for s in df2_species_set) & set(strip_suffix(s) for s in rel_species_set)
print(f"Overlap after stripping GTDB subclade suffixes: {len(fuzzy_overlap)}")

# -- genus-name overlap diagnostic --
df2_genera, rel_genera = set(df2_genus.columns), set(rel_df_genus.columns)
exact_overlap_genus = df2_genera & rel_genera
print(f"Exact genus overlap: {len(exact_overlap_genus)}")

# -- sample-ID alignment: sylph's IDs need to be mapped onto the same
# biosample accessions abs-quant uses before any sample-wise comparison works --
#
# This needs TWO passes, not one (a first attempt at this consolidation only
# kept the second pass below and matched only 2/61 samples -- the numeric
# MD-id pass is the one that does most of the real work; the string-match
# pass only mops up whatever the numeric pass didn't already resolve).
#
# This is the ONE place in the notebook sylph sample IDs get remapped to
# biosample accessions -- Section 8's correlation table reuses rel_df_species
# from here rather than re-deriving its own copy, so there's a single source
# of truth for "which sample is which" between the two tables.

def md_to_int(x):
    # pulls the bare integer out of an MD-style id regardless of padding/prefix/suffix,
    # e.g. "16188.MD0955", "MD955_other.fastq.gz", "MD0955" all -> 955
    if pd.isna(x):
        return None
    m = re.search(r"MD0*(\d+)", str(x))
    return int(m.group(1)) if m else None

quant_ids_metadata["md_numeric"] = quant_ids_metadata["old_sample_name"].apply(md_to_int)
id_map_numeric = dict(zip(quant_ids_metadata["md_numeric"], quant_ids_metadata["biosample_accession"]))

quant_ids_metadata["old_sample_name"] = quant_ids_metadata["old_sample_name"].str.replace("16188.", "", regex=False)
id_map_string = dict(zip(quant_ids_metadata["old_sample_name"], quant_ids_metadata["biosample_accession"]))

def remap_sylph_ids(df, label):
    out = df.copy()

    # pass 1: numeric MD-id match -- robust to zero-padding/prefix/suffix
    # differences between rel_df's raw index and the ledger's old_sample_name
    numeric_idx = out.index.map(md_to_int)
    n_numeric_hit = sum(1 for n in numeric_idx if n in id_map_numeric)
    out.index = [id_map_numeric.get(n, orig) for n, orig in zip(numeric_idx, out.index)]
    print(f"[{label}] pass 1 (numeric MD-id): {n_numeric_hit} / {len(out.index)} ids resolved to a biosample accession")

    # pass 2: direct string match on anything pass 1 didn't resolve (still has
    # the raw sylph suffix, so strip it first)
    out.index = out.index.str.replace("_other.fastq.gz", "", regex=False)
    pre_pass2 = out.index.copy()
    out.index = out.index.map(lambda i: id_map_string.get(i, i))
    n_string_hit = sum(1 for a, b in zip(pre_pass2, out.index) if a != b)
    print(f"[{label}] pass 2 (string match on remainder): {n_string_hit} additional ids resolved")

    n_unresolved = sum(1 for i in out.index if i not in set(id_map_numeric.values()) | set(id_map_string.values()))
    print(f"[{label}] still unresolved after both passes: {n_unresolved} / {len(out.index)}")
    return out

rel_df_genus = remap_sylph_ids(rel_df_genus, "genus")
rel_df_species = remap_sylph_ids(rel_df_species, "species")

common_samples_genus = rel_df_genus.index.intersection(df2_genus.index)
print(f"\nSamples shared after remapping (genus table): "
      f"{len(common_samples_genus)} out of {len(rel_df_genus.index)} sylph, {len(df2_genus.index)} absolute")
print(f"Still unmatched after remap: {len(set(rel_df_genus.index) - set(df2_genus.index))}")

common_samples_species = rel_df_species.index.intersection(df2_species.index)
print(f"Samples shared after remapping (species table): "
      f"{len(common_samples_species)} out of {len(rel_df_species.index)} sylph, {len(df2_species.index)} absolute")

if len(common_samples_genus) < 0.5 * min(len(rel_df_genus.index), len(df2_genus.index)):
    print("\n*** Match rate still looks low. Before trusting anything downstream, print "
          "quant_ids_metadata.columns.tolist() and a few raw rel_df_raw.index values side by "
          "side -- the id_map built here assumes 'old_sample_name'/'biosample_accession' are "
          "the right columns and that every sylph id contains an 'MD<digits>' pattern; if your "
          "ledger uses different column names or a different id scheme this will silently "
          "under-match rather than error. ***")

meta2["total_cells_per_L"] = df2_genus.reindex(meta2.index).sum(axis=1)

g = meta2["tank_source"].dropna()
g = g[g.map(g.value_counts()) >= 3]   # drop singleton tank_source groups

fig, ax = plt.subplots(figsize=(7, 4))
meta2.loc[g.index].boxplot(column="total_cells_per_L", by="tank_source", ax=ax, rot=45)
ax.set_yscale("log")
ax.set_title("Total absolute cell density per liter, by tank source")
plt.suptitle("")
plt.tight_layout()
plt.savefig(f"{BASE}/absolute_total_density_by_tank_source.png", dpi=200)
plt.show()

groups = [meta2.loc[idx, "total_cells_per_L"].values for _, idx in g.groupby(g).groups.items()]
print(stats.kruskal(*groups))

# write total cells/L out keyed by MDxxxx id (for external figures, e.g. the
# aquarium floor-map heatmap in birch-tank-figures.ipynb)
MD_ID_COLUMN = "tank"  # the column in meta2 holding the MDxxxx id

def write_series_with_md_id(series, meta, out_path, column_label, id_column=MD_ID_COLUMN):
    """Writes `series` to a file, replacing the SAMEA index with the
    corresponding MDxxxx ID from meta[id_column]. Does not modify series/meta."""
    id_map = meta[id_column]
    renamed = series.copy().rename(index=id_map.to_dict())
    renamed.to_csv(out_path, sep="\t", header=[column_label], index_label="id")
    return renamed

write_series_with_md_id(meta2["total_cells_per_L"], meta2, "total_cells_per_L.tsv", "total_cells_per_L")
#print(meta2["total_cells_per_L"])
#print(df2_species.columns)

"""
print(meta2['tank'])
abs_series2 = df2_species["Aquipseudomonas protegens"]

# --- align to meta2 and concatenate into one dataframe ---
common2 = abs_series2.index.intersection(meta2.index)

df_combined2 = pd.concat(
    [abs_series2.loc[common2], meta2.loc[common2, "tank"]],
    axis=1
)
df_combined2.columns = ["abundance", "tank"]

# --- aggregate to one value per tank ---
per_tank2 = df_combined2.groupby("tank")["abundance"].mean()

# --- convert to the dict format your heatmap script expects ---
data2 = per_tank2.to_dict()
print(data2)
#print(df2_species["Aquipseudomonas protegens"], df2_species, "aquipseudomonas_protegens_abs_quant.tsv","Aquipseudomonas protegens")
#write_series_with_md_id(df2_species["Aquipseudomonas protegens"], df2_species, "aquipseudomonas_protegens_abs_quant.tsv","Aquipseudomonas protegens")
"""

metrics = ["shannon", "simpson", "observed_otus", "chao1", "pielou_e"]

def compute_alpha(table, label):
    is_integer_like = np.allclose(table.values, np.round(table.values))
    print(f"[{label}] values are integer-like: {is_integer_like}"
          + ("" if is_integer_like else "  <-- chao1 below is exploratory only, see caveat above"))
    results = {m: alpha_diversity(m, table.values, ids=table.index) for m in metrics}
    return pd.DataFrame(results)

alpha_abs_df = compute_alpha(df2_species, "abs-quant, species")
alpha_abs_df = alpha_abs_df.join(meta2[["tank_source", "total_cells_per_L"]])
alpha_abs_df.to_csv(f"{BASE}/absolute_alpha_diversity.tsv", sep="\t")

alpha_rel_df = compute_alpha(rel_df_species, "sylph relative, species")
alpha_rel_df = alpha_rel_df.join(meta2.reindex(rel_df_species.index)[["tank_source"]])
alpha_rel_df.to_csv(f"{BASE}/relative_alpha_diversity.tsv", sep="\t")

write_series_with_md_id(alpha_rel_df["shannon"], meta2, "relative_shannons_metric.tsv", "shannon")

print(alpha_abs_df.head())
print(alpha_rel_df.head())

# Quality control on alpha_abs_df / alpha_rel_df
def qc_alpha(df, label):
    print(f"=== {label} QC ===")
    print(f"Shape: {df.shape}")
    n_nan = df[metrics].isna().sum().sum()
    n_inf = np.isinf(df[metrics].values).sum()
    print(f"NaNs across metric columns: {n_nan}")
    print(f"Infs across metric columns: {n_inf}  <-- check pielou_e specifically if >0")
    print(f"Duplicate index values: {df.index.duplicated().sum()}")
    if df.index.duplicated().any():
        print(f"  Duplicated indices: {df.index[df.index.duplicated()].tolist()}")
    print(f"All-NaN rows: {df[metrics].isna().all(axis=1).sum()}")
    print(f"All-zero rows: {(df[metrics] == 0).all(axis=1).sum()}")
    if n_inf:
        bad = df.index[np.isinf(df['pielou_e'])]
        print(f"  Samples with inf pielou_e (richness==1): {bad.tolist()}")
    print()

qc_alpha(alpha_abs_df, "alpha_abs_df (abs-quant)")
qc_alpha(alpha_rel_df, "alpha_rel_df (sylph relative)")

# per-metric group test across tank_source, same pattern as the density test above
for metric in metrics:
    sub = alpha_abs_df.loc[g.index]
    groups = [sub.loc[idx, metric].values for _, idx in g.groupby(g).groups.items()]
    stat, p = stats.kruskal(*groups)
    print(f"abs-quant {metric}: H={stat:.3f}, p={p:.4f}")

for metric in metrics:
    r, p = stats.spearmanr(alpha_abs_df["total_cells_per_L"], alpha_abs_df[metric])
    print(f"{metric} vs total density: r={r:.3f}, p={p:.4f}")

# compare mean/distribution of alpha diversity, relative vs absolute
# paired on the samples both tables actually share
paired = alpha_abs_df.loc[alpha_abs_df.index.intersection(alpha_rel_df.index)]
paired_rel = alpha_rel_df.loc[paired.index]

print(f"Paired samples (both tables): {len(paired)}")
paired_pvals = {}
for metric in metrics:
    abs_vals = paired[metric]
    rel_vals = paired_rel[metric]
    stat, p = stats.wilcoxon(abs_vals, rel_vals) if len(paired) >= 10 else (np.nan, np.nan)
    paired_pvals[metric] = p
    print(f"{metric}: abs mean={abs_vals.mean():.3f}, rel mean={rel_vals.mean():.3f}, "
          f"paired Wilcoxon p={p if not np.isnan(p) else 'n/a (n<10)'}")

# presentation figure: paired boxplots, one panel per metric, with the Wilcoxon p
# annotated directly on each panel so this is slide-ready as-is
fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 4.2))
for ax, metric in zip(axes, metrics):
    ax.boxplot([paired[metric].dropna(), paired_rel[metric].dropna()], tick_labels=["absolute", "relative"])
    ax.set_title(metric)
    p = paired_pvals[metric]
    p_label = f"p={p:.4f}" if not np.isnan(p) else "n/a (n<10)"
    sig = "*" if (not np.isnan(p) and p < 0.05) else ""
    ax.text(0.5, 0.02, f"Wilcoxon {p_label}{sig}", transform=ax.transAxes, ha="center", fontsize=9)
fig.suptitle("Paired alpha diversity: absolute quantification vs. sylph (relative abundance)", y=1.04)
plt.tight_layout()
plt.savefig(f"{BASE}/paired_alpha_diversity_abs_vs_relative.png", dpi=200, bbox_inches="tight")
plt.show()

def run_beta_battery(table, group_series, label):
    ids = list(table.index)
    counts = table.values

    bc = beta_diversity("braycurtis", counts, ids=ids)
    euc = beta_diversity("euclidean", np.log1p(counts), ids=ids)
    jac = beta_diversity("jaccard", (counts > 0).astype(int), ids=ids)

    counts_pseudo = multi_replace(closure(counts)) if not np.allclose(counts.sum(axis=1), 1) else multi_replace(counts)
    clr_vals = clr(counts_pseudo)
    aitch = beta_diversity("euclidean", clr_vals, ids=ids, validate=False)

    dms = {
        "Bray-Curtis": bc, "Euclidean (log)": euc,
        "Jaccard (presence/absence)": jac, "Aitchison (CLR)": aitch,
    }

    g_sub = group_series.reindex(ids).dropna()
    if g_sub.empty:
        print(f"[{label}] none of this table's {len(ids)} samples have a non-null group label "
              f"after reindexing against the group_series passed in -- skipping the whole battery. "
              f"This usually means the table's sample IDs don't actually line up with the metadata "
              f"index; check the ID-remap step in Section 5 before trusting anything else here.")
        return {}

    g_sub = g_sub[g_sub.map(g_sub.value_counts()) >= 3]
    if g_sub.empty or g_sub.nunique() < 2:
        print(f"[{label}] fewer than 2 groups have >=3 samples after the group-size filter "
              f"-- skipping PERMANOVA/PERMDISP/PCoA, nothing testable.")
        return {}

    results = {}
    for name, dm in dms.items():
        dm_sub = dm.filter(list(g_sub.index))
        grouping = g_sub.loc[list(dm_sub.ids)].values
        perm_res = permanova(dm_sub, grouping, permutations=9999)
        disp_res = permdisp(dm_sub, grouping, permutations=9999)
        print(f"[{label}] {name}")
        print(perm_res)
        print(disp_res, "\n")
        results[name] = (perm_res, disp_res, dm_sub)

        pc = pcoa(dm_sub).samples
        fig, ax = plt.subplots(figsize=(6, 5))
        for grp, idx in g_sub.loc[list(dm_sub.ids)].groupby(g_sub.loc[list(dm_sub.ids)]).groups.items():
            ax.scatter(pc.loc[idx, "PC1"], pc.loc[idx, "PC2"], label=grp, s=45)
        ax.set_title(f"{label}, species-level ({name}) by tank_source")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.show()
    return results

beta_species_abs = run_beta_battery(df2_species, meta2["tank_source"], "abs-quant")

# rel_df_species' sample IDs only partially overlap meta2 (meta2 is scoped to the
# abs-quant-filtered sample set from Section 2; sylph has its own, broader sample
# set). Restrict to the samples the two tables actually share before grouping by
# tank_source, instead of reindexing the full rel_df_species against meta2 (which
# produces an empty-group crash: "IDs must be at least 1 in size").
rel_species_for_meta = rel_df_species.loc[rel_df_species.index.intersection(meta2.index)]
print(f"rel_df_species samples with a tank_source label available: "
      f"{rel_species_for_meta.shape[0]} / {rel_df_species.shape[0]}")
beta_species_rel = run_beta_battery(rel_species_for_meta, meta2["tank_source"], "sylph relative")

results = []
for taxon in df2_species.columns:
    sub = pd.concat([df2_species[taxon], meta2["tank_source"]], axis=1).dropna()
    sub.columns = ["value", "tank_source"]
    grouped = {}
    for grp_name, gg in sub.groupby("tank_source"):
        if len(gg) >= 3 and (gg["value"] > 0).sum() >= 2:
            grouped[grp_name] = gg["value"].values
    if len(grouped) < 2:
        continue
    stat, p = stats.kruskal(*grouped.values())
    results.append({"taxon": taxon, "H": stat, "p": p, "n_groups": len(grouped), "groups_tested": list(grouped.keys())})

diff_abund = pd.DataFrame(results).sort_values("p")
diff_abund["p_adj_bonferroni"] = (diff_abund["p"] * len(diff_abund)).clip(upper=1)
diff_abund.to_csv(f"{BASE}/absolute_abundance_tank_source_kruskal_collapsed.tsv", sep="\t", index=False)
print(f"{len(diff_abund)} species testable")
print(diff_abund.head(20))

ids = list(df2_species.index)
counts = df2_species.values

bc = beta_diversity("braycurtis", counts, ids=ids)
euc = beta_diversity("euclidean", np.log1p(counts), ids=ids)
jac = beta_diversity("jaccard", (counts > 0).astype(int), ids=ids)
can = beta_diversity("canberra", counts, ids=ids)
counts_pseudo = multi_replace(counts)
clr_vals = clr(counts_pseudo)
aitch = beta_diversity("euclidean", clr_vals, ids=ids, validate=False)

for name, dm in [("Bray-Curtis (absolute counts)", bc), ("Euclidean (log counts)", euc),
                  ("Jaccard (presence/absence)", jac), ("Canberra", can), ("Aitchison (CLR)", aitch)]:
    dm_sub = dm.filter(list(g.index))
    res = permanova(dm_sub, g.loc[list(dm_sub.ids)].values, permutations=9999)
    print(name)
    print(res, "\n")

for name, dm in [("braycurtis", bc), ("euclidean_log", euc)]:
    dm_sub = dm.filter(list(g.index))
    pc = pcoa(dm_sub).samples
    lab = g.loc[list(dm_sub.ids)]
    fig, ax = plt.subplots(figsize=(6, 5))
    for grp, idx in lab.groupby(lab).groups.items():
        ax.scatter(pc.loc[idx, "PC1"], pc.loc[idx, "PC2"], label=grp, s=45)
    ax.set_title(f"Absolute counts, species-level ({name}) by tank_source")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{BASE}/absolute_species_{name}_pcoa_tank_source.png", dpi=200)
    plt.show()

df2_species_cols = set(df2_species.columns)
rel_species_cols = set(rel_df_species.columns)
exact_overlap = df2_species_cols & rel_species_cols
print(f"Exact species overlap: {len(exact_overlap)}")

shared_taxa = sorted(exact_overlap)
common_samples = sorted(set(rel_df_species.index) & set(df2_species.index))

print(f"Samples in rel_df_species: {len(rel_df_species.index)}")
print(f"Samples in df2_species: {len(df2_species.index)}")
print(f"Shared samples: {len(common_samples)}")

corrs = []
for taxon in shared_taxa:
    pair = pd.DataFrame({
        "relative_abundance": rel_df_species.loc[common_samples, taxon],
        "absolute_cells_per_L": df2_species.loc[common_samples, taxon],
    }).dropna()
    if (len(pair) >= 5
        and pair["relative_abundance"].nunique() >= 4
        and pair["absolute_cells_per_L"].nunique() >= 4):
        r, p = stats.spearmanr(pair["relative_abundance"], pair["absolute_cells_per_L"])
        corrs.append({
            "taxon": taxon, "n": len(pair),
            "n_nonzero_rel": int((pair["relative_abundance"] > 0).sum()),
            "n_nonzero_abs": int((pair["absolute_cells_per_L"] > 0).sum()),
            "spearman_r": r, "p": p,
        })

corr_df = pd.DataFrame(corrs).sort_values("spearman_r", ascending=False)
corr_df["p_adj_bonferroni"] = (corr_df["p"] * len(corr_df)).clip(upper=1)
corr_df.to_csv(f"{BASE}/relative_vs_absolute_species_correlation.tsv", sep="\t", index=False)
print(f"{len(corr_df)} species passed the variance filter (down from {len(shared_taxa)} with overlap)")
corr_df = corr_df.set_index("taxon")

fig, ax = plt.subplots(figsize=(6, 4))
corr_df["spearman_r"].hist(bins=20, ax=ax)
ax.set_xlabel("Spearman r (relative vs absolute)")
ax.set_title("Distribution of relative-vs-absolute similarity across species")
plt.tight_layout()
plt.savefig(f"{BASE}/relative_vs_absolute_correlation_histogram.png", dpi=200)
plt.show()

# distinguish a real abs-vs-relative disagreement from a compositional-data
# artifact: a taxon that's actually stable in absolute terms can look like it's
# declining in relative terms purely because something ELSE in the sample bloomed.
# CLR normalizes that away; if the correlation flips sign under CLR, treat the
# raw disagreement as an artifact, not a real biological difference.
df2_aligned = df2_species.loc[common_samples, list(shared_taxa)]
rel_df_aligned = rel_df_species.loc[common_samples, list(shared_taxa)]
common_taxa = shared_taxa

total_abs = df2_species.sum(axis=1)
disagreeing = corr_df[corr_df.spearman_r < 0].index

artifact_check = []
for taxon in disagreeing:
    r_abs_total, p1 = spearmanr(df2_species[taxon], total_abs)
    artifact_check.append((taxon, r_abs_total, p1))
artifact_df = pd.DataFrame(artifact_check, columns=["taxon", "r_abs_vs_total", "p"]).set_index("taxon")

rel_closed = closure(rel_df_aligned.values)
rel_nonzero = multi_replace(rel_closed)
clr_rel = pd.DataFrame(clr(rel_nonzero), index=rel_df_aligned.index, columns=rel_df_aligned.columns)
log_abs = np.log(df2_aligned.replace(0, np.nan))

clr_vs_abs = {}
for taxon in rel_df_aligned.columns:
    mask = log_abs[taxon].notna()
    if mask.sum() > 5:
        r, p = spearmanr(clr_rel.loc[mask, taxon], log_abs.loc[mask, taxon])
        clr_vs_abs[taxon] = (r, p, mask.sum())
clr_vs_abs_df = pd.DataFrame(clr_vs_abs, index=["r", "p", "n"]).T

taxon_summary = corr_df[["spearman_r", "p_adj_bonferroni", "n_nonzero_rel", "n_nonzero_abs"]].copy()
taxon_summary["detect_diff"] = taxon_summary["n_nonzero_abs"] - taxon_summary["n_nonzero_rel"]
taxon_summary["clr_r"] = clr_vs_abs_df["r"]
taxon_summary["r_abs_vs_total"] = artifact_df["r_abs_vs_total"]
taxon_summary["likely_artifact"] = (taxon_summary["spearman_r"] < 0) & (taxon_summary["clr_r"] > 0.2)
taxon_summary["real_discordance"] = (taxon_summary["spearman_r"] < 0) & (taxon_summary["clr_r"] < 0)

print(taxon_summary[taxon_summary["likely_artifact"]].sort_values("spearman_r").head(10))
print(taxon_summary[taxon_summary["real_discordance"]].sort_values("spearman_r").head(10))

rank_concordance = {}
for sample in df2_species.index:
    if sample not in rel_df_species.index:
        continue
    abs_vals = df2_species.loc[sample, common_taxa]
    rel_vals = rel_df_species.loc[sample, common_taxa]
    detected = (abs_vals > 0) | (rel_vals > 0)
    if detected.sum() > 5:
        tau, p = kendalltau(abs_vals[detected], rel_vals[detected])
        rank_concordance[sample] = (tau, p, detected.sum())
rank_concordance_df = pd.DataFrame(rank_concordance, index=["tau", "p", "n_detected"]).T

rc_df = rank_concordance_df.sort_values("tau")
colors = ["tab:red" if p >= 0.05 else "tab:blue" for p in rc_df["p"]]
fig, ax = plt.subplots(figsize=(6, 10))
ax.barh(rc_df.index, rc_df["tau"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Kendall's tau (abs vs rel, detected taxa)")
ax.set_title("Per-sample rank similarity\n(red = not significant, p>=0.05)")
plt.tight_layout()
plt.show()

covariates = pd.DataFrame({
    "tau": rank_concordance_df["tau"],
    "n_detected": rank_concordance_df["n_detected"],
    "total_abs": total_abs.reindex(rank_concordance_df.index),
    "log_total_abs": np.log(total_abs.reindex(rank_concordance_df.index)),
})
print(covariates.corr(method="spearman")["tau"])

fig, ax = plt.subplots(figsize=(7, 7))
normal = taxon_summary[~taxon_summary["likely_artifact"] & ~taxon_summary["real_discordance"]]
ax.scatter(normal["spearman_r"], normal["clr_r"], alpha=0.3, s=12, color="gray", label="other")
ax.scatter(taxon_summary.loc[taxon_summary["likely_artifact"], "spearman_r"],
           taxon_summary.loc[taxon_summary["likely_artifact"], "clr_r"],
           color="tab:blue", s=30, label="likely artifact (resolved by CLR)")
ax.scatter(taxon_summary.loc[taxon_summary["real_discordance"], "spearman_r"],
           taxon_summary.loc[taxon_summary["real_discordance"], "clr_r"],
           color="tab:red", s=30, label="real difference")
ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
ax.set_xlabel("raw relative vs absolute (Spearman r)")
ax.set_ylabel("CLR(relative) vs log(absolute) (Spearman r)")
ax.legend()
plt.tight_layout()
plt.show()

real_disc = taxon_summary[taxon_summary["real_discordance"]].sort_values("spearman_r")
print(f"{len(real_disc)} taxa with real difference")
print(real_disc.to_string())

def plot_detection_gap(taxon):
    fig, ax = plt.subplots(figsize=(6, 5))
    abs_zero = df2_species[taxon] == 0
    rel_zero = rel_df_species.reindex(df2_species.index)[taxon] == 0
    categories = pd.Series("both detected", index=df2_species.index)
    categories[abs_zero & ~rel_zero] = "abs=0, rel>0"
    categories[~abs_zero & rel_zero] = "rel=0, abs>0"
    categories[abs_zero & rel_zero] = "both zero"
    for cat in ["both detected", "rel=0, abs>0", "abs=0, rel>0", "both zero"]:
        mask = categories == cat
        ax.scatter(df2_species.loc[mask, taxon] + 1e-6,
                   rel_df_species.reindex(df2_species.index).loc[mask, taxon] + 1e-8,
                   label=f"{cat} (n={mask.sum()})", alpha=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("absolute"); ax.set_ylabel("relative")
    ax.set_title(taxon)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

# pick the worst real-difference taxa (or any you want to spot-check)
for taxon in real_disc.index[:5]:
    plot_detection_gap(taxon)

def plot_detection_gap(taxon):

    # Align absolute and relative abundance data
    abs_data = df2_species[taxon]
    rel_data = rel_df_species.reindex(df2_species.index)[taxon]

    # Calculate total community biomass
    total_biomass = df2_species.sum(axis=1)

    # Calculate biomass of all OTHER species
    other_biomass = total_biomass - abs_data

    # Detection categories
    abs_zero = abs_data == 0
    rel_zero = rel_data == 0

    categories = pd.Series("both detected", index=df2_species.index)
    categories[abs_zero & ~rel_zero] = "abs=0, rel>0"
    categories[~abs_zero & rel_zero] = "rel=0, abs>0"
    categories[abs_zero & rel_zero] = "both zero"

    # Set up three plots
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    colors = {
        "both detected": "tab:blue",
        "rel=0, abs>0": "tab:orange",
        "abs=0, rel>0": "tab:green",
        "both zero": "tab:red"
    }

    # --------------------------------------------------
    # 1. Absolute vs relative abundance
    # --------------------------------------------------

    ax = axes[0]

    for cat in colors:

        mask = categories == cat

        ax.scatter(
            abs_data[mask] + 1e-6,
            rel_data[mask] + 1e-8,
            label=f"{cat} (n={mask.sum()})",
            alpha=0.7,
            color=colors[cat]
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Absolute abundance")
    ax.set_ylabel("Relative abundance")
    ax.set_title("Absolute vs. relative")

    ax.legend(fontsize=7)

    # --------------------------------------------------
    # 2. Absolute abundance vs other-community biomass
    # --------------------------------------------------

    ax = axes[1]

    mask = (abs_data > 0) & (other_biomass > 0)

    ax.scatter(
        other_biomass[mask],
        abs_data[mask],
        alpha=0.7,
        color="tab:blue"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Other-community biomass")
    ax.set_ylabel(f"{taxon} absolute abundance")
    ax.set_title("Absolute abundance vs. other biomass")

    # Spearman correlation
    if mask.sum() >= 3:

        rho, pval = spearmanr(
            other_biomass[mask],
            abs_data[mask]
        )

        ax.text(
            0.05, 0.95,
            f"Spearman rho = {rho:.2f}\np = {pval:.3g}\nn = {mask.sum()}",
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=9
        )

    # --------------------------------------------------
    # 3. Relative abundance vs other-community biomass
    # --------------------------------------------------

    ax = axes[2]

    mask = (rel_data > 0) & (other_biomass > 0)

    ax.scatter(
        other_biomass[mask],
        rel_data[mask],
        alpha=0.7,
        color="tab:green"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Other-community biomass")
    ax.set_ylabel(f"{taxon} relative abundance")
    ax.set_title("Relative abundance vs. other biomass")

    if mask.sum() >= 3:

        rho, pval = spearmanr(
            other_biomass[mask],
            rel_data[mask]
        )

        ax.text(
            0.05, 0.95,
            f"Spearman rho = {rho:.2f}\np = {pval:.3g}\nn = {mask.sum()}",
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=9
        )

    fig.suptitle(taxon, fontsize=14)

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # Print summary statistics
    # --------------------------------------------------

    print(f"\n{taxon}")
    print("-" * 50)

    print(f"Mean absolute abundance: {abs_data.mean():.4g}")
    print(f"Mean relative abundance: {rel_data.mean():.4g}")
    print(f"Mean total community biomass: {total_biomass.mean():.4g}")
    print(f"Mean other-community biomass: {other_biomass.mean():.4g}")

    print(f"\nAbsolute abundance vs. other biomass:")
    print(f"Spearman rho: {spearmanr(other_biomass, abs_data).statistic:.3f}")

    print(f"\nRelative abundance vs. other biomass:")
    print(f"Spearman rho: {spearmanr(other_biomass, rel_data).statistic:.3f}")


# Plot the five most interesting discordant species
for taxon in real_disc.index[:5]:
    plot_detection_gap(taxon)

mag_tree = TreeNode.read("/qmounts/qiita_data/working_dir/mindaroo-stage/remap602/strain/minderoo_drep_995_gotree_new.tre")
mag_tips = [n.name for n in mag_tree.tips()]

TAX_COL = "Taxon"

# Normalize Feature IDs to match tree tip naming convention
gtdb_qiime["tip_id"] = gtdb_qiime["Feature ID"].str.replace("_", " ", regex=False)

# Create MAG ID -> taxonomy dictionary
taxonomy_lookup = (
    gtdb_qiime
    .dropna(subset=[TAX_COL])
    .set_index("tip_id")[TAX_COL]
    .to_dict()
)

# Add taxonomy to tree tips
n_annotated = 0
for tip in mag_tree.tips():
    if tip.name in taxonomy_lookup:
        taxonomy = taxonomy_lookup[tip.name]
        tip.name = f"{tip.name}|{taxonomy}"
        n_annotated += 1

print(f"Annotated {n_annotated} tree tips")
print("Examples:")
for tip in list(mag_tree.tips())[:5]:
    print(tip.name)

mag_tips = [n.name for n in mag_tree.tips()]
print(len(mag_tips), "tips in MAG tree; examples:", mag_tips[:10])

# does the tree already carry taxonomy on its tip labels?
taxonomy_markers = ("g__", "s__", "f__", "d__", "p__", "c__", "o__")
tips_with_taxonomy = [t for t in mag_tips if any(m in t for m in taxonomy_markers)]
print(f"Tips that look like they already carry taxonomy markers: "
      f"{len(tips_with_taxonomy)} / {len(mag_tips)}")
if tips_with_taxonomy:
    print("  -> looks like a lookup, not a placement-classification step. Examples:", tips_with_taxonomy[:5])
else:
    print("  -> tips look like bare accessions/IDs. This is a tree-placement classification "
        "step (taxonomy has to be assigned via placement, not read off the tip name).")

mag_tip_ids = [t.split("|")[0] for t in mag_tips]
print("\nExamples of extracted MAG IDs:", mag_tip_ids[:10])

n_match = gtdb_qiime["tip_id"].isin(mag_tip_ids).sum()
print(f"Feature IDs matching a MAG tree tip: {n_match} / {len(gtdb_qiime)}")

FALLBACK_THRESHOLD = 100
if n_match < FALLBACK_THRESHOLD:
    print(f"\n*** n_match ({n_match}) is below the fallback threshold ({FALLBACK_THRESHOLD}) ***")
    print("Fall back to the MAGs-based approach (bin-level GTDB calls) rather than the tree.")
else:
    print(f"\nn_match ({n_match}) clears the fallback threshold -- proceed with tree-based assignment.")

tree_ids = set(mag_tip_ids)
gtdb_qiime["in_tree"] = gtdb_qiime["tip_id"].isin(tree_ids)

gtdb_qiime["phylum"] = (
    gtdb_qiime["Taxon"]
    .str.extract(r"(p__[^;]+)", expand=False)
    .str.replace("p__", "", regex=False)
)

species_bin_coverage = (
    gtdb_qiime
    .dropna(subset=["collapse_level_species"])
    .groupby("collapse_level_species")["in_tree"]
    .agg(["sum", "count"])
    .rename(columns={"sum": "bins_in_tree", "count": "total_bins"})
)
species_bin_coverage["frac_in_tree"] = species_bin_coverage["bins_in_tree"] / species_bin_coverage["total_bins"]

print("\nLowest species-level tree coverage:")
print(species_bin_coverage.sort_values("frac_in_tree").head(10))

print(f"\nSpecies with NO bin represented in the drep'd MAG tree: "
      f"{(species_bin_coverage['bins_in_tree'] == 0).sum()} / {len(species_bin_coverage)}")

zero_cov = species_bin_coverage[species_bin_coverage["bins_in_tree"] == 0]
zero_unresolved = zero_cov.index.to_series().str.contains("unresolved", case=False, na=False).sum()
print(f"Zero-coverage unresolved species: {zero_unresolved} / {len(zero_cov)}")

unresolved_mask = species_bin_coverage.index.to_series().str.contains("unresolved", case=False, na=False).values
n_unresolved_total = unresolved_mask.sum()
print(f"All species that are unresolved genus/species: {n_unresolved_total} / {len(species_bin_coverage)} "
      f"({n_unresolved_total / len(species_bin_coverage):.1%})")
print(f"Zero-coverage rate among unresolved species: {zero_unresolved / n_unresolved_total:.1%}")

resolved = species_bin_coverage[~unresolved_mask]
print(f"Zero-coverage rate among resolved (named) species: "
      f"{(resolved['bins_in_tree'] == 0).sum() / len(resolved):.1%}")

# strain/MAG-level collapse label (each MAG is its own "strain")
gtdb_qiime["collapse_level_strain"] = gtdb_qiime["tip_id"]
gtdb_qiime["in_tree_strain"] = gtdb_qiime["collapse_level_strain"].isin(tree_ids)

strain_coverage = pd.Series({"bins_in_tree": gtdb_qiime["in_tree_strain"].sum(), "total_bins": len(gtdb_qiime)})
strain_coverage["bins_missing"] = strain_coverage["total_bins"] - strain_coverage["bins_in_tree"]
strain_coverage["frac_in_tree"] = strain_coverage["bins_in_tree"] / strain_coverage["total_bins"]
print("\nStrain-level coverage:")
print(strain_coverage)

missing_strains = gtdb_qiime[~gtdb_qiime["in_tree_strain"]][["Feature ID", "Taxon", "collapse_level_strain"]]
print("\nNumber of missing MAGs:", len(missing_strains))
print(missing_strains.head(20).to_string(index=False))

strain_phylum_coverage = (
    gtdb_qiime
    .groupby("phylum")["in_tree_strain"]
    .agg(["sum", "count"])
    .rename(columns={"sum": "bins_in_tree", "count": "total_bins"})
)
strain_phylum_coverage["frac_in_tree"] = strain_phylum_coverage["bins_in_tree"] / strain_phylum_coverage["total_bins"]
print("\nStrain-level coverage by phylum:")
print(strain_phylum_coverage.sort_values("frac_in_tree").to_string())

# Copy tree and remove taxonomy annotations from tip names
mag_tree_unifrac = mag_tree.copy()
for tip in mag_tree_unifrac.tips():
    tip.name = tip.name.split("|")[0]

# Copy abundance table and normalize MAG IDs
df2_bins_unifrac = df2_bins.copy()
df2_bins_unifrac.columns = df2_bins_unifrac.columns.astype(str).str.replace("_", " ", regex=False)
df2_bins_unifrac = df2_bins_unifrac.apply(pd.to_numeric, errors="raise")

tree_ids = {tip.name for tip in mag_tree_unifrac.tips()}
abundance_ids = set(df2_bins_unifrac.columns)
matched_ids = [mag for mag in df2_bins_unifrac.columns if mag in tree_ids]
missing_from_tree = abundance_ids - tree_ids
extra_in_tree = tree_ids - abundance_ids

print("MAGs in abundance table:", len(abundance_ids))
print("MAGs in tree:", len(tree_ids))
print("MAGs matched:", len(matched_ids))
print("MAGs missing from tree:", len(missing_from_tree))
print("Extra tree tips:", len(extra_in_tree))

# Keep only MAGs represented in both datasets, and prune the tree to match
df2_bins_unifrac = df2_bins_unifrac[matched_ids]
mag_tree_unifrac = mag_tree_unifrac.shear(matched_ids)
pruned_tree_ids = {tip.name for tip in mag_tree_unifrac.tips()}
assert set(df2_bins_unifrac.columns) == pruned_tree_ids

print("\nAfter filtering:")
print("MAGs in abundance table:", df2_bins_unifrac.shape[1])
print("MAGs in pruned tree:", len(pruned_tree_ids))
print("Samples:", df2_bins_unifrac.shape[0])

# Midpoint-root a copy before computing UniFrac
mag_tree_rooted = mag_tree_unifrac.copy().root_at_midpoint()
print("Is rooted:", mag_tree_rooted.is_root())

unifrac_abs = beta_diversity(
    "weighted_unifrac",
    df2_bins_unifrac.values,
    ids=df2_bins_unifrac.index.astype(str),
    taxa=df2_bins_unifrac.columns.tolist(),
    tree=mag_tree_rooted
)
print(unifrac_abs)

# Weighted UniFrac PERMANOVA/PCoA on the MAG-tree distance matrix, by tank_source
g_bins = meta2.loc[meta2.index.intersection(unifrac_abs.ids), "tank_source"].dropna()
print(f"MAG/weighted-UniFrac samples with a tank_source label available: "
      f"{len(g_bins)} / {len(unifrac_abs.ids)}")
print(g_bins.value_counts())

# Drop groups too small for PERMANOVA's within-group dispersion estimate
min_group_size = 3
valid_groups = g_bins.value_counts()
valid_groups = valid_groups[valid_groups >= min_group_size].index
g_bins_filtered = g_bins[g_bins.isin(valid_groups)]

print(f"\nSamples retained after dropping groups <{min_group_size}: "
      f"{len(g_bins_filtered)} / {len(g_bins)}")
print(g_bins_filtered.value_counts())

uf_sub = unifrac_abs.filter(list(g_bins_filtered.index))
res = permanova(uf_sub, g_bins_filtered.loc[list(uf_sub.ids)].values, permutations=9999)
print("\nWeighted UniFrac (MAG tree, absolute counts, groups n>=3)")
print(res, "\n")

pc = pcoa(uf_sub).samples
lab = g_bins_filtered.loc[list(uf_sub.ids)]
fig, ax = plt.subplots(figsize=(6, 5))
for grp, idx in lab.groupby(lab).groups.items():
    ax.scatter(pc.loc[idx, "PC1"], pc.loc[idx, "PC2"], label=grp, s=45)
ax.set_title("Absolute counts, MAG-level (weighted UniFrac) by tank_source")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{BASE}/absolute_mag_weighted_unifrac_pcoa_tank_source.png", dpi=200)
plt.show()

print("Species resolved via GTDB collapse:", df2_species.shape[1])
print("Species with >=1 bin represented in the MAG tree:",
      (species_bin_coverage['bins_in_tree'] > 0).sum())
print("Species the MAG tree adds no coverage for at all:",
      (species_bin_coverage['bins_in_tree'] == 0).sum())

gtdb_only_species = set(species_bin_coverage[species_bin_coverage['bins_in_tree'] == 0].index) & set(df2_species.columns)
print(f"\nSpecies in df2_species with zero MAG-tree coverage: {len(gtdb_only_species)}")

low_corr_low_abund = taxon_summary[
    (taxon_summary["spearman_r"] < 0.2) &
    (taxon_summary[["n_nonzero_rel", "n_nonzero_abs"]].min(axis=1) < taxon_summary[["n_nonzero_rel", "n_nonzero_abs"]].min(axis=1).median())
].sort_values("spearman_r")

print(f"{len(low_corr_low_abund)} low-correlation, low-abundance taxa flagged:")
print(low_corr_low_abund)

# were these taxa cleanly resolved to genus/species, or do they fall into the
# "_unresolved_genus"/"_unresolved_species" fallback labels? A fallback label
# here would suggest the difference is a taxonomy-assignment artifact rather
# than a real biological signal.
flagged_taxa = set(low_corr_low_abund.index)
assignment_quality = gtdb_qiime[gtdb_qiime["collapse_level_species"].isin(flagged_taxa)].groupby(
    "collapse_level_species"
)["Feature ID"].apply(lambda s: s.tolist())
print("\nBins backing each flagged (low-correlation) species, for a taxonomy sanity-check:")
print(assignment_quality)

fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(real_disc["detect_diff"], real_disc["clr_r"],
                s=80, c=real_disc["r_abs_vs_total"], cmap="coolwarm", vmin=-1, vmax=1)
for taxon, row in real_disc.iterrows():
    ax.annotate(taxon, (row["detect_diff"], row["clr_r"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.axhline(0, color="gray", lw=0.6); ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel("detect_diff (n detected abs minus n detected rel)")
ax.set_ylabel("CLR(relative) vs log(absolute) Spearman r")
plt.colorbar(sc, label="r_abs_vs_total")
plt.tight_layout()
plt.show()

def extract_species_strict(tax_string):
    # pure GTDB "s__" extraction, no genus/family fallback -- appropriate ONLY
    # for the reference tree's own taxonomy (real genomes always have a clean
    # GTDB species call), never for df2_species/gtdb_qiime's collapse labels.
    for level in str(tax_string).split(";"):
        level = level.strip()
        if level.startswith("s__") and len(level) > 3:
            return level[3:]
    return None

# NOTE: species_strict is a NEW column, kept separate from collapse_level_species.
gtdb_qiime["species_strict"] = gtdb_qiime["Taxon"].apply(extract_species_strict)

# Load the GTDB *reference* tree tips (distinct from the MAG tree in Section 9)
gtdb_reference_tree = TreeNode.read("/home/jokirkland/gtdb_bac120.tree")
reference_tip_names = [n.name for n in gtdb_reference_tree.tips()]
print(f"Reference tree tips: {len(reference_tip_names)}")

# bac120_metadata.tsv.gz has a real header; columns are accession / gtdb_taxonomy.
# (NOT gtdbtk_taxonomy_qiime.tsv -- that's the MAG table loaded as gtdb_qiime
# above, keyed by Feature ID, not genome accession.)
gtdb_taxonomy = pd.read_csv(
    "/home/eclift/birch-analysis/bac120_metadata.tsv.gz",
    sep="\t", usecols=["accession", "gtdb_taxonomy"]
)
gtdb_taxonomy["species"] = gtdb_taxonomy["gtdb_taxonomy"].apply(extract_species_strict)

# Tree tips use spaces (Newick underscore-to-space parsing); metadata file uses
# underscores. Normalize both to the same form before building the lookup.
accession_to_species = {
    k.replace("_", " "): v
    for k, v in zip(gtdb_taxonomy["accession"], gtdb_taxonomy["species"])
}

reference_species = set()
unmatched_tips = []
for t in reference_tip_names:
    species = accession_to_species.get(t)
    if species:
        reference_species.add(species)
    else:
        unmatched_tips.append(t)

print(f"Species represented in the GTDB reference tree: {len(reference_species)}")
print(f"Unmatched tips: {len(unmatched_tips)} / {len(reference_tip_names)}")
if unmatched_tips:
    print("Sample unmatched tips:", unmatched_tips[:5])

assert len(reference_species) > 100, (
    "Still an implausibly low species count -- inspect sample unmatched tips "
    "above vs sample accessions for a remaining format mismatch."
)

n_archaea_ref = gtdb_taxonomy["gtdb_taxonomy"].str.startswith("d__Archaea").sum()
n_bacteria_ref = gtdb_taxonomy["gtdb_taxonomy"].str.startswith("d__Bacteria").sum()
print(f"\nReference genomes -- Archaea: {n_archaea_ref}, Bacteria: {n_bacteria_ref}")

# Which abs-quant / outlier species are absent from the reference tree?
# Comparing df2_species' own columns (built with the fallback-labeled
# collapse_level_species) against reference_species (real, clean species names)
# is intentional: an "unresolved" fallback label is, correctly, never going to
# match a named reference genome.
species_outside_reference = set(df2_species.columns) - reference_species
print(f"\nAbs-quant species with NO representation in the GTDB reference tree: "
      f"{len(species_outside_reference)} / {df2_species.shape[1]}")

outlier_species = set(real_disc.index) & species_outside_reference
print(f"\nOf the {len(real_disc)} 'real discordance' outlier species, "
      f"{len(outlier_species)} are absent from the GTDB reference tree entirely:")
print(sorted(outlier_species))

# matches on the ORIGINAL (fallback-preserving) collapse_level_species, same
# column df2_species was built from -- NOT species_strict.
mags_backing_outliers = gtdb_qiime[gtdb_qiime["collapse_level_species"].isin(outlier_species)]
print(f"\n{len(mags_backing_outliers)} assembled MAGs back these tree-absent outlier species")
print(mags_backing_outliers[["Feature ID", "collapse_level_species"]])

bacterial_species_lookup = gtdb_qiime[gtdb_qiime["Taxon"].str.startswith("d__Bacteria")]
bacterial_species_set = set(bacterial_species_lookup["collapse_level_species"].dropna())

archaeal_species_lookup = gtdb_qiime[gtdb_qiime["Taxon"].str.startswith("d__Archaea")]
archaeal_species_set = set(archaeal_species_lookup["collapse_level_species"].dropna())

abs_species_archaeal = set(df2_species.columns) & archaeal_species_set
rel_species_archaeal = set(rel_df_species.columns) & archaeal_species_set

print(f"Archaeal species in abs-quant: {len(abs_species_archaeal)}")
print(f"Archaeal species in sylph/relative: {len(rel_species_archaeal)}")

only_in_abs_arch = abs_species_archaeal - rel_species_archaeal
only_in_rel_arch = rel_species_archaeal - abs_species_archaeal
in_both_arch = abs_species_archaeal & rel_species_archaeal

print(f"Archaeal species ONLY in abs-quant (sylph detects zero): {len(only_in_abs_arch)}")
print(f"Archaeal species ONLY in sylph (abs-quant detects zero): {len(only_in_rel_arch)}")
print(f"Archaeal species in both: {len(in_both_arch)}")

abs_species_bacterial = set(df2_species.columns) & bacterial_species_set
rel_species_bacterial = set(rel_df_species.columns) & bacterial_species_set

print(f"\nBacterial species in abs-quant: {len(abs_species_bacterial)}")
print(f"Bacterial species in sylph/relative: {len(rel_species_bacterial)}")

only_in_abs = abs_species_bacterial - rel_species_bacterial
only_in_rel = rel_species_bacterial - abs_species_bacterial
in_both = abs_species_bacterial & rel_species_bacterial

print(f"Bacterial species ONLY in abs-quant (sylph detects zero): {len(only_in_abs)}")
print(f"Bacterial species ONLY in sylph (abs-quant detects zero): {len(only_in_rel)}")
print(f"Bacterial species in both: {len(in_both)}")

# sanity check: every classified species should show up SOMEWHERE in abs-quant
# or sylph's domain-restricted sets, now that collapse_level_species isn't
# being clobbered -- a nonzero count here no longer requires a format coincidence.
n_total_classified = len(bacterial_species_set) + len(archaeal_species_set)
n_total_detected_abs = len(abs_species_bacterial) + len(abs_species_archaeal)
print(f"\n[sanity check] abs-quant species matched to a domain: "
      f"{n_total_detected_abs} / {df2_species.shape[1]} df2_species columns ")

# how many bins back each "abs-quant only" bacterial species, across how many samples?
only_in_abs_bins = gtdb_qiime[gtdb_qiime["collapse_level_species"].isin(only_in_abs)]
support = only_in_abs_bins.groupby("collapse_level_species").agg(
    n_bins=("Feature ID", "count"),
    n_samples=("Feature ID", lambda x: x.str.split("_").str[0].nunique())
).sort_values("n_bins")

print(f"\nOf {len(only_in_abs)} abs-quant-only bacterial species:")
print(f"  Singleton (1 bin, 1 sample): {((support['n_bins']==1) & (support['n_samples']==1)).sum()}")
print(f"  Well-supported (>=3 bins or >=2 samples): {((support['n_bins']>=3) | (support['n_samples']>=2)).sum()}")

# NEW BLOCK (for bacterial)
only_in_abs_real_gtdb = only_in_abs & set(reference_species)
only_in_abs_fallback = only_in_abs - set(reference_species)

print(f"Of the {len(only_in_abs)} bacterial species detected only in abs-quant:")
print(f"  {len(only_in_abs_real_gtdb)} are real, named GTDB species "
      f"(sylph had something to find and simply didn't detect them in these samples)")
print(f"  {len(only_in_abs_fallback)} are fallback-labeled MAG bins with no matching "
      f"GTDB species at all (sylph is structurally blind to these, not just unlucky)")

# NEW BLOCK (for archaea)
only_in_abs_arch_real_gtdb = only_in_abs_arch & set(reference_species)
only_in_abs_arch_fallback = only_in_abs_arch - set(reference_species)

print(f"Of the {len(only_in_abs_arch)} archaeal species detected only in abs-quant:")
print(f"  {len(only_in_abs_arch_real_gtdb)} are real, named GTDB species "
      f"(sylph had something to find and simply didn't detect them in these samples)")
print(f"  {len(only_in_abs_arch_fallback)} are fallback-labeled MAG bins with no matching "
      f"GTDB species at all (sylph is structurally blind to these, not just unlucky)")

# species_outside_reference = set(df2_species.columns) - reference_species
#print(species_outside_reference)
print(len(set(reference_species)))
print(len(set(df2_species.columns)))

print(f"Total MAG rows: {len(gtdb_qiime)}")
print(f"Bacterial MAG rows: {bacterial_species_lookup.shape[0]}, "
      f"with resolved species: {bacterial_species_lookup['collapse_level_species'].notna().sum()}, "
      f"with resolved genus: {bacterial_species_lookup['collapse_level_genus'].notna().sum()}")
print(f"Archaeal MAG rows: {archaeal_species_lookup.shape[0]}, "
      f"with resolved species: {archaeal_species_lookup['collapse_level_species'].notna().sum()}, "
      f"with resolved genus: {archaeal_species_lookup['collapse_level_genus'].notna().sum()}")


# figuring out if things are mag-bins or unresolved species
print("Output wanted for seeing if things are mag-bins/unresolved species")
print(df2_bins.shape)
print(df2_species.shape)
print(gtdb_qiime.columns.tolist())


# Count how many MAGs contribute to each species-level feature
mags_per_species = (
    gtdb_qiime
    .groupby("collapse_level_species")["Feature ID"]
    .nunique()
    .sort_values(ascending=False)
)

print("Total MAG bins:", gtdb_qiime["Feature ID"].nunique())
print("Species-level groups:", mags_per_species.size)

print("\nMAGs per species-level group:")
print(mags_per_species.value_counts().sort_index())

print("\nGroups supported by multiple MAGs:")
print(mags_per_species[mags_per_species > 1].sort_values(ascending=False).head(20))

print("Species assignments:")
print(gtdb_qiime["species"].value_counts(dropna=False).head(20))

print("\nSpecies strict assignments:")
print(gtdb_qiime["species_strict"].value_counts(dropna=False).head(20))

print("\nCollapse-level assignments:")
print(gtdb_qiime["collapse_level_species"].value_counts(dropna=False).head(20))

# Species detected by abs-quant but not Sylph
abs_species = set(df2_species.columns)
sylph_species = set(rel_df_species.columns)

abs_only = abs_species - sylph_species

# Taxonomy for abs-only features
abs_only_taxonomy = (
    gtdb_qiime[
        gtdb_qiime["collapse_level_species"].isin(abs_only)
    ]
)

print("Abs-quant-only features:", len(abs_only))
print("Unique MAG bins:", abs_only_taxonomy["Feature ID"].nunique())

print("\nTaxonomic assignment breakdown:")
print(abs_only_taxonomy["species_strict"].value_counts(dropna=False).head(20))

print("new stuf starting here")
# MAG counts for each abs-quant-only feature
abs_only_mag_counts = (
    abs_only_taxonomy
    .groupby("collapse_level_species")["Feature ID"]
    .nunique()
    .sort_values(ascending=False)
)

print("Number of abs-quant-only features:",
      len(abs_only))

print("Number matched to taxonomy groups:",
      len(abs_only_mag_counts))

print("\nDistribution of MAGs per feature:")
print(abs_only_mag_counts.value_counts().sort_index())

print("\nLargest groups:")
print(abs_only_mag_counts.head(25))

matched_features = set(abs_only_mag_counts.index)

unmatched_features = abs_only - matched_features

print("Unmatched abs-only features:", len(unmatched_features))
print(list(unmatched_features)[:20])


# newest updates
print("newest updates")
# Identify GTDB species-resolved vs unresolved features

abs_only_taxonomy = gtdb_qiime[
    gtdb_qiime["collapse_level_species"].isin(abs_only)
].copy()

# One row per species-level feature
feature_taxonomy = (
    abs_only_taxonomy
    .drop_duplicates("collapse_level_species")
)

# Categorize features
feature_taxonomy["resolution"] = np.where(
    feature_taxonomy["species"].notna(),
    "GTDB species-resolved",
    "GTDB species-unresolved"
)

print(feature_taxonomy["resolution"].value_counts())

print("\nPercentages:")
print(
    feature_taxonomy["resolution"]
    .value_counts(normalize=True) * 100
)

print(
    feature_taxonomy[
        feature_taxonomy["species"].notna()
    ][["collapse_level_species", "species", "genus"]]
    .head(30)
)

print(
    feature_taxonomy[
        feature_taxonomy["species"].isna()
    ][["collapse_level_species", "genus", "family"]]
    .head(30)
)

# Keep only bacterial MAGs
gtdb_bac = gtdb_qiime[
    gtdb_qiime["phylum"].notna()
    & ~gtdb_qiime["phylum"].str.contains(
        "Archaea", case=False, na=False
    )
].copy()

print("Total bacterial MAGs:", gtdb_bac["Feature ID"].nunique())

# Bacterial abs-quant-only taxonomy
abs_only_taxonomy_bac = gtdb_bac[
    gtdb_bac["collapse_level_species"].isin(abs_only)
].copy()

# One row per species-level feature
feature_taxonomy_bac = (
    abs_only_taxonomy_bac
    .drop_duplicates("collapse_level_species")
)

print("Bacterial abs-quant-only features:",
      feature_taxonomy_bac["collapse_level_species"].nunique())

feature_taxonomy_bac["resolution"] = np.where(
    feature_taxonomy_bac["species"].notna(),
    "GTDB species-resolved",
    "GTDB species-unresolved"
)

print(feature_taxonomy_bac["resolution"].value_counts())

print("\nPercentages:")
print(
    feature_taxonomy_bac["resolution"]
    .value_counts(normalize=True) * 100
)

# GTDB species-resolved
resolved_bac = feature_taxonomy_bac[
    feature_taxonomy_bac["species"].notna()
]

# GTDB species-unresolved
unresolved_bac = feature_taxonomy_bac[
    feature_taxonomy_bac["species"].isna()
]

print("Resolved bacterial features:", len(resolved_bac))
print("Unresolved bacterial features:", len(unresolved_bac))

print("\nResolved examples:")
print(resolved_bac[
    ["collapse_level_species", "species", "genus"]
].head(20))

print("\nUnresolved examples:")
print(unresolved_bac[
    ["collapse_level_species", "species", "genus", "family"]
].head(20))

# Determine highest available taxonomic resolution

def get_resolution(row):
    if pd.notna(row["species"]):
        return "Species"
    elif pd.notna(row["genus"]):
        return "Genus"
    elif pd.notna(row["family"]):
        return "Family"
    else:
        return "Higher/unclassified"

feature_taxonomy_bac["taxonomic_resolution"] = (
    feature_taxonomy_bac.apply(get_resolution, axis=1)
)

print(
    feature_taxonomy_bac["taxonomic_resolution"]
    .value_counts()
)

print(
    feature_taxonomy_bac["taxonomic_resolution"]
    .value_counts(normalize=True) * 100
)

