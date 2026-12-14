import re
import numpy as np
import pandas as pd
import biom
import skbio
from skbio import TreeNode
from skbio.diversity import alpha_diversity, beta_diversity
from skbio.stats.ordination import pcoa
from skbio.stats.distance import permanova, permdisp
from skbio.stats.composition import ancombc2
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns


def slugify(text):
    """Turn a figure title / group label into a filesystem-safe filename stem."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")

meta_with_hosts = pd.read_csv("/home/eclift/birch-analysis/birch_metadata_with_hosts.tsv", sep="\t")
metadata_full = pd.read_csv("/home/eclift/birch-analysis/metadata_full.tsv", sep="\t")
BASE = "/home/eclift/birch-analysis"

metadata_adams_bowman = metadata_full[
    (metadata_full["principal_investigator"] == "Adams/Bowman") &
    (metadata_full["sample_type"] == "sea water")
].copy()

metadata_monterrey = metadata_full[
    (metadata_full["sample_location"].isin(["Monterey Wharf", "Monterey Bay (offshore)"])) &
    (metadata_full["sample_type"] == "sea water")
].copy()

print(f"Adams/Bowman (La Jolla seawater) candidate samples: {len(metadata_adams_bowman)}")
print(f"Monterey Wharf / Monterey Bay (offshore) candidate samples: {len(metadata_monterrey)}")

BIOM = "/projects/minderoo/processed-data/ML_RF_report/sylph_merged_species_600set.biom"
biom_table = biom.load_table(BIOM)

biom_ids_dict = {name: name.replace("_other.fastq.gz", "") for name in biom_table.ids(axis="sample")}
biom_table = biom_table.update_ids(biom_ids_dict, axis="sample")

df = biom_table.to_dataframe(dense=True).T          # samples x sylph species features (relative abundance)
df.index = df.index.astype(str).str.strip()

print(f"BIOM samples: {df.shape[0]}, features: {df.shape[1]}")

tree = TreeNode.read("/home/jokirkland/gtdb_bac120.tree")
tips = set(n.name for n in tree.tips())
print(f"{len(tips)} reference tree tips; examples: {list(tips)[:3]}")

birch_meta = meta_with_hosts.copy()
birch_meta["sample-id"] = birch_meta["sample-id"].astype(str).str.strip()
birch_meta = birch_meta.set_index("sample-id")

adams_meta = metadata_adams_bowman.copy()
adams_meta["id"] = adams_meta["id"].astype(str).str.strip()
adams_meta = adams_meta.set_index("id")
adams_meta["tank_source"] = "Adams/Bowman"

monterey_meta = metadata_monterrey.copy()
monterey_meta["id"] = monterey_meta["id"].astype(str).str.strip()
monterey_meta = monterey_meta.set_index("id")
monterey_meta["tank_source"] = "Monterey Wharf"

for label, meta in [("Birch", birch_meta), ("Adams/Bowman", adams_meta), ("Monterey Wharf", monterey_meta)]:
    present = meta.index[meta.index.isin(df.index)]
    print(f"{label} samples found in the 602-sample table: {len(present)} / {len(meta)}")

birch_meta = birch_meta.loc[birch_meta.index.intersection(df.index)].copy()
adams_meta = adams_meta.loc[adams_meta.index.intersection(df.index)].copy()
monterey_meta = monterey_meta.loc[monterey_meta.index.intersection(df.index)].copy()

meta_combined = pd.concat([birch_meta, adams_meta, monterey_meta])
print(f"\nDuplicate sample IDs across groups: {meta_combined.index.duplicated().sum()}")

common_ids = meta_combined.index.intersection(df.index)
df = df.loc[common_ids].copy()
meta_combined = meta_combined.loc[common_ids].copy()

print(f"\nTotal samples included: {len(common_ids)}")
print(meta_combined['tank_source'].value_counts())


# TODO: some redundancy in this chunk
gtdb_meta = pd.read_csv(
    "/home/eclift/birch-analysis/bac120_metadata.tsv.gz",
    sep="\t", usecols=["accession", "gtdb_taxonomy", "gtdb_representative"], low_memory=False
)

for n in tree.tips():
    n.name = n.name.replace(" ", "_")
tips = [n.name for n in tree.tips()]
print(len(tips), "tips; examples:", tips[:3])
print("internal node labels, examples:", [n.name for n in tree.non_tips()][:5])

reps = gtdb_meta[gtdb_meta["gtdb_representative"].astype(str).str.lower().isin(["t", "true"])]
sp2acc = dict(zip(reps["gtdb_taxonomy"].str.split(";").str[-1].str.strip(), reps["accession"]))

feat2sp = {f: f.split("|")[-1].strip() for f in df.columns}
keep = [f for f in df.columns if sp2acc.get(feat2sp[f]) in tips]
print(f"{len(keep)} of {df.shape[1]} sylph species features map onto the reference tree")

# how much of each sample's total relative abundance survives this mapping?
coverage = df[keep].sum(axis=1) / df.sum(axis=1)
print(f"\nFraction of each sample's abundance retained: min {coverage.min():.2f}, median {coverage.median():.2f}")

coverage_by_group = pd.DataFrame({
    "coverage": coverage, "tank_source": meta_combined["tank_source"]
}).groupby("tank_source")["coverage"].describe()
print("\nCoverage by tank source:")
print(coverage_by_group[["count", "mean", "min", "max"]])


taxonomy_META = "/home/eclift/birch-analysis/bac120_metadata.tsv.gz"

gtdb_meta = pd.read_csv(
    taxonomy_META,
    sep="\t",
    usecols=["accession", "gtdb_taxonomy", "gtdb_representative"],
    low_memory=False
)

reps = gtdb_meta[
    gtdb_meta.gtdb_representative.astype(str).str.lower().isin(["t", "true"])
]

sp = reps.gtdb_taxonomy.str.split(";").str[-1].str.strip()
sp2acc = dict(zip(sp, reps.accession))

feat2sp = {
    f: f.split("|")[-1].strip()
    for f in df.columns
}

keep = [
    f for f in df.columns
    if sp2acc.get(feat2sp[f]) in tips
]

print(f"\n{len(keep)} of {df.shape[1]} features map to the tree")

# Build the tree-restricted abundance table: rename columns to the
# representative accession (the tree's own tip ID), drop any sample with zero
# mapped abundance, and renormalize to 100% over just the tree-mappable
# fraction (so a sample that happened to lose more/less coverage above isn't
# penalized twice).
sub = df[keep].copy()
sub.columns = [sp2acc[feat2sp[f]] for f in keep]
assert sub.columns.is_unique

sub = sub.loc[sub.sum(axis=1) > 0]
meta_combined = meta_combined.loc[sub.index]
sub = sub.div(sub.sum(axis=1), axis=0) * 100

print(f"{sub.shape[0]} samples retained after dropping zero-coverage samples and renormalizing")

small = tree.shear(list(sub.columns))
small.prune()

ids = list(sub.index)
otu_ids = list(sub.columns)
counts = sub.values   # float relative-abundance percentages -- no integer quantization

faith = alpha_diversity("faith_pd", counts, ids=ids, taxa=otu_ids, tree=small)
unw_combined = beta_diversity("unweighted_unifrac", counts, ids=ids, taxa=otu_ids, tree=small)
wtd_combined = beta_diversity("weighted_unifrac", counts, ids=ids, taxa=otu_ids, tree=small, normalized=True)

print(f"Weighted UniFrac matrix: {wtd_combined.shape[0]} x {wtd_combined.shape[0]} samples")
print("\nFinal sample counts going into UniFrac/Faith's PD:")
print(meta_combined.loc[ids, 'tank_source'].value_counts())

# --------------------------------------------------------------------------
# Taxonomy-level abundance tables used later both by ANCOM-BC2 (coll_species)
# and by the "what drives PC1/PC2" analysis (coll_species + coll_genus).
# Built once here so every downstream section reuses the same tables instead
# of recomputing them.
# --------------------------------------------------------------------------
n_ranks = {"phylum": 2, "class": 3, "order": 4, "family": 5, "genus": 6, "species": 7}

def collapse_taxonomy(abund, level):
    key = ["; ".join(f.split("|")[:n_ranks[level]]) for f in abund.columns]
    return abund.T.groupby(key).sum().T

coll_species = collapse_taxonomy(df, "species")
coll_genus = collapse_taxonomy(df, "genus")
print(f"\nCollapsed abundance tables: species {coll_species.shape}, genus {coll_genus.shape}")


# --------------------------------------------------------------------------
# What drives the PC1 / PC2 separation on a PCoA figure?
#
# This mirrors pc_axis_drivers.ipynb:
#   1) eta-squared (SS_between / SS_total) + Kruskal-Wallis p for every
#      available categorical metadata column against PC1 and PC2, for both
#      UniFrac metrics -- tells us which *metadata variable* each axis is
#      "about" (tank_source, host composition, etc).
#   2) Spearman correlation of every species-/genus-level taxon's relative
#      abundance against PC1 and PC2 ("envfit"-style post-hoc taxon
#      loadings) -- tells us which *taxa* are driving the separation along
#      each axis, since UniFrac PCoA itself doesn't give per-taxon loadings
#      (it's built from a sample x sample distance matrix, not a sample x
#      taxon matrix).
# --------------------------------------------------------------------------

def eta_squared(values, groups):
    """One-way eta-squared for a continuous PC score across categorical
    `groups`, plus the Kruskal-Wallis p-value for the same grouping
    (non-parametric, since we don't want to assume normality of PC scores)."""
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    if d["g"].nunique() < 2:
        return np.nan, np.nan
    grand_mean = d["v"].mean()
    ss_total = ((d["v"] - grand_mean) ** 2).sum()
    ss_between = sum(
        len(sub) * (sub["v"].mean() - grand_mean) ** 2
        for _, sub in d.groupby("g")
    )
    eta2 = ss_between / ss_total if ss_total > 0 else np.nan
    groups_list = [sub["v"].values for _, sub in d.groupby("g")]
    try:
        _, p = stats.kruskal(*groups_list)
    except ValueError:
        p = np.nan
    return eta2, p


def top_taxon_correlates(abund_table, coords, axis, n=15):
    """Spearman correlation of each taxon's relative abundance with the PC
    score on `axis` ('envfit'-style post-hoc taxon loading)."""
    common = abund_table.index.intersection(coords.index)
    sub = abund_table.loc[common]
    y = coords.loc[common, axis]
    rhos = {}
    for taxon in sub.columns:
        x = sub[taxon]
        if x.std() == 0:
            continue
        rho, p = stats.spearmanr(x, y)
        rhos[taxon] = (rho, p)
    out = pd.DataFrame(rhos, index=["rho", "p"]).T
    out["abs_rho"] = out["rho"].abs()
    return out.sort_values("abs_rho", ascending=False).head(n)


def short_taxon(name, min_len=3):
    parts = [p for p in str(name).split("; ") if len(p) > min_len]
    return parts[-1] if parts else str(name)


def plot_taxon_correlates(hits, axis_label, level_name, save=None):
    top = hits.sort_values("rho")
    colors = ["#2e7d32" if r > 0 else "#c62828" for r in top["rho"]]
    labels = [short_taxon(t) for t in top.index]

    fig, ax = plt.subplots(figsize=(8, 0.4 * len(top) + 1.8))
    ypos = np.arange(len(top))
    ax.barh(ypos, top["rho"], color=colors, edgecolor="black")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"Spearman rho with {axis_label}")
    ax.set_title(f"{level_name.capitalize()}-level taxa correlated with {axis_label}")
    ax.legend(handles=[Patch(color="#2e7d32", label="Abundance increases along axis"),
                        Patch(color="#c62828", label="Abundance decreases along axis")], loc="lower right")
    plt.tight_layout()
    if save is not None:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    plt.show()


def run_pc_driver_analysis(group_label, pcoa_results, meta, species_table, genus_table,
                            save_prefix=None, top_n=15):
    """Full pc_axis_drivers.ipynb-style driver analysis for one PCoA figure.

    `pcoa_results` is the dict returned by plot_unifrac_pcoa (keys
    "weighted"/"unweighted", each holding that panel's "coords" with PC1/PC2).
    Categorical metadata is pulled straight from `meta` by sample id (not from
    `coords`, whose group column may have been renamed for plotting), so this
    always analyzes the real tank_source / host labels.
    """
    save_prefix = save_prefix or slugify(group_label)

    categorical_cols = (
        ["tank_source", "host_richness_bin", "mix_type", "host_cluster"]
        + [c for c in meta.columns if c.startswith("has_")]
    )

    cat_rows, taxon_rows = [], []
    for metric_key, res in pcoa_results.items():
        coords = res["coords"][["PC1", "PC2"]].copy()
        scores = coords.join(meta, how="left")

        for axis in ["PC1", "PC2"]:
            for col in categorical_cols:
                if col not in scores.columns:
                    continue
                eta2, p = eta_squared(scores[axis], scores[col])
                cat_rows.append({"group": group_label, "metric": metric_key, "variable": col,
                                  "axis": axis, "eta_sq": eta2, "kruskal_p": p,
                                  "n_groups": scores[col].dropna().nunique()})

        for axis in ["PC1", "PC2"]:
            for level_name, table in [("species", species_table), ("genus", genus_table)]:
                hits = top_taxon_correlates(table, coords, axis=axis, n=top_n)
                for taxon, row in hits.iterrows():
                    taxon_rows.append({"group": group_label, "metric": metric_key, "axis": axis,
                                        "level": level_name, "taxon": taxon,
                                        "rho": row["rho"], "p": row["p"]})
                print(f"\n=== {group_label} | {metric_key} UniFrac, {axis}, "
                      f"top {level_name}-level correlates ===")
                print(hits[["rho", "p"]].to_string())
                plot_taxon_correlates(
                    hits, axis_label=f"{axis} ({metric_key})", level_name=level_name,
                    save=f"{BASE}/pc_drivers_{save_prefix}_{metric_key}_{axis}_{level_name}.png"
                )

    cat_df = pd.DataFrame(cat_rows).sort_values(["metric", "axis", "eta_sq"], ascending=[True, True, False])
    taxon_df = pd.DataFrame(taxon_rows)

    for metric_key in pcoa_results:
        for axis in ["PC1", "PC2"]:
            sub = cat_df[(cat_df.metric == metric_key) & (cat_df.axis == axis)]
            print(f"\n=== {group_label} | {metric_key} UniFrac, {axis}: top metadata drivers (by eta^2) ===")
            print(sub.head(5).to_string(index=False))

    cat_df.to_csv(f"{BASE}/pc_axis_categorical_drivers_{save_prefix}.csv", index=False)
    taxon_df.to_csv(f"{BASE}/pc_axis_taxon_drivers_{save_prefix}.csv", index=False)

    return cat_df, taxon_df


def test_unifrac_groups(meta, dm, col, groups, min_samples=1):
    g = meta[col].replace(r"^\s*$", pd.NA, regex=True).dropna()
    g = g[g.isin(groups)]
    g = g[g.map(g.value_counts()) >= min_samples]
    print(f"{col}: {dict(g.value_counts())}")

    dm_sub = dm.filter(list(g.index))
    g_aligned = g.loc[list(dm_sub.ids)].values

    res = permanova(dm_sub, g_aligned, permutations=9999)
    F, k, N = res["test statistic"], res["number of groups"], res["sample size"]
    r2 = F * (k - 1) / (F * (k - 1) + (N - k))
    disp = permdisp(dm_sub, g_aligned, permutations=9999)

    print(f"PERMANOVA: pseudo-F={res['test statistic']:.3f}, p={res['p-value']:.4f}, R2={r2:.3f}")
    flag = ("  <-- significant: some of the PERMANOVA separation above may reflect "
            "within-group spread, not a pure centroid shift" if disp["p-value"] < 0.05 else "")
    print(f"PERMDISP:  F={disp['test statistic']:.3f}, p={disp['p-value']:.4f}{flag}")
    return res, r2, disp


print("=== La Jolla tanks vs. their real seawater source (Adams/Bowman) ===")
res_lj, r2_lj, disp_lj = test_unifrac_groups(meta_combined, wtd_combined, "tank_source", ["La Jolla", "Adams/Bowman"])

print("\n=== Pacific Northwest tanks vs. their real seawater source (Monterey Wharf) ===")
res_pnw, r2_pnw, disp_pnw = test_unifrac_groups(meta_combined, wtd_combined, "tank_source", ["Pacific Northwest", "Monterey Wharf"])
res_wwl, r2_wwl, disp_wwl = test_unifrac_groups(meta_combined, wtd_combined, "tank_source", ["Warm Water Loop", "Adams/Bowman"])
print("\n=== Raw tanks vs. their real seawater source (Scripps Pier) ===")
res_raw, r2_raw, disp_raw = test_unifrac_groups(meta_combined, wtd_combined, "tank_source", ["Raw", "Adams/Bowman"])
#res_all3, r2_all3, disp_all3 = test_unifrac_groups(meta_combined, wtd_combined, "tank_source", groups=["La Jolla", "Warm Water Loop", "Pacific Northwest", "Raw", "Ozonated Raw"])

print("\n=== aquarium tanks vs. their real seawater source (Scripps Pier) ===")
res_all, r2_all, disp_all = test_unifrac_groups(meta_combined, wtd_combined, "tank_source", ["La Jolla", "Warm Water Loop", "Adams/Bowman", "Raw"])



pairs_summary = pd.DataFrame([
    {"comparison": "Raw vs.\nScripps Pier", "r2": r2_raw, "permanova_p": res_raw["p-value"],
     "permdisp_p": disp_raw["p-value"]},
    {"comparison": "La Jolla vs.\nScripps Pier", "r2": r2_lj, "permanova_p": res_lj["p-value"],
     "permdisp_p": disp_lj["p-value"]},
     {"comparison": "Warm Water \n Loop vs.\nScripps Pier", "r2": r2_wwl, "permanova_p": res_wwl["p-value"],
     "permdisp_p": disp_wwl["p-value"]},
     {"comparison": "Pacific Northwest \nvs. Monterey Wharf", "r2": r2_pnw, "permanova_p": res_pnw["p-value"],
     "permdisp_p": disp_pnw["p-value"]},
])

colors = ["#2e7d32" if p >= 0.05 else "#c62828" for p in pairs_summary["permdisp_p"]]

fig, ax = plt.subplots(figsize=(6, 5))
bars = ax.bar(pairs_summary["comparison"], pairs_summary["r2"], color=colors, edgecolor="black", linewidth=0.6)
for bar, (_, row) in zip(bars, pairs_summary.iterrows()):
    ax.text(bar.get_x() + bar.get_width() / 2, row["r2"] + 0.01,
            f"R²={row['r2']:.2f}\np={row['permanova_p']:.4f}", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("PERMANOVA R² (weighted UniFrac)")
#ax.set_xlabel("Comparison")
ax.set_ylim(0, max(pairs_summary["r2"]) * 1.35)
ax.set_title("Tank water vs. ocean water")

from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(color="#2e7d32", label="PERMDISP not significant"),
    Patch(color="#c62828", label="PERMDISP significant"),
], loc="upper right", fontsize=9)

plt.tight_layout()
plt.savefig(f"{BASE}/ocean_comparison_permanova_summary.png", dpi=200, bbox_inches="tight")
plt.show()

def plot_unifrac_pcoa(wtd_dist, unw_dist, metadata, groups=None, group_col="tank_source", save_prefix=None):
    if groups is not None:
        selected = metadata[metadata[group_col].isin(groups)].index
    else:
        selected = metadata.index
    selected = [s for s in selected if s in wtd_dist.ids and s in unw_dist.ids]

    wtd_sub = wtd_dist.filter(selected)
    unw_sub = unw_dist.filter(selected)

    # auto-derive a filename stem from the groups being plotted if none given
    label = save_prefix or slugify("_".join(groups) if groups else "all_samples")

    for dm, title, metric_key in [
        (wtd_sub, "Weighted UniFrac PCoA", "weighted"), (unw_sub, "Unweighted UniFrac PCoA", "unweighted")
    ]:
        ordination = pcoa(dm)
        coords = ordination.samples.iloc[:, :2].copy()
        coords[group_col] = metadata.loc[coords.index, group_col]

        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=coords, x="PC1", y="PC2", hue=group_col, s=100, alpha=0.85)
        plt.xlabel(f"PC1 ({ordination.proportion_explained.iloc[0]*100:.1f}%)")
        plt.ylabel(f"PC2 ({ordination.proportion_explained.iloc[1]*100:.1f}%)")
        plt.title(title)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(f"{BASE}/pcoa_{label}_{metric_key}.png", dpi=200, bbox_inches="tight")
        plt.show()


plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Adams/Bowman"])
plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["Pacific Northwest", "Monterey Wharf"])
plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Warm Water Loop", "Adams/Bowman", "Raw"])

plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Warm Water Loop", "Pacific Northwest", "Raw", "Chilled Raw/PNW", "Ozonated Raw", "Gulf System"])

plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Warm Water Loop", "Pacific Northwest", "Raw", "Ozonated Raw"])
# full-picture overview, for a single orienting slide
plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined)


def plot_unifrac_pcoa(wtd_dist, unw_dist, metadata, groups=None, group_col="tank_source",
                       fig_title=None, legend_title="Tank Source", rename_groups=None,
                       flip_unweighted_pc1=False, flip_unweighted_pc2=False, save=None):
    """As before, but can optionally flip the sign of PC1 and/or PC2 on the
    unweighted panel (PCoA axis signs are arbitrary, so flipping is just a
    cosmetic choice to make the unweighted panel visually track the weighted
    one). Also returns the ordination + plotted coordinates for each metric
    so they can be reused downstream (e.g. for correlating taxa with the
    PC axes) without recomputing the PCoA.

    The combined figure is always saved to disk: pass `save` for an explicit
    path, or rely on the default of f"{BASE}/pcoa_<slugified fig_title>.png"
    (falls back to a slug of `groups` if no fig_title is given)."""
    if groups is not None:
        selected = metadata[metadata[group_col].isin(groups)].index
    else:
        selected = metadata.index
    selected = [s for s in selected if s in wtd_dist.ids and s in unw_dist.ids]

    wtd_sub = wtd_dist.filter(selected)
    unw_sub = unw_dist.filter(selected)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    handles, labels = None, None
    results = {}
    for ax, (dm, title, metric_key) in zip(
        axes, [(wtd_sub, "Weighted UniFrac PCoA", "weighted"), (unw_sub, "Unweighted UniFrac PCoA", "unweighted")]
    ):
        ordination = pcoa(dm)
        coords = ordination.samples.iloc[:, :2].copy()

        # Flip axis sign(s) for the unweighted panel only (axis signs from
        # PCoA are arbitrary / can flip between runs or subsets).
        if metric_key == "unweighted":
            if flip_unweighted_pc1:
                coords["PC1"] = -coords["PC1"]
            if flip_unweighted_pc2:
                coords["PC2"] = -coords["PC2"]

        coords[group_col] = metadata.loc[coords.index, group_col]

        # Rename groups for plotting
        if rename_groups is not None:
            coords[group_col] = coords[group_col].replace(rename_groups)

        sns.scatterplot(data=coords, x="PC1", y="PC2", hue=group_col, s=100, alpha=0.85, ax=ax, legend=True)
        ax.set_xlabel(f"PC1 ({ordination.proportion_explained.iloc[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({ordination.proportion_explained.iloc[1]*100:.1f}%)")
        ax.set_title(title)

        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()

        results[metric_key] = {"ordination": ordination, "coords": coords}

    if fig_title:
        fig.suptitle(fig_title, fontsize=14, fontweight="bold")

    fig.legend(handles, labels, bbox_to_anchor=(1.02, 0.5), loc="center left", title=legend_title)
    plt.tight_layout()

    save_path = save or f"{BASE}/pcoa_{slugify(fig_title if fig_title else '_'.join(groups or ['all_samples']))}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()

    return results


plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Adams/Bowman"],
                  fig_title="La Jolla vs Adams/Bowman")
pcoa_pnw_mw = plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["Pacific Northwest", "Monterey Wharf"],
                  fig_title="Pacific Northwest vs Monterey Wharf")
plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Warm Water Loop", "Adams/Bowman", "Raw"],
                  fig_title="La Jolla, Warm Water Loop, Adams/Bowman, Raw")

plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined,
                  groups=["La Jolla", "Warm Water Loop", "Pacific Northwest", "Raw", "Chilled Raw/PNW", "Ozonated Raw", "Gulf System"],
                  fig_title="Birch Aquarium Tank Water Systems")

plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, groups=["La Jolla", "Warm Water Loop", "Pacific Northwest", "Raw", "Ozonated Raw"], fig_title = "Birch Aquarium Tank Water Systems (n>3)")

# full-picture overview, for a single orienting slide
plot_unifrac_pcoa(wtd_combined, unw_combined, meta_combined, fig_title="Overview: All Samples")

pcoa_scripps = plot_unifrac_pcoa(
    wtd_combined, unw_combined, meta_combined,
    groups=["La Jolla", "Warm Water Loop", "Raw", "Adams/Bowman"],
    fig_title="Aquarium Tanks vs. Scripps Pier",
    rename_groups={"Adams/Bowman": "Scripps Pier"}
)

four_groups = ["La Jolla", "Warm Water Loop", "Pacific Northwest", "Raw"]

pcoa_4grp = plot_unifrac_pcoa(
    wtd_combined, unw_combined, meta_combined,
    groups=four_groups,
    fig_title="Birch Aquarium Tank Water Systems (n>3)",
    # unweighted UniFrac axis signs are arbitrary; flip both so the
    # unweighted panel visually tracks the weighted panel next to it
    flip_unweighted_pc1=False,
    flip_unweighted_pc2=False,
)

print("\n=== La Jolla, Warm Water Loop, Pacific Northwest, Raw (all four tank systems) ===")
print("--- Weighted UniFrac ---")
res_4grp_wtd, r2_4grp_wtd, disp_4grp_wtd = test_unifrac_groups(
    meta_combined, wtd_combined, "tank_source", four_groups
)
print("--- Unweighted UniFrac ---")
res_4grp_unw, r2_4grp_unw, disp_4grp_unw = test_unifrac_groups(
    meta_combined, unw_combined, "tank_source", four_groups
)

# --------------------------------------------------------------------------
# PC1 / PC2 driver analysis (eta-squared metadata drivers + species/genus
# taxon correlates, exactly as in pc_axis_drivers.ipynb) for the three PCoA
# figures of interest: Pacific Northwest vs. Monterey Wharf, Aquarium Tanks
# vs. Scripps Pier, and the four-group Birch tank water systems figure.
# Each call prints the top metadata/taxon drivers and writes two CSVs
# (pc_axis_categorical_drivers_<group>.csv, pc_axis_taxon_drivers_<group>.csv)
# plus one bar chart per metric x axis x taxonomic level.
# --------------------------------------------------------------------------

cat_pnw_mw, taxon_pnw_mw = run_pc_driver_analysis(
    "Pacific Northwest vs Monterey Wharf", pcoa_pnw_mw, meta_combined, coll_species, coll_genus
)

cat_scripps, taxon_scripps = run_pc_driver_analysis(
    "Aquarium Tanks vs Scripps Pier", pcoa_scripps, meta_combined, coll_species, coll_genus
)

cat_4grp, taxon_4grp = run_pc_driver_analysis(
    "Birch Aquarium Tank Water Systems (n>3)", pcoa_4grp, meta_combined, coll_species, coll_genus
)

alpha_df = pd.DataFrame({"faith_pd": faith}).join(meta_combined[["tank_source"]])

pairs = [("La Jolla", "Adams/Bowman"), ("Pacific Northwest", "Monterey Wharf"), ("Raw", "Adams/Bowman")]
fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4))
for ax, (tank, source) in zip(axes, pairs):
    sub_alpha = alpha_df[alpha_df["tank_source"].isin([tank, source])]
    sub_alpha.boxplot(column="faith_pd", by="tank_source", ax=ax)
    ax.set_title(f"{tank} vs. {source}")
    ax.set_xlabel("")
    groups = [grp["faith_pd"].values for _, grp in sub_alpha.groupby("tank_source")]
    stat, p = stats.kruskal(*groups)
    print(f"{tank} vs. {source}: Kruskal-Wallis H={stat:.3f}, p={p:.4f}")
    ax.text(0.5, 0.02, f"Kruskal-Wallis p={p:.4f}", transform=ax.transAxes, ha="center", fontsize=9)
plt.suptitle("")
plt.tight_layout()
plt.savefig(f"{BASE}/faith_pd_tank_vs_seawater_source.png", dpi=200)
plt.show()

# Create alpha-diversity dataframe
alpha_df = pd.DataFrame({"faith_pd": faith}).join(
    meta_combined[["tank_source"]]
)

# Select groups to include
selected_groups = [
    "Adams/Bowman",
    "La Jolla",
    "Warm Water Loop",
    "Raw"
]

sub_alpha = alpha_df[
    alpha_df["tank_source"].isin(selected_groups)
].copy()

# Rename Adams/Bowman
sub_alpha["tank_source"] = sub_alpha["tank_source"].replace(
    {"Adams/Bowman": "Scripps Pier"}
)

# Set plotting order
plot_order = ["Scripps Pier", "La Jolla", "Warm Water Loop", "Raw"]

# Plot
fig, ax = plt.subplots(figsize=(9, 6))

data = [
    sub_alpha.loc[sub_alpha["tank_source"] == group, "faith_pd"].dropna()
    for group in plot_order
]

bp = ax.boxplot(
    data,
    tick_labels=plot_order,
    patch_artist=True,
    showfliers=True
)

# Style
for box in bp["boxes"]:
    box.set_facecolor("steelblue")
    box.set_alpha(0.7)

ax.set_title("Phylogenetic Diversity Across Aquarium Water Systems", fontsize=14)
ax.set_xlabel("Water Source")
ax.set_ylabel("Faith's Phylogenetic Diversity")

# Kruskal-Wallis test across all four groups
groups = [values.values for values in data if len(values) > 0]
stat, p = stats.kruskal(*groups)

ax.text(
    0.5, 0.97,
    f"Kruskal-Wallis H = {stat:.2f}, p = {p:.4g}",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=11
)

plt.tight_layout()
plt.savefig(f"{BASE}/faith_pd_all_water_systems.png", dpi=200)
plt.show()

# Print sample sizes
print("Sample sizes:")
print(sub_alpha.groupby("tank_source")["faith_pd"].count())

print(f"\nKruskal-Wallis H = {stat:.3f}, p = {p:.4g}")

# coll_species (species-level collapsed abundance table) was already built
# earlier, right after the four-group PCoA, for the PC-driver analysis.

def run_plot_ancombc(coll, meta, group_col="tank_source", group_a="La Jolla", group_b="Adams/Bowman",
                      level="genus", top_n=15, min_samples=3, rank_by="lfc",
                      significant_only=False, q_threshold=0.05, figsize=None, save=None):
    """Run ANCOM-BC2 and plot differential abundance between two groups.
    group_a is compared against group_b (reference). Positive LFC = higher in group_a."""

    common = coll.index.intersection(meta.index)
    meta_sub = meta.loc[common].copy()
    table = coll.loc[common].copy()

    keep = meta_sub[group_col].isin([group_a, group_b])
    meta_sub = meta_sub.loc[keep].copy()
    table = table.loc[meta_sub.index].copy()

    meta_sub = meta_sub[[group_col]].dropna()
    table = table.loc[meta_sub.index]

    counts = meta_sub[group_col].value_counts()
    if group_a not in counts or group_b not in counts:
        raise ValueError(f"Both groups must be present. Found:\n{counts}")
    print("Sample counts:")
    print(counts)

    meta_sub[group_col] = pd.Categorical(meta_sub[group_col], categories=[group_b, group_a])

    usable = (table > 0).sum(axis=0) >= min_samples
    table = table.loc[:, usable]
    if table.shape[1] == 0:
        raise ValueError("No taxa remain after prevalence filtering.")
    if table.isna().any().any():
        raise ValueError("Abundance table contains missing values.")
    if (table < 0).any().any():
        raise ValueError("Abundance table contains negative values.")
    if (table.sum(axis=1) <= 0).any():
        raise ValueError("Some samples have zero total abundance.")

    print(f"\nANCOM-BC2 input: {len(table)} samples, {table.shape[1]} taxa, "
          f"{level} level, {group_a} vs. {group_b}")

    ancom_result = ancombc2(table=table, metadata=meta_sub, formula=group_col, p_adjust="bh", alpha=q_threshold)
    ancom_df = ancom_result.result

    res_df = ancom_df.reset_index()
    coef = f"{group_col}[T.{group_a}]"
    plot_df = res_df[res_df["Covariate"] == coef].copy()
    if plot_df.empty:
        raise ValueError(f"No results found for coefficient {coef}. Check the ANCOM-BC2 output.")

    plot_df = plot_df.rename(columns={"FeatureID": "taxon", "Log(FC)": "lfc", "SE": "se", "qvalue": "q"})
    plot_df = plot_df.dropna(subset=["lfc", "se", "q"])
    if plot_df.empty:
        raise ValueError("No complete ANCOM-BC2 results available.")

    plot_df["ci"] = 1.96 * plot_df["se"]
    plot_df["significant"] = plot_df["q"] < q_threshold
    if significant_only:
        plot_df = plot_df[plot_df["significant"]].copy()
    if plot_df.empty:
        raise ValueError("No taxa remain after significance filtering.")

    if rank_by == "lfc":
        top = plot_df.loc[plot_df["lfc"].abs().nlargest(top_n).index].copy()
    elif rank_by == "q":
        top = plot_df.nsmallest(top_n, "q").copy()
    else:
        raise ValueError("rank_by must be 'lfc' or 'q'.")
    top = top.sort_values("lfc", ascending=False)

    colors = ["#2e7d32" if x > 0 else "#c62828" for x in top["lfc"]]

    def short(name):
        ranks = [r for r in str(name).split("; ") if len(r) > 3]
        return ranks[-1] if ranks else str(name)

    labels = [short(t) + (" *" if q < q_threshold else "") for t, q in zip(top["taxon"], top["q"])]

    if figsize is None:
        figsize = (8, 0.4 * len(top) + 1.8)
    fig, ax = plt.subplots(figsize=figsize)
    ypos = np.arange(len(top))
    ax.barh(ypos, top["lfc"], xerr=top["ci"], color=colors, ecolor="black", capsize=4)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("ANCOM-BC2 log fold change")
    ax.set_title(f"{level.capitalize()}-level taxa: {group_a} vs {group_b}")
    ax.legend(handles=[Patch(color="#2e7d32", label=f"Higher in {group_a}"),
                        Patch(color="#c62828", label=f"Higher in {group_b}")], loc="lower right")
    plt.tight_layout()
    if save is not None:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    plt.show()

    return ancom_df, plot_df, top

# La Jolla tanks vs. their real seawater source
ancom_lj_ab, plot_lj_ab, top_lj_ab = run_plot_ancombc(
    coll=coll_species, meta=meta_combined, group_col="tank_source",
    group_a="La Jolla", group_b="Adams/Bowman", level="species", top_n=15, min_samples=3,
    save=f"{BASE}/ancombc2_la_jolla_vs_adams_bowman_species.png"
)

# Pacific Northwest tanks vs. their real seawater source
ancom_pnw_mw, plot_pnw_mw, top_pnw_mw = run_plot_ancombc(
    coll=coll_species, meta=meta_combined, group_col="tank_source",
    group_a="Pacific Northwest", group_b="Monterey Wharf", level="species", top_n=15, min_samples=3,
    save=f"{BASE}/ancombc2_pacific_northwest_vs_monterey_wharf_species.png"
)

# Warm Water Loop vs. Adams/Bowman (Warm Water Loop likely draws from the same
# coastal intake as La Jolla; Adams/Bowman is the nearest real seawater reference)
ancom_wwl_ab, plot_wwl_ab, top_wwl_ab = run_plot_ancombc(
    coll=coll_species, meta=meta_combined, group_col="tank_source",
    group_a="Warm Water Loop", group_b="Adams/Bowman", level="species", top_n=15, min_samples=3,
    save=f"{BASE}/ancombc2_warm_water_loop_vs_adams_bowman_species.png"
)

# Raw vs scripps pier (should be most similar)
ancom_raw_ab, plot_raw_ab, top_raw_ab = run_plot_ancombc(
    coll=coll_species, meta=meta_combined, group_col="tank_source",
    group_a="Raw", group_b="Adams/Bowman", level="species", top_n=15, min_samples=3,
    save=f"{BASE}/ancombc2_raw_vs_adams_bowman_species.png"
)

def compare_group_similarity(df, meta, groups, group_col="tank_source", exclude_zeros=None,
                              similarity_metric="abundance", top_n=None, plot=True,
                              epsilon=1e-10, figsize=(8, 6)):
    """Rank species by how similar their mean abundance/prevalence is across `groups`."""
    meta_sub = meta[meta[group_col].isin(groups)].copy()
    common_samples = meta_sub.index.intersection(df.index)
    meta_sub = meta_sub.loc[common_samples]
    abund_sub = df.loc[common_samples]

    missing_groups = [g for g in groups if g not in meta_sub[group_col].values]
    if missing_groups:
        raise ValueError(f"No samples found for: {missing_groups}")
    print("Sample counts:")
    print(meta_sub[group_col].value_counts())

    means = abund_sub.groupby(meta_sub[group_col]).mean().reindex(groups)
    prevalence = pd.DataFrame({
        g: (abund_sub.loc[meta_sub[group_col] == g] > 0).mean() for g in groups
    })

    results = pd.DataFrame(index=df.columns)
    for g in groups:
        results[f"{g}_mean"] = means.loc[g]
        results[f"{g}_prevalence"] = prevalence[g]

    mean_cols = [f"{g}_mean" for g in groups]
    prevalence_cols = [f"{g}_prevalence" for g in groups]

    results["abundance_difference"] = results[mean_cols].max(axis=1) - results[mean_cols].min(axis=1)
    results["prevalence_difference"] = results[prevalence_cols].max(axis=1) - results[prevalence_cols].min(axis=1)

    for i, group_a in enumerate(groups):
        for group_b in groups[i + 1:]:
            results[f"log2FC_{group_a}_vs_{group_b}"] = np.log2(
                (results[f"{group_a}_mean"] + epsilon) / (results[f"{group_b}_mean"] + epsilon)
            )

    if exclude_zeros == "any":
        results = results[(results[mean_cols] > 0).all(axis=1)]
    elif exclude_zeros == "all":
        results = results[(results[mean_cols] == 0).all(axis=1)]
    elif exclude_zeros is not None:
        raise ValueError("exclude_zeros must be None, 'any', or 'all'")

    abundance_scale = results["abundance_difference"].max()
    prevalence_scale = results["prevalence_difference"].max()
    results["abundance_difference_scaled"] = results["abundance_difference"] / abundance_scale if abundance_scale > 0 else 0
    results["prevalence_difference_scaled"] = results["prevalence_difference"] / prevalence_scale if prevalence_scale > 0 else 0
    results["combined_difference"] = (results["abundance_difference_scaled"] + results["prevalence_difference_scaled"]) / 2

    metric_columns = {"abundance": "abundance_difference", "prevalence": "prevalence_difference", "combined": "combined_difference"}
    if similarity_metric not in metric_columns:
        raise ValueError("similarity_metric must be 'abundance', 'prevalence', or 'combined'")
    rank_column = metric_columns[similarity_metric]

    results = results.sort_values(rank_column, ascending=True).copy()
    results.insert(0, "similarity_rank", range(1, len(results) + 1))
    if top_n is not None:
        results = results.head(top_n)

    print(f"\nTop {len(results)} species ranked by {similarity_metric} similarity:")
    print(results[mean_cols + ["abundance_difference"]])
    print(results.to_string())

    if plot and len(groups) == 2:
        x_col, y_col = f"{groups[0]}_mean", f"{groups[1]}_mean"
        plt.figure(figsize=figsize)
        plt.scatter(results[x_col], results[y_col], alpha=0.5, s=20)
        max_val = max(results[x_col].max(), results[y_col].max())
        plt.plot([0, max_val], [0, max_val], linestyle="--", color="red")
        plt.xlabel(f"Mean abundance - {groups[0]}")
        plt.ylabel(f"Mean abundance - {groups[1]}")
        plt.title(f"Species similarity: {groups[0]} vs {groups[1]}")
        plt.tight_layout()
        plt.show()

    return results.index.tolist()


similar_lj_ab = compare_group_similarity(
    df=df, meta=meta_combined, groups=["La Jolla", "Adams/Bowman"],
    similarity_metric="abundance", exclude_zeros="any", top_n=20, plot=True
)

similar_pnw_mw = compare_group_similarity(
    df=df, meta=meta_combined, groups=["Pacific Northwest", "Monterey Wharf"],
    similarity_metric="abundance", exclude_zeros="any", top_n=20, plot=True
)

similar_raw_ab = compare_group_similarity(
    df=df, meta=meta_combined, groups=["Raw", "Adams/Bowman"],
    similarity_metric="abundance", exclude_zeros="any", top_n=20, plot=True
)

