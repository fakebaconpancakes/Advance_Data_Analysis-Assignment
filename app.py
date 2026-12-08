import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Advanced Data Analytics — Bank Marketing & Text Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_PATH = DATA_DIR / "bank_marketing_clusters_k6.csv"

# Task A exported summaries
A1_SUMMARY_PATH = DATA_DIR / "task_a1_summary.json"
A1_JOB_RATES_PATH = DATA_DIR / "task_a1_job_subscription_rates.csv"
A1_MACRO_PATH = DATA_DIR / "task_a1_macro_by_outcome.csv"
A1_CORR_PATH = DATA_DIR / "task_a1_correlation_matrix.csv"
PCA_VARIANCE_PATH = DATA_DIR / "task_a_pca_variance.csv"
PCA_LOADINGS_PATH = DATA_DIR / "task_a_pca_loadings.csv"

# Task B exported summaries
topics_path = DATA_DIR / "nmf_topics_summary.csv"
presence_path = DATA_DIR / "nmf_topic_presence.csv"
eval_path = DATA_DIR / "nmf_topic_selection.csv"
top_words_path = DATA_DIR / "nmf_top_words.csv"
SAMPLE_PATH = DATA_DIR / "newsgroups_sample.csv"


@st.cache_data
def load_data(csv_path: Path) -> pd.DataFrame:
  return pd.read_csv(csv_path)


@st.cache_data
def load_json(json_path: Path) -> dict:
  with open(json_path, encoding="utf-8") as f:
    return json.load(f)


@st.cache_data
def load_macro_summary(csv_path: Path) -> pd.DataFrame:
  return pd.read_csv(csv_path, header=[0, 1], index_col=0)


def sample_for_scatter(frame: pd.DataFrame, key: str) -> pd.DataFrame:
  """Safely choose a scatter sample size even when filtered_df has <= 100 rows."""
  max_pts = min(10000, len(frame))
  if max_pts <= 10:
    st.caption(f"Showing all {len(frame)} filtered records.")
    return frame
  min_pts = 100 if max_pts > 100 else 1
  default_pts = min(3000, max_pts)
  step_pts = 100 if max_pts >= 200 else 1
  sample_n = st.slider(
      "Points to plot:",
      min_value=min_pts,
      max_value=max_pts,
      value=default_pts,
      step=step_pts,
      key=key,
  )
  return frame.sample(n=sample_n, random_state=42)


if not DATA_PATH.exists():
  st.error(f"Dataset not found at: `{DATA_PATH}`")
  st.stop()

df = load_data(DATA_PATH)

# Identify common column names flexibly
cluster_col = next(
    (c for c in ["cluster", "Cluster", "kmeans_cluster", "label"] if c in df.columns),
    None,
)
cluster_label_col = "Cluster_Label" if "Cluster_Label" in df.columns else None
target_col = next(
    (c for c in ["y", "subscribed", "target", "y_binary"] if c in df.columns),
    None,
)
pc_cols = [
    c
    for c in df.columns
    if c.upper().startswith("PC") and pd.api.types.is_numeric_dtype(df[c])
]
num_cols = [
    c
    for c in df.select_dtypes(include=[np.number]).columns
    if c not in {cluster_col, *pc_cols}
]
cat_cols = [
    c
    for c in df.select_dtypes(exclude=[np.number]).columns
    if c not in {target_col, cluster_label_col}
]

cluster_label_map = {}
if cluster_col is not None and cluster_label_col is not None:
  cluster_label_map = (
      df[[cluster_col, cluster_label_col]]
      .drop_duplicates()
      .set_index(cluster_col)[cluster_label_col]
      .to_dict()
  )

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Select Section:",
    [
        "Task A: Dataset Overview",
        "Task A1: EDA",
        "Task A2: PCA",
        "Task A3: Clustering (k=6)",
        "Task B: Dataset Overview",
        "Task B1: Text Dataset Exploration",
        "Task B2: NMF Topic Modelling",
    ],
)

# --- Sidebar Filters (only shown for Task A2 and Task A3) ---
filtered_df = df.copy()

if section in ("Task A2: PCA", "Task A3: Clustering (k=6)"):
  st.sidebar.markdown("---")
  st.sidebar.subheader("Filters")

  if cluster_col is not None:
    all_clusters = sorted(filtered_df[cluster_col].dropna().unique().tolist())
    selected_clusters = st.sidebar.multiselect(
        "Cluster",
        options=all_clusters,
        default=all_clusters,
        format_func=(
            lambda c: f"{c} — {cluster_label_map[c]}"
            if c in cluster_label_map
            else str(c)
        ),
    )
    filtered_df = (
        filtered_df[filtered_df[cluster_col].isin(selected_clusters)]
        if selected_clusters
        else filtered_df.iloc[0:0]
    )

  if "job" in filtered_df.columns:
    all_jobs = sorted(filtered_df["job"].dropna().unique().tolist())
    selected_jobs = st.sidebar.multiselect(
        "Job", options=all_jobs, default=all_jobs
    )
    filtered_df = (
        filtered_df[filtered_df["job"].isin(selected_jobs)]
        if selected_jobs
        else filtered_df.iloc[0:0]
    )

  st.sidebar.write(f"**Filtered records:** {len(filtered_df):,} / {len(df):,}")


# ==============================================================================
# TASK A: DATASET OVERVIEW
# ==============================================================================
if section == "Task A: Dataset Overview":
  st.title("Task A — Bank Marketing Dataset Overview")
  st.caption(
      "Source: [UCI Machine Learning Repository — Bank Marketing]"
      "(https://archive.ics.uci.edu/dataset/222/bank+marketing) "
      "(`bank-additional-full.csv`)"
  )

  a1_summary = load_json(A1_SUMMARY_PATH) if A1_SUMMARY_PATH.exists() else {}
  raw_rows = (
      a1_summary["raw_shape"][0]
      if a1_summary.get("raw_shape")
      else len(df)
  )
  sub_rate = (
      a1_summary["target_distribution"]["yes"]["pct"]
      if "target_distribution" in a1_summary and "yes" in a1_summary["target_distribution"]
      else (
          round((df[target_col] == "yes").mean() * 100, 2)
          if target_col is not None
          else None
      )
  )

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Raw Records", f"{raw_rows:,}")
  c2.metric("Cleaned Records", f"{len(df):,}")
  c3.metric(
      "Subscription Rate (`yes`)",
      f"{sub_rate:.2f}%" if sub_rate is not None else "N/A",
  )
  c4.metric(
      "Clusters (`k`)",
      f"{df[cluster_col].nunique()}" if cluster_col is not None else "N/A",
  )

  st.markdown(
      """
      * **Data Cleaning:** Removed 12 exact duplicate rows and four zero-duration calls, leaving 41,172 records and engineered the binary `previously_contacted` indicator from `pdays = 999`.
      * **Dimensionality Reduction (PCA):** Standardised `9` numerical features and retained `6` principal components (`PC1`–`PC6`) preserving `94.93%` of total variance.
      * **Clustering:** Applied K-Means (`k = 6`) on `PC1`–`PC6` to segment clients into `6` actionable behavioural/macroeconomic profiles.
      """
  )

  st.subheader("Processed Dataset Preview")
  st.dataframe(df.head(100), use_container_width=True)


# ==============================================================================
# TASK A1: EXPLORATORY DATA ANALYSIS
# ==============================================================================
elif section == "Task A1: EDA":
  st.title("Task A1 — Exploratory Data Analysis")

  if target_col is not None:
    st.subheader(f"1. Target Distribution (`{target_col}`)")
    vc = df[target_col].value_counts(dropna=False)
    pct = (df[target_col].value_counts(normalize=True, dropna=False) * 100).round(2)
    target_summary = pd.DataFrame({"Count": vc, "Percentage (%)": pct})

    col_l, col_r = st.columns([1, 1.3])
    with col_l:
      st.dataframe(target_summary, use_container_width=True)
    with col_r:
      fig, ax = plt.subplots(figsize=(6, 3.5))
      sns.barplot(x=vc.index.astype(str), y=vc.values, palette="Set2", ax=ax)
      ax.set_xlabel(target_col)
      ax.set_ylabel("Count")
      ax.set_title(f"Distribution of {target_col} (88.73% No vs 11.27% Yes)")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

  if A1_JOB_RATES_PATH.exists():
    st.markdown("---")
    st.subheader("2. Subscription Rate by Job Category")
    job_rates_df = load_data(A1_JOB_RATES_PATH)
    col_l, col_r = st.columns([1, 1.4])
    with col_l:
      st.dataframe(job_rates_df, use_container_width=True)
    with col_r:
      plot_jobs = job_rates_df.sort_values("subscription_rate_pct", ascending=True)
      fig, ax = plt.subplots(figsize=(7, 4.2))
      ax.barh(
          plot_jobs["job"].astype(str),
          plot_jobs["subscription_rate_pct"],
          color="#4C72B0",
      )
      ax.set_xlabel("Subscription Rate (%)")
      ax.set_ylabel("Job")
      ax.set_title("Term Deposit Subscription Rate by Job (%)")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

  if cat_cols:
    st.markdown("---")
    st.subheader("3. Categorical Feature Breakdown")
    chosen_cat = st.selectbox("Select categorical column:", cat_cols)
    cat_counts = df[chosen_cat].value_counts(dropna=False).head(15)

    col_l, col_r = st.columns([1, 1.4])
    with col_l:
      st.dataframe(
          cat_counts.rename("Count").to_frame(), use_container_width=True
      )
    with col_r:
      fig, ax = plt.subplots(figsize=(7, 4))
      sns.barplot(
          x=cat_counts.values,
          y=cat_counts.index.astype(str),
          palette="viridis",
          ax=ax,
      )
      ax.set_xlabel("Count")
      ax.set_ylabel(chosen_cat)
      ax.set_title(f"Top Categories in {chosen_cat}")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

  if target_col is not None and num_cols:
    st.markdown("---")
    st.subheader("4. Numerical & Macroeconomic Features by Subscription Outcome")
    if A1_MACRO_PATH.exists():
      macro_raw = load_macro_summary(A1_MACRO_PATH)
      macro_flat = macro_raw.loc[:, (slice(None), ["mean", "median"])].round(3)
      macro_flat.columns = [f"{col}_{stat}" for col, stat in macro_flat.columns]
      st.dataframe(macro_flat, use_container_width=True)

    chosen_num = st.selectbox(
        "Compare feature distribution by subscription outcome (`y`):",
        options=num_cols,
        index=num_cols.index("euribor3m") if "euribor3m" in num_cols else 0,
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.boxplot(data=df, x=target_col, y=chosen_num, palette="Set2", ax=ax)
    ax.set_title(f"{chosen_num} by Subscription Outcome ({target_col})")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

  if len(num_cols) >= 2:
    st.markdown("---")
    st.subheader("5. Numerical Correlation Heatmap")
    corr_df = (
        load_data(A1_CORR_PATH).set_index(load_data(A1_CORR_PATH).columns[0])
        if A1_CORR_PATH.exists()
        else df[num_cols].corr()
    )
    avail_corr_cols = [c for c in corr_df.columns if c in num_cols or A1_CORR_PATH.exists()]
    corr_cols = st.multiselect(
        "Select numerical columns:",
        options=avail_corr_cols,
        default=avail_corr_cols[: min(8, len(avail_corr_cols))],
    )
    if len(corr_cols) >= 2:
      fig, ax = plt.subplots(figsize=(8.5, 5.2))
      sns.heatmap(
          corr_df.loc[corr_cols, corr_cols],
          annot=True,
          fmt=".2f",
          cmap="coolwarm",
          center=0,
          ax=ax,
      )
      ax.set_title("Correlation Matrix")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)


# ==============================================================================
# TASK A2: PCA
# ==============================================================================
elif section == "Task A2: PCA":
  st.title("Task A2 — Principal Component Analysis (PCA)")

  if filtered_df.empty:
    st.warning("No records match the current sidebar filter.")
    st.stop()

  pca_var_df = load_data(PCA_VARIANCE_PATH) if PCA_VARIANCE_PATH.exists() else pd.DataFrame()
  pca_load_df = load_data(PCA_LOADINGS_PATH) if PCA_LOADINGS_PATH.exists() else pd.DataFrame()

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Input Numerical Features", f"{len(pca_load_df)}" if not pca_load_df.empty else "9")
  c2.metric("Retained Components", f"{len(pc_cols)}" if pc_cols else "6")
  cum_var_6 = (
      pca_var_df.loc[pca_var_df["Component"] == "PC6", "Cumulative_Variance_%"].iloc[0]
      if not pca_var_df.empty and "PC6" in pca_var_df["Component"].values
      else None
  )
  c3.metric(
      "Cumulative Variance (PC1–PC6)",
      f"{cum_var_6:.2f}%" if cum_var_6 is not None else "94.93%",
  )
  c4.metric("Filtered Records", f"{len(filtered_df):,}")

  if not pca_var_df.empty:
    st.subheader("1. Explained Variance & Scree Analysis")
    col_l, col_r = st.columns(2)
    with col_l:
      fig, ax = plt.subplots(figsize=(6.5, 4))
      ax.plot(
          pca_var_df["Component"],
          pca_var_df["Explained_Variance"],
          marker="o",
          color="#4C72B0",
      )
      ax.axhline(1.0, color="#C44E52", linestyle="--", label="Kaiser Criterion (1.0)")
      ax.set_xlabel("Principal Component")
      ax.set_ylabel("Eigenvalue (Explained Variance)")
      ax.set_title("PCA Scree Plot")
      ax.legend()
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

    with col_r:
      fig, ax = plt.subplots(figsize=(6.5, 4))
      ax.plot(
          pca_var_df["Component"],
          pca_var_df["Cumulative_Variance_%"],
          marker="s",
          color="#55A868",
      )
      ax.axhline(90.0, color="#DD8452", linestyle="--", label="90% Threshold")
      ax.set_xlabel("Principal Component")
      ax.set_ylabel("Cumulative Variance (%)")
      ax.set_ylim(0, 105)
      ax.set_title("Cumulative Explained Variance (%)")
      ax.legend()
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

    st.dataframe(pca_var_df, use_container_width=True)

  if not pca_load_df.empty:
    st.markdown("---")
    st.subheader("2. Component Loadings")
    load_mat = pca_load_df.set_index(pca_load_df.columns[0])
    retained_cols = [c for c in pc_cols if c in load_mat.columns] or load_mat.columns[:6].tolist()
    n_show = st.slider(
        "Number of components to display in loadings heatmap:",
        min_value=2,
        max_value=len(load_mat.columns),
        value=min(6, len(retained_cols)),
    )
    show_pcs = load_mat.columns[:n_show]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(
        load_mat[show_pcs],
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
    )
    ax.set_title(f"PCA Component Loadings (PC1–{show_pcs[-1]})")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(load_mat, use_container_width=True)

  st.markdown("---")
  st.subheader("3. Interactive 2D PCA Projection")
  if len(pc_cols) >= 2:
    col1, col2, col3 = st.columns(3)
    with col1:
      x_pc = st.selectbox("X-axis component:", pc_cols, index=0)
    with col2:
      y_pc = st.selectbox("Y-axis component:", pc_cols, index=1)
    with col3:
      hue_options = (
          [None]
          + ([cluster_label_col] if cluster_label_col else [])
          + ([cluster_col] if cluster_col else [])
          + ([target_col] if target_col else [])
          + cat_cols[:5]
      )
      default_hue_idx = 1 if (cluster_label_col or cluster_col) else 0
      hue_col = st.selectbox("Color points by:", options=hue_options, index=default_hue_idx)

    plot_df = sample_for_scatter(filtered_df, key="pca_scatter_n")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.scatterplot(
        data=plot_df,
        x=x_pc,
        y=y_pc,
        hue=hue_col,
        palette="tab10",
        alpha=0.6,
        s=20,
        ax=ax,
    )
    ax.set_title(f"{x_pc} vs {y_pc}")
    if hue_col is not None:
      ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
  else:
    st.info(
        "No `PC*` columns found in `bank_marketing_clusters_k6.csv`. "
        "Available numerical columns are shown below instead."
    )
    if num_cols:
      st.dataframe(filtered_df[num_cols].describe().T, use_container_width=True)


# ==============================================================================
# TASK A3: CLUSTERING (k = 6)
# ==============================================================================
elif section == "Task A3: Clustering (k=6)":
  st.title("Task A3 — K-Means Clustering (`k = 6`)")

  if filtered_df.empty:
    st.warning("No records match the current sidebar filter.")
    st.stop()

  if cluster_col is not None:
    st.subheader("1. Cluster Profiles, Sizes & Subscription Rates")
    group_cols = [cluster_col, cluster_label_col] if cluster_label_col else [cluster_col]

    if target_col is not None:
      profile_df = (
          filtered_df.assign(_sub=(filtered_df[target_col] == "yes").astype(int))
          .groupby(group_cols, as_index=False)
          .agg(Records=(cluster_col, "count"), Subscribed=("_sub", "sum"))
      )
      profile_df["Share (%)"] = (
          profile_df["Records"] / len(filtered_df) * 100
      ).round(2)
      profile_df["Subscription Rate (%)"] = (
          profile_df["Subscribed"] / profile_df["Records"] * 100
      ).round(2)
    else:
      profile_df = (
          filtered_df.groupby(group_cols, as_index=False)
          .size()
          .rename(columns={"size": "Records"})
      )
      profile_df["Share (%)"] = (
          profile_df["Records"] / len(filtered_df) * 100
      ).round(2)

    profile_df = profile_df.sort_values(cluster_col).reset_index(drop=True)
    st.dataframe(profile_df, use_container_width=True)

    y_label_series = (
        profile_df[cluster_label_col].astype(str)
        if cluster_label_col
        else "Cluster " + profile_df[cluster_col].astype(str)
    )

    col_l, col_r = st.columns(2)
    with col_l:
      fig, ax = plt.subplots(figsize=(6.8, 4))
      ax.barh(y_label_series[::-1], profile_df["Records"][::-1], color="#4C72B0")
      ax.set_xlabel("Number of Clients")
      ax.set_title("Cluster Sizes")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

    with col_r:
      if "Subscription Rate (%)" in profile_df.columns:
        order_df = profile_df.sort_values("Subscription Rate (%)", ascending=True)
        order_labels = (
            order_df[cluster_label_col].astype(str)
            if cluster_label_col
            else "Cluster " + order_df[cluster_col].astype(str)
        )
        fig, ax = plt.subplots(figsize=(6.8, 4))
        ax.barh(order_labels, order_df["Subscription Rate (%)"], color="#55A868")
        ax.set_xlabel("Subscription Rate (%)")
        ax.set_title("Term Deposit Subscription Rate by Cluster (%)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if len(pc_cols) >= 2:
      st.markdown("---")
      st.subheader("2. Clusters in PCA Space (`PC1` vs `PC2`)")
      plot_df = sample_for_scatter(filtered_df, key="cluster_pca_n")
      hue_field = cluster_label_col if cluster_label_col else cluster_col
      fig, ax = plt.subplots(figsize=(8.5, 5))
      sns.scatterplot(
          data=plot_df,
          x=pc_cols[0],
          y=pc_cols[1],
          hue=hue_field,
          palette="tab10",
          alpha=0.6,
          s=20,
          ax=ax,
      )
      ax.set_title(f"K-Means Clusters Projected onto {pc_cols[0]} & {pc_cols[1]}")
      ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

    if num_cols:
      st.markdown("---")
      st.subheader("3. Mean Feature Values by Cluster")
      means = filtered_df.groupby(group_cols)[num_cols].mean().round(2)
      st.dataframe(means, use_container_width=True)

      metric_col = st.selectbox("Select feature to compare across clusters:", num_cols)
      x_field = cluster_label_col if cluster_label_col else cluster_col
      fig, ax = plt.subplots(figsize=(8, 4.2))
      sns.barplot(
          data=filtered_df,
          x=x_field,
          y=metric_col,
          estimator=np.mean,
          errorbar=None,
          palette="Set2",
          ax=ax,
      )
      ax.set_title(f"Mean {metric_col} by Cluster")
      plt.xticks(rotation=20, ha="right")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)
  else:
    st.warning("No cluster column detected in `bank_marketing_clusters_k6.csv`.")


# ==============================================================================
# TASK B : DATASET OVERVIEW
# ==============================================================================
elif section == "Task B: Dataset Overview":
  st.title("Task B — 20 Newsgroups Text Dataset Overview")
  st.markdown(
      """
      * **Dataset Name & Source**: [20 Newsgroups Dataset](https://huggingface.co/datasets/galileo-ai/20_Newsgroups_Fixed) (or via `sklearn.datasets.fetch_20newsgroups`)
      * **Number of Text Records**: `18,846` raw documents (`17,646` cleaned documents after preprocessing)
      * **Brief Description**: A classic collection of forum posts across `20` discussion groups covering topics like computers, science, politics, sports, autos, and religion.
      * **Suitability for NMF Topic Modelling**: Posts exhibit distinct domain-specific vocabularies across subjects, allowing Non-negative Matrix Factorisation (NMF) to extract coherent, additive topics from TF-IDF representations.
      * **Preprocessing & TF-IDF Preparation:**
        * **Record Filtering:** Removed empty, duplicate, and short posts (`< 10` raw words) -> `17,737` rows
        * **Text Normalisation & Tokenisation:** Lowercased text, stripped URLs/non-letter symbols, and tokenised
        * **Token Filtering & Lemmatisation:** Removed English stopwords and short tokens (`len <= 2`), then lemmatised with WordNet
        * **Post-Cleaning Length Filter & TF-IDF:** Kept documents with `>= 5` cleaned words (`17,646` final records) and built a `3,000`-term TF-IDF matrix (`max_df=0.95`, `min_df=5`, `sublinear_tf=True`)
      """
  )

  k1, k2, k3, k4 = st.columns(4)
  k1.metric("Raw Records", "18,846")
  k2.metric("Cleaned Records", "17,646")
  k3.metric("TF-IDF Vocabulary", "3,000")
  k4.metric("Selected NMF Topics", "10")

  st.markdown("### Preprocessing & Quality Summary")
  st.markdown("#### Quality Checks Before Record Filtering")
  st.caption(
      "These checks overlap: a post can be empty, duplicated, or short at the same time. "
      "The counts describe issues detected, not separate numbers of posts removed. "
      "Posts with special symbols are normalised rather than automatically discarded."
  )
  quality_df = pd.DataFrame([
      {"Quality Check": "Empty / Whitespace Posts", "Records Flagged": 515},
      {"Quality Check": "Duplicate Text Rows", "Records Flagged": 559},
      {"Quality Check": "Short Raw Posts (<10 words)", "Records Flagged": 1054},
      {"Quality Check": "Posts with Special Symbols", "Records Flagged": 14247},
  ])
  st.dataframe(quality_df, use_container_width=True)

  st.markdown("#### Records Remaining After Preprocessing")
  prep_df = pd.DataFrame([
      {
          "Stage": "Original dataset",
          "Records Remaining": 18846,
          "Records Removed at This Stage": 0,
      },
      {
          "Stage": "Remove empty text, deduplicate stripped text, and keep >=10 raw words",
          "Records Remaining": 17737,
          "Records Removed at This Stage": 1109,
      },
      {
          "Stage": "Normalise, tokenise, remove stopwords/short tokens, lemmatise, and keep >=5 clean words",
          "Records Remaining": 17646,
          "Records Removed at This Stage": 91,
      },
  ])
  st.dataframe(prep_df, use_container_width=True)
  st.caption(
      "A total of 1,200 records were removed. The remaining 17,646 documents "
      "were represented using a 3,000-term TF-IDF matrix for NMF."
  )

  if SAMPLE_PATH.exists():
    st.markdown("### Sample Records Preview")
    news_sample = load_data(SAMPLE_PATH)
    st.dataframe(news_sample.head(10), use_container_width=True)


# ==============================================================================
# TASK B1: EXPLORATORY DATA ANALYSIS (TEXT)
# ==============================================================================
elif section == "Task B1: Text Dataset Exploration":
  st.title("Task B1 — Text Dataset Exploration")

  st.subheader("1. Cleaned Corpus Statistics (`17,646` Documents)")
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Cleaned Documents", "17,646")
  c2.metric("Mean Clean Words", "99.6")
  c3.metric("Median Clean Words", "45.0")
  c4.metric("IQR (25%–75%)", "23 – 87 words")

  if top_words_path.exists():
    st.markdown("---")
    st.subheader("2. Top Cleaned Vocabulary Frequencies (Full Corpus)")
    top_words_df = load_data(top_words_path)
    word_col = top_words_df.columns[0]
    freq_col = top_words_df.select_dtypes(include=[np.number]).columns[0]
    top_n = st.slider(
        "Top N terms to display:",
        min_value=5,
        max_value=min(30, len(top_words_df)),
        value=min(15, len(top_words_df)),
    )
    plot_words = top_words_df.head(top_n).iloc[::-1]

    col_l, col_r = st.columns([1.4, 1])
    with col_l:
      fig, ax = plt.subplots(figsize=(7.5, 4.2))
      ax.barh(plot_words[word_col].astype(str), plot_words[freq_col], color="#55A868")
      ax.set_xlabel(freq_col)
      ax.set_title(f"Top {top_n} Cleaned Terms Across 17,646 Documents")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)
    with col_r:
      st.dataframe(top_words_df.head(top_n), use_container_width=True)

  sample_df = load_data(SAMPLE_PATH) if SAMPLE_PATH.exists() else pd.DataFrame()
  if not sample_df.empty and "text" in sample_df.columns:
    st.markdown("---")
    st.subheader(f"3. Sample Subset Exploration (`{len(sample_df):,}` Preview Records)")
    sample_df = sample_df.copy()
    sample_df["word_count"] = sample_df["text"].fillna("").astype(str).str.split().str.len()

    col_l, col_r = st.columns(2)
    with col_l:
      fig, ax = plt.subplots(figsize=(6.5, 4))
      sns.histplot(sample_df["word_count"], bins=25, kde=True, color="#4C72B0", ax=ax)
      ax.set_xlabel("Words per Document")
      ax.set_ylabel("Frequency")
      ax.set_title("Raw Word Count Distribution (Sample)")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

    with col_r:
      if "category" in sample_df.columns:
        cat_vc = sample_df["category"].value_counts().head(15)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sns.barplot(x=cat_vc.values, y=cat_vc.index.astype(str), palette="viridis", ax=ax)
        ax.set_xlabel("Document Count")
        ax.set_ylabel("Newsgroup Category")
        ax.set_title("Top Categories in Sample")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
  else:
    st.info(f"Add `{SAMPLE_PATH}` with a `text` column to render sample length and category EDA.")


# ==============================================================================
# TASK B2: TOPIC MODELLING USING NMF
# ==============================================================================
elif section == "Task B2: NMF Topic Modelling":
  st.title("Task B2 — Topic Modelling Using NMF")

  # 1. Topic Count Evaluation (nmf_topic_selection.csv)
  if eval_path.exists():
    eval_df = load_data(eval_path)
    st.subheader("1. Topic Count Selection & Evaluation")

    num_eval_cols = eval_df.select_dtypes(include=[np.number]).columns.tolist()
    k_col = num_eval_cols[0] if num_eval_cols else eval_df.columns[0]
    metric_eval_cols = [c for c in num_eval_cols if c != k_col]

    if metric_eval_cols:
      cols = st.columns(min(2, len(metric_eval_cols)))
      for idx, m_col in enumerate(metric_eval_cols[:2]):
        with cols[idx]:
          fig, ax = plt.subplots(figsize=(6, 3.8))
          ax.plot(
              eval_df[k_col],
              eval_df[m_col],
              marker="o",
              color="#4C72B0" if idx == 0 else "#55A868",
          )
          ax.set_xlabel(k_col)
          ax.set_ylabel(m_col)
          ax.set_title(f"{m_col} by {k_col}")
          plt.tight_layout()
          st.pyplot(fig)
          plt.close(fig)

    st.dataframe(eval_df, use_container_width=True)
  else:
    st.warning(f"Missing `{eval_path}`.")

  # 2. Discovered Topics & Top Words (nmf_topics_summary.csv)
  st.markdown("---")
  st.subheader("2. Discovered Topics, Labels & Top Terms")
  if topics_path.exists():
    topics_df = load_data(topics_path)
    label_col = next(
        (c for c in ["Label", "Assigned_Label", "Topic_Label", "Topic"] if c in topics_df.columns),
        topics_df.columns[0],
    )
    selected_topic = st.selectbox(
        "Inspect Topic:", topics_df[label_col].astype(str).tolist()
    )
    chosen_row = topics_df[topics_df[label_col].astype(str) == selected_topic].iloc[0]

    col_l, col_r = st.columns([1, 1.3])
    with col_l:
      for col_name, val in chosen_row.items():
        st.write(f"**{col_name}:** {val}")
    with col_r:
      if "Top_10_Words" in chosen_row and "Top_Word_Weights" in chosen_row:
        words = [w.strip() for w in str(chosen_row["Top_10_Words"]).split(",")]
        weights = [float(w.strip()) for w in str(chosen_row["Top_Word_Weights"]).split(",")]
        if len(words) == len(weights):
          fig, ax = plt.subplots(figsize=(6.5, 3.8))
          ax.barh(words[::-1], weights[::-1], color="#4C72B0")
          ax.set_xlabel("NMF Weight")
          ax.set_title(f"Top Keywords — {selected_topic}")
          plt.tight_layout()
          st.pyplot(fig)
          plt.close(fig)

    st.dataframe(topics_df, use_container_width=True)
  else:
    st.warning(f"Missing `{topics_path}`.")

  # 3. Topic Presence & Relative Importance (nmf_topic_presence.csv)
  st.markdown("---")
  st.subheader("3. Topic Presence & Relative Importance")
  if presence_path.exists():
    presence_df = load_data(presence_path)
    pres_num_cols = presence_df.select_dtypes(include=[np.number]).columns.tolist()
    pres_cat_cols = [c for c in presence_df.columns if c not in pres_num_cols]
    y_label_col = next(
        (c for c in ["Label", "Assigned_Label", "Topic"] if c in pres_cat_cols),
        pres_cat_cols[0] if pres_cat_cols else presence_df.columns[0],
    )

    if pres_num_cols:
      chosen_metric = st.selectbox(
          "Select Topic Presence Metric to Plot:", pres_num_cols
      )
      plot_pres = presence_df.sort_values(by=chosen_metric, ascending=True)

      fig, ax = plt.subplots(figsize=(8.5, 4.5))
      ax.barh(
          plot_pres[y_label_col].astype(str),
          plot_pres[chosen_metric],
          color="#4C72B0",
      )
      ax.set_xlabel(chosen_metric)
      ax.set_ylabel(y_label_col)
      ax.set_title(f"NMF Topics — {chosen_metric}")
      plt.tight_layout()
      st.pyplot(fig)
      plt.close(fig)

    st.dataframe(presence_df, use_container_width=True)
  else:
    st.warning(f"Missing `{presence_path}`.")
