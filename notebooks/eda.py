# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Pressmint - Exploratory Data Analysis 
# This notebook is for EDA of the pressmint data

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pressmint.utils import get_elasticsearch_client, get_stratified_sample


# %% [markdown]
# ## Initialize Elasticsearch Read-Only Client

# %%
try:
    es = get_elasticsearch_client()
    info = es.info()
    print(f"Connected to Elasticsearch cluster: {info['cluster_name']}")
    print(f"Server version: {info['version']['number']}")
except Exception as e:
    print(f"Could not connect to Elasticsearch: {e}")

# %% [markdown]
# ## High-Level Index Statistics
# Query basic database metrics directly from the Elasticsearch cluster using aggregations.

# %%
INDEX_NAME = "pressmint_gr"

if es.ping():
    try:
        # Document Count
        count_res = es.count(index=INDEX_NAME)
        doc_count = count_res.body["count"]
        print(f"Index Statistics for '{INDEX_NAME}':")
        print(f"  - Total Document Count: {doc_count:,}")
        
        # Aggregations for unique categories and range metrics
        stats_query = {
            "size": 0,
            "aggs": {
                "unique_media": {"cardinality": {"field": "media"}},
                "date_range": {"stats": {"field": "file_date"}},
                "words": {"stats": {"field": "word_count"}},
                "chars": {"stats": {"field": "char_count"}}
            }
        }
        
        agg_res = es.search(index=INDEX_NAME, body=stats_query)
        aggs = agg_res.body["aggregations"]
        
        print(f"  - Unique Media Sources: {aggs['unique_media']['value']:,}")
        
        min_date = aggs["date_range"].get("min_as_string", "N/A")
        max_date = aggs["date_range"].get("max_as_string", "N/A")
        print(f"  - Date Range: {min_date} to {max_date}")
        
        print(f"  - Word Count Statistics:")
        print(f"    - Min: {aggs['words']['min']}")
        print(f"    - Max: {aggs['words']['max']}")
        print(f"    - Avg: {aggs['words']['avg']:.2f}" if aggs['words']['avg'] is not None else "    - Avg: N/A")
        
        print(f"  - Character Count Statistics:")
        print(f"    - Min: {aggs['chars']['min']}")
        print(f"    - Max: {aggs['chars']['max']}")
        print(f"    - Avg: {aggs['chars']['avg']:.2f}" if aggs['chars']['avg'] is not None else "    - Avg: N/A")
        
    except Exception as e:
        print(f"Error fetching index statistics: {e}")

# %% [markdown]
# ## Load Data from `pressmint_gr`
# Fetch sample documents from the `pressmint_gr` index and load them into a Pandas DataFrame for analysis.

# %%
INDEX_NAME = "pressmint_gr"

if es.ping():
    try:
        # Search the index for the latest documents
        response = es.search(
            index=INDEX_NAME,
            query={"match_all": {}},
            size=100  # Adjust sample size as needed
        )
        
        hits = response.body["hits"]["hits"]
        print(f"Successfully retrieved {len(hits)} documents from '{INDEX_NAME}'.")
        
        # Flatten hits into a list of dictionaries containing the source fields and the document ID
        docs = []
        for hit in hits:
            doc = hit["_source"].copy()
            doc["_id"] = hit["_id"]
            docs.append(doc)
            
        # Load into a Pandas DataFrame
        df = pd.DataFrame(docs)
        
        # Print basic information about the retrieved dataset
        print("\n--- DataFrame Summary ---")
        print(df.info())
        
        # Display the first few rows
        print("\n--- First 5 Rows ---")
        print(df.head())
        
    except Exception as e:
        print(f"Error querying index '{INDEX_NAME}': {e}")



# %% [markdown]
# ## Stratified Sampling Design
#
# ### 1. Rationale for Stratified Sampling
# * **Representation Control**: Document distribution is highly unequal across the 12 newspapers and the 45-year timeline. Simple random sampling under-represents low-volume sources and quieter time periods.
# * **Variance Coverage**: Ensures the sample represents both temporal (decadal) and source-specific linguistic variance across the 1880–1925 span.
#
# ### 2. Sampling Protocol
# * **Data Filtering**: Exclude invalid or low-quality documents (e.g., filtering out records where `word_count <= 100` or where `media` or `year` fields are null).
# * **Strata Definition**: Define strata by crossing **Media Source (Newspaper)** $\times$ **Decade** (1880s, 1890s, 1900s, 1910s, 1920s).
# * **Proportional Allocation**: For a target sample size $n$, calculate each stratum's allocation $n_i$ as:
#   $$n_i = n \times \frac{N_i}{N}$$
#   *(Where $N_i$ is the stratum document volume and $N$ is the total eligible corpus volume)*.
# * **Minimum Threshold Rule**: Set a minimum lower bound (e.g., 20 documents) for small-volume strata to ensure sufficient data points per stratum.
# * **Random Selection**: Execute seed-based random sampling within each stratum using Elasticsearch queries to ensure reproducibility.

# %% [markdown]
# ## Execute Stratified Sampling

# %%
if es.ping():
    try:
        # Generate the representative sample
        df_sample = get_stratified_sample(
            es_client=es,
            index_name=INDEX_NAME,
            sample_size=1000,
            seed=42
        )
        
        print("Sampling complete.")
        print(f"Sample Dimensions: {df_sample.shape}")
        print("\nColumns in sample:")
        print(df_sample.columns.tolist())
        
    except Exception as e:
        print(f"Error generating stratified sample: {e}")

# %% [markdown]
# ## Strata Representation Verification

# %%
if es.ping() and 'df_sample' in locals():
    try:
        # 1. Fetch parent population distributions
        media_query = {
            "size": 0,
            "aggs": {
                "by_media": {
                    "terms": {
                        "field": "media",
                        "size": 15
                    }
                }
            }
        }
        res_media = es.search(index=INDEX_NAME, body=media_query)
        df_media = pd.DataFrame(res_media.body["aggregations"]["by_media"]["buckets"])
        
        year_query = {
            "size": 0,
            "aggs": {
                "by_year": {
                    "terms": {
                        "field": "year",
                        "size": 60,
                        "order": {"_key": "asc"}
                    }
                }
            }
        }
        res_year = es.search(index=INDEX_NAME, body=year_query)
        df_year = pd.DataFrame(res_year.body["aggregations"]["by_year"]["buckets"])
        
        # 2. Normalize Media Distribution (Percentage of Total)
        parent_media_pct = df_media.copy()
        parent_media_pct["percentage"] = (parent_media_pct["doc_count"] / parent_media_pct["doc_count"].sum()) * 100
        parent_media_pct["dataset"] = f"Full Collection (N={parent_media_pct['doc_count'].sum():,})"
        
        sample_media_pct = df_sample["stratum_media"].value_counts().reset_index(name="doc_count")
        sample_media_pct.rename(columns={"stratum_media": "key"}, inplace=True)
        sample_media_pct["percentage"] = (sample_media_pct["doc_count"] / sample_media_pct["doc_count"].sum()) * 100
        sample_media_pct["dataset"] = f"Sample (n={sample_media_pct['doc_count'].sum():,})"
        
        df_compare_media = pd.concat([
            parent_media_pct[["key", "percentage", "dataset"]], 
            sample_media_pct[["key", "percentage", "dataset"]]
        ])
        
        # 3. Normalize Temporal Distribution (Percentage of Total)
        parent_year_pct = df_year.copy()
        parent_year_pct["percentage"] = (parent_year_pct["doc_count"] / parent_year_pct["doc_count"].sum()) * 100
        
        sample_year_pct = df_sample.groupby("year").size().reset_index(name="doc_count")
        sample_year_pct.rename(columns={"year": "key"}, inplace=True)
        sample_year_pct["percentage"] = (sample_year_pct["doc_count"] / sample_year_pct["doc_count"].sum()) * 100
        
        # 4. Plot 1: Media Proportions Comparison (Side-by-Side)
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df_compare_media, y="key", x="percentage", hue="dataset", palette="muted")
        plt.title("Proportion Comparison by Media Source")
        plt.xlabel("Percentage of Total (%)")
        plt.ylabel("Media Source")
        plt.tight_layout()
        plt.show()
        
        # 5. Plot 2: Temporal Proportions Comparison (Overlaid Line Plot)
        plt.figure(figsize=(12, 6))
        sns.lineplot(
            data=parent_year_pct, 
            x="key", 
            y="percentage", 
            label=f"Full Collection (N={parent_year_pct['doc_count'].sum():,})", 
            color="royalblue", 
            linewidth=2.5
        )
        sns.lineplot(
            data=sample_year_pct, 
            x="key", 
            y="percentage", 
            label=f"Stratified Sample (n={df_sample.shape[0]:,})", 
            color="teal", 
            linewidth=1.5, 
            linestyle="--"
        )
        plt.title("Proportion Comparison by Year")
        plt.xlabel("Year")
        plt.ylabel("Percentage of Total (%)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error plotting overlay comparison: {e}")

# %%

