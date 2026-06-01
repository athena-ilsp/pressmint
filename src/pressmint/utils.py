import os
import pandas as pd
from elasticsearch import Elasticsearch

def load_env(env_path: str = ".env") -> None:

    """
    Manually load environment variables from a .env file if it exists,
    avoiding the need for external dotenv dependencies.
    """
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    os.environ[key] = val

class ReadOnlyElasticsearch(Elasticsearch):
    """
    A subclass of Elasticsearch that intercepts and blocks all modifying HTTP requests
    (PUT, DELETE, and non-safe POST requests like indexing or updates).
    """
    def perform_request(self, method: str, path: str, *args, **kwargs):
        method_upper = method.upper()
        if method_upper in ("PUT", "DELETE"):
            raise PermissionError(
                f"Operation blocked: {method_upper} {path} is not allowed on a read-only connection."
            )
        
        if method_upper == "POST":
            # Normalize path to check if it's an allowed read-only POST action
            path_parts = [p for p in path.split("?")[0].split("/") if p]
            action = path_parts[-1] if path_parts else ""
            
            allowed_post_actions = {
                "_search", 
                "_msearch", 
                "_mget",
                "_count", 
                "_validate", 
                "_open_point_in_time", 
                "_close_point_in_time", 
                "_pit"
            }

            
            # If the POST action is not explicitly a safe read action, block it.
            if not any(allowed in action for allowed in allowed_post_actions):
                raise PermissionError(
                    f"Operation blocked: POST {path} is not allowed on a read-only connection."
                )
                
        return super().perform_request(method, path, *args, **kwargs)


def get_elasticsearch_client(read_only: bool = True) -> Elasticsearch:
    """
    Establishes and returns an Elasticsearch client.
    By default, returns a ReadOnlyElasticsearch client that blocks all modifying operations.
    
    Args:
        read_only (bool): If True (default), enforces a client-side read-only connection.
    """
    load_env()
    
    hosts = os.environ.get("ELASTICSEARCH_HOSTS", "http://localhost:9200").split(",")
    api_key = os.environ.get("ELASTICSEARCH_API_KEY")
    username = os.environ.get("ELASTICSEARCH_USERNAME")
    password = os.environ.get("ELASTICSEARCH_PASSWORD")
    cloud_id = os.environ.get("ELASTIC_CLOUD_ID")
    
    # Check if certificate verification should be disabled (useful for self-signed certs)
    verify_certs = os.environ.get("ELASTICSEARCH_VERIFY_CERTS", "true").lower() in ("true", "1", "yes")
    
    client_kwargs = {
        "verify_certs": verify_certs,
    }
    
    # Disable warnings if SSL verification is disabled
    if not verify_certs:
        client_kwargs["ssl_show_warn"] = False

    
    if cloud_id:
        client_kwargs["cloud_id"] = cloud_id
    else:
        client_kwargs["hosts"] = hosts
        
    if api_key:
        client_kwargs["api_key"] = api_key
    elif username and password:
        client_kwargs["basic_auth"] = (username, password)
        
    if read_only:
        return ReadOnlyElasticsearch(**client_kwargs)
    else:
        return Elasticsearch(**client_kwargs)


def get_stratified_sample(
    es_client: Elasticsearch,
    index_name: str,
    sample_size: int = 1000,
    seed: int = 42,
    min_stratum_size: int = 5,
    min_word_count: int = 100
) -> pd.DataFrame:
    """
    Retrieves a representative stratified random sample from the specified index.
    Strata are defined by the intersection of Media Source (media) and Decade.
    
    Args:
        es_client: Connected Elasticsearch client.
        index_name: Name of the Elasticsearch index.
        sample_size: Total target number of documents to sample.
        seed: Random seed for query reproducibility.
        min_stratum_size: Minimum number of documents to sample from a stratum if available.
        min_word_count: Exclude documents with word count below this threshold.
    """
    # 1. Fetch unique media and year combinations via composite aggregation
    filter_query = {
        "bool": {
            "must": [
                {"exists": {"field": "media"}},
                {"exists": {"field": "year"}},
                {"range": {"word_count": {"gt": min_word_count}}}
            ]
        }
    }
    
    agg_query = {
        "size": 0,
        "query": filter_query,
        "aggs": {
            "strata": {
                "composite": {
                    "sources": [
                        {"media": {"terms": {"field": "media"}}},
                        {"year": {"terms": {"field": "year"}}}
                    ],
                    "size": 1000
                }
            }
        }
    }
    
    res = es_client.search(index=index_name, body=agg_query)
    buckets = res.body["aggregations"]["strata"]["buckets"]
    
    if not buckets:
        raise ValueError(f"No matching documents found in index '{index_name}' for strata generation.")
        
    # 2. Compute Strata Volumes
    strata_data = []
    for bucket in buckets:
        key = bucket["key"]
        doc_count = bucket["doc_count"]
        strata_data.append({
            "media": key["media"],
            "year": key["year"],
            "doc_count": doc_count
        })
        
    df_strata = pd.DataFrame(strata_data)
    df_strata["decade"] = (df_strata["year"] // 10) * 10
    
    # Group by media and decade to get stratum sizes N_i
    df_grouped = df_strata.groupby(["media", "decade"])["doc_count"].sum().reset_index()
    N_total = df_grouped["doc_count"].sum()
    
    # 3. Calculate Target Allocations per Stratum (n_i)
    # Proportional size: n_i = sample_size * (N_i / N_total)
    df_grouped["target_size"] = (sample_size * (df_grouped["doc_count"] / N_total)).round().astype(int)
    
    # Apply minimum threshold rule
    df_grouped["target_size"] = df_grouped.apply(
        lambda row: max(min_stratum_size, row["target_size"]) if row["doc_count"] >= min_stratum_size else row["doc_count"],
        axis=1
    )
    
    # 4. Perform Seed-Based Random Sampling Per Stratum (Lightweight - IDs only)
    doc_metadata = {}
    doc_ids = []
    
    for _, row in df_grouped.iterrows():
        media_val = row["media"]
        decade_val = int(row["decade"])
        target_n = int(row["target_size"])
        
        if target_n <= 0:
            continue
            
        stratum_search_query = {
            "query": {
                "function_score": {
                    "query": {
                        "bool": {
                            "must": [
                                {"term": {"media": media_val}},
                                {"range": {"year": {"gte": decade_val, "lt": decade_val + 10}}},
                                {"range": {"word_count": {"gt": min_word_count}}}
                            ]
                        }
                    },
                    "random_score": {
                        "seed": seed,
                        "field": "_seq_no"
                    },
                    "boost_mode": "replace"
                }
            },
            "size": target_n,
            "_source": False  # Exclude heavy text payload in this loop
        }
        
        search_res = es_client.search(index=index_name, body=stratum_search_query)
        hits = search_res.body["hits"]["hits"]
        
        for hit in hits:
            doc_id = hit["_id"]
            doc_ids.append(doc_id)
            doc_metadata[doc_id] = {
                "stratum_media": media_val,
                "stratum_decade": decade_val
            }
            
    # 5. Batch-retrieve all raw documents in a single mget request
    sampled_docs = []
    if doc_ids:
        chunk_size = 1000
        for i in range(0, len(doc_ids), chunk_size):
            chunk_ids = doc_ids[i : i + chunk_size]
            mget_res = es_client.mget(index=index_name, ids=chunk_ids)
            
            for doc_item in mget_res.body["docs"]:
                if doc_item.get("found"):
                    doc = doc_item["_source"].copy()
                    doc["_id"] = doc_item["_id"]
                    
                    # Re-inject the strata metadata
                    metadata = doc_metadata[doc_item["_id"]]
                    doc["stratum_media"] = metadata["stratum_media"]
                    doc["stratum_decade"] = metadata["stratum_decade"]
                    sampled_docs.append(doc)
                    
    df_sample = pd.DataFrame(sampled_docs)
    return df_sample




