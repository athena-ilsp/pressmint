import logging
import os
from pathlib import Path
import re
import unicodedata

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from IPython.display import display, HTML
import pandas as pd
from tqdm.auto import tqdm
import matplotlib.pyplot as plt 
import seaborn as sns           

# Precompile regex patterns at the module level for maximum loop execution speed
GREEK_WORD_PATTERN = re.compile(r"\b[\u0370-\u03ff\u1f00-\u1fff][\u0370-\u03ff\u1f00-\u1fff\u0300-\u036f]*\b")
ALL_WORD_PATTERN = re.compile(r"\b[a-zA-Z\u0370-\u03ff\u1f00-\u1fff\u0300-\u036f]+\b")
WHITESPACE_PATTERN = re.compile(r"\s+")

# Configure uniform module logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Load environment configuration variables into os.environ
load_dotenv()

# Bind immutable global path constant
_ENV_PATH = os.getenv("KATHAREVOUSA_RAW_TEXTS")
DEFAULT_CORPUS_DIR = Path(_ENV_PATH).expanduser().resolve() if _ENV_PATH else None

class ReadOnlyElasticsearch(Elasticsearch):
    """
    A subclass of Elasticsearch that intercepts and blocks all modifying HTTP requests
    (PUT, DELETE, and non-safe POST requests like indexing or updates).
    """
    def perform_request(self, method: str, path: str, *args, **kwargs):
        method_upper = method.upper()
        if method_upper in ("PUT", "DELETE"):
            # Allow releasing server-side scroll cursor resources
            if method_upper == "DELETE" and "scroll" in path:
                pass
            else:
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
                "scroll",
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
    """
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
    
    df_grouped = df_strata.groupby(["media", "decade"])["doc_count"].sum().reset_index()
    N_total = df_grouped["doc_count"].sum()
    
    df_grouped["target_size"] = (sample_size * (df_grouped["doc_count"] / N_total)).round().astype(int)
    
    df_grouped["target_size"] = df_grouped.apply(
        lambda row: max(min_stratum_size, row["target_size"]) if row["doc_count"] >= min_stratum_size else row["doc_count"],
        axis=1
    )
    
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
            "_source": False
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
                    
                    metadata = doc_metadata[doc_item["_id"]]
                    doc["stratum_media"] = metadata["stratum_media"]
                    doc["stratum_decade"] = metadata["stratum_decade"]
                    sampled_docs.append(doc)
                    
    df_sample = pd.DataFrame(sampled_docs)
    return df_sample


def create_comparison_table(parent_df: pd.DataFrame, sample_df: pd.DataFrame, join_on: str) -> pd.DataFrame:
    """Merges parent and sample distributions into a single structured summary table."""
    merged = pd.merge(
        parent_df[[join_on, "doc_count", "percentage"]],
        sample_df[[join_on, "doc_count", "percentage"]],
        on=join_on,
        how="outer",
        suffixes=("_full", "_sample")
    ).fillna(0)
    
    merged["pct_delta"] = (merged["percentage_sample"] - merged["percentage_full"]).round(3)
    merged.rename(columns={join_on: "Stratum Key"}, inplace=True)
    return merged.sort_values(by="Stratum Key")


def display_notebook_table(df: pd.DataFrame, title: str) -> None:
    """Formats and prints a clean, styled HTML dataframe inside a Jupyter Notebook."""
    display(HTML(f"<h3>{title}</h3>"))
    styled_df = df.style.format({
        "doc_count_full": "{:,}",
        "percentage_full": "{:.2f}%",
        "doc_count_sample": "{:,}",
        "percentage_sample": "{:.2f}%",
        "pct_delta": "{:+.2f}%"
    }).hide(axis="index")
    display(styled_df)


def extract_vocabulary(corpus_dir: Path = DEFAULT_CORPUS_DIR) -> set[str]:
    """Constructs a unique Greek token set preserving polytonic diacritics."""
    vocab = set()
    if not corpus_dir or not corpus_dir.is_dir():
        logging.error(f"Invalid reference corpus directory path context: {corpus_dir}")
        return vocab

    file_list = list(corpus_dir.rglob("*.txt"))
    for file_path in tqdm(file_list, desc="Extracting Vocabulary", leave=False):
        try:
            content = file_path.read_text(encoding="utf-8")
            nfd_normalized = unicodedata.normalize("NFD", content).lower()
            vocab.update(GREEK_WORD_PATTERN.findall(nfd_normalized))
        except (IOError, UnicodeDecodeError):
            continue
    return vocab


def is_primarily_greek(ocr_text: str, ratio_threshold: float = 0.7, min_greek_words: int = 15) -> bool:
    """Verifies if a document text is primarily written in Greek script to exclude foreign text."""
    nfd_normalized = unicodedata.normalize("NFD", ocr_text)
    all_words = ALL_WORD_PATTERN.findall(nfd_normalized)
    
    if not all_words:
        return False
        
    greek_words = GREEK_WORD_PATTERN.findall(nfd_normalized)
    if len(greek_words) < min_greek_words:
        return False
        
    return (len(greek_words) / len(all_words)) >= ratio_threshold


def evaluate_ocr_document(
    ocr_text: str,
    valid_vocab: set[str],
    valid_trigrams: set[str],
    stripped_vocab: set[str] = None
) -> dict[str, float] | None:
    """Evaluates an OCR text document against reference data statistics.
    
    Maximum 20 lines. Optimized with diacritics preservation, precompiled regexes, and lenient all-caps lookup.
    """
    if not is_primarily_greek(ocr_text):
        return None

    nfd_normalized = unicodedata.normalize("NFD", ocr_text)
    ocr_words = GREEK_WORD_PATTERN.findall(nfd_normalized)
    
    if not ocr_words:
        return {"vocab_match_rate": 0.0, "trigram_validity_rate": 0.0}
        
    if stripped_vocab is None:
        stripped_vocab = {"".join(c for c in w if unicodedata.category(c) != "Mn") for w in valid_vocab}
        
    vocab_matches = 0
    for w in ocr_words:
        w_lower = w.lower()
        if w.isupper():
            w_stripped = "".join(c for c in w_lower if unicodedata.category(c) != "Mn")
            if w_stripped in stripped_vocab:
                vocab_matches += 1
        else:
            if w_lower in valid_vocab:
                vocab_matches += 1
                
    flat_text = WHITESPACE_PATTERN.sub(" ", nfd_normalized.lower())
    ocr_trigrams = [flat_text[i:i+3] for i in range(len(flat_text) - 2)] if len(flat_text) > 2 else []
    trigram_matches = len([tg for tg in ocr_trigrams if tg in valid_trigrams])
    
    return {
        "vocab_match_rate": vocab_matches / len(ocr_words),
        "trigram_validity_rate": trigram_matches / len(ocr_trigrams) if ocr_trigrams else 0.0
    }


def build_character_trigrams(corpus_dir: Path = DEFAULT_CORPUS_DIR) -> set[str]:
    """Collects all valid structural character trigrams preserving polytonic diacritics."""
    trigrams = set()
    if not corpus_dir or not corpus_dir.is_dir():
        logging.error(f"Invalid reference corpus directory path context: {corpus_dir}")
        return trigrams

    file_list = list(corpus_dir.rglob("*.txt"))
    for file_path in tqdm(file_list, desc="Building Trigrams", leave=False):
        try:
            raw_text = file_path.read_text(encoding="utf-8")
            text = WHITESPACE_PATTERN.sub(" ", unicodedata.normalize("NFD", raw_text).lower())
            trigrams.update(text[i:i+3] for i in range(len(text) - 2) if len(text) > 2)
        except (IOError, UnicodeDecodeError):
            continue
    return trigrams


def load_or_build_reference_models(recalculate: bool = False, vocab_path: Path = None, trigram_path: Path = None) -> tuple[set[str], set[str]]:
    """Loads cached reference assets from disk or builds them from corpus if cache missed."""
    if not recalculate and vocab_path and trigram_path and vocab_path.is_file() and trigram_path.is_file():
        logging.info("Bypassing calculation loops: Loading cached reference assets from disk...")
        reference_vocab = load_set_from_file(vocab_path)
        reference_trigrams = load_set_from_file(trigram_path)
        logging.info(f"Loaded {len(reference_vocab):,} unique vocab tokens and {len(reference_trigrams):,} character trigrams.")
        return reference_vocab, reference_trigrams
        
    logging.info("Cache missed or recalculate=True. Scanning directories to build baseline reference models...")
    if DEFAULT_CORPUS_DIR and DEFAULT_CORPUS_DIR.is_dir():
        reference_vocab = extract_vocabulary(DEFAULT_CORPUS_DIR)
        reference_trigrams = build_character_trigrams(DEFAULT_CORPUS_DIR)
        
        if vocab_path and trigram_path:
            save_set_to_file(reference_vocab, vocab_path)
            save_set_to_file(reference_trigrams, trigram_path)
        logging.info(f"Reference vocabulary compiled: {len(reference_vocab):,} unique tokens.")
        logging.info(f"Structural blueprint compiled: {len(reference_trigrams):,} unique character trigrams.")
        return reference_vocab, reference_trigrams
    else:
        logging.error(f"Initialization aborted. Reference corpus directory missing: {DEFAULT_CORPUS_DIR}")
        return set(), set()


# Multiprocessing worker variables and helpers for COW fork optimization
_worker_vocab = None
_worker_stripped_vocab = None
_worker_trigrams = None

def _init_worker(vocab, trigrams):
    global _worker_vocab, _worker_stripped_vocab, _worker_trigrams
    _worker_vocab = vocab
    _worker_stripped_vocab = {"".join(c for c in w if unicodedata.category(c) != "Mn") for w in vocab}
    _worker_trigrams = trigrams

def _evaluate_doc_worker(doc_tuple):
    doc_id, ocr_text, source = doc_tuple
    scores = evaluate_ocr_document(ocr_text, _worker_vocab, _worker_trigrams, _worker_stripped_vocab)
    if scores is None:
        return None
    return {
        "_id": doc_id,
        "media": source.get("media"),
        "year": source.get("year"),
        "month": source.get("month"),
        "day": source.get("day"),
        "issue": source.get("issue"),
        "file_date": source.get("file_date"),
        "vocab_match_rate": scores["vocab_match_rate"],
        "trigram_validity_rate": scores["trigram_validity_rate"]
    }


def load_and_process_target_dataset(
    scan_all: bool,
    recalculate: bool,
    index_name: str,
    reference_vocab: set[str],
    reference_trigrams: set[str],
    sample_path: Path,
    full_path: Path,
    sample_size: int = 1000
) -> pd.DataFrame:
    """Processes target dataset in either full index scan mode or stratified sample mode."""
    if scan_all:
        if not recalculate and full_path.is_file():
            logging.info("Bypassing full database scan: Reading processed full index DataFrame from cache...")
            return pd.read_csv(full_path)
            
        logging.info("Cache missed or recalculate=True. Initializing full index evaluation pipeline...")
        try:
            es = get_elasticsearch_client()
            if not es:
                return pd.DataFrame()
            from elasticsearch.helpers import scan
            stats = fetch_index_statistics(es, index_name)
            total_population = stats["doc_count"] if stats else 222867
            logging.info(f"Total documents to scan: {total_population:,}")
            
            # Streaming with optimized batch size = 5000 and scroll window = 5m
            doc_generator = scan(
                client=es,
                index=index_name,
                query={"query": {"match_all": {}}},
                size=5000,
                scroll="5m",
                _source=["content", "media", "year", "month", "day", "issue", "file_date"]
            )
            
            import multiprocessing
            num_workers = 5
            logging.info(f"Initializing multiprocessing pool with {num_workers} CPU cores (fork context)...")
            
            def task_generator():
                for hit in doc_generator:
                    doc_id = hit["_id"]
                    source = hit["_source"]
                    ocr_text = str(source.get("content", "")) if source.get("content") is not None else ""
                    yield (doc_id, ocr_text, source)
            
            skipped_count = 0
            scored_records = []
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=num_workers, initializer=_init_worker, initargs=(reference_vocab, reference_trigrams)) as pool:
                # Chunk size of 500 packages tasks together to avoid IPC overhead
                results = pool.imap(_evaluate_doc_worker, task_generator(), chunksize=500)
                
                for record in tqdm(results, total=total_population, desc="Evaluating Entire Index", leave=True):
                    if record is not None:
                        scored_records.append(record)
                    else:
                        skipped_count += 1
            
            df = pd.DataFrame(scored_records)
            df.to_csv(full_path, index=False, encoding="utf-8")
            logging.info(f"Scored full dataset metadata successfully saved to cache: {full_path}")
            if skipped_count > 0:
                logging.info(f"Filtered out {skipped_count:,} non-Greek documents ({skipped_count / total_population * 100:.2f}% of total population).")
            return df
        except Exception as e:
            logging.error(f"Full pipeline evaluation step failed context: {e}")
            return pd.DataFrame()
    else:
        # Stratified Sample Mode
        if not recalculate and sample_path.is_file():
            logging.info("Bypassing database processing operations: Reading processed DataFrame from cache...")
            return pd.read_csv(sample_path)
            
        logging.info("Cache tracking status cleared or missing. Initializing Elasticsearch connection profile...")
        try:
            es = get_elasticsearch_client()
            if not es:
                return pd.DataFrame()
            stats = fetch_index_statistics(es, index_name)
            if stats:
                logging.info(f"Parent Index Document Volume: {stats['doc_count']:,}")
            
            df_sample = get_stratified_sample(es_client=es, index_name=index_name, sample_size=sample_size, seed=42)
            logging.info(f"Sample extraction pipeline complete. Initial Matrix shape: {df_sample.shape}")
            
            verify_strata_representation(es, index_name, df_sample)
            
            if not df_sample.empty and "content" in df_sample.columns:
                logging.info("Beginning text normalization and morphological evaluation loop...")
                tqdm.pandas(desc="Evaluating OCR Quality", leave=True)
                
                stripped_vocab = {"".join(c for c in w if unicodedata.category(c) != "Mn") for w in reference_vocab}
                results = df_sample["content"].progress_map(
                    lambda t: evaluate_ocr_document(
                        str(t) if pd.notna(t) else "",
                        reference_vocab,
                        reference_trigrams,
                        stripped_vocab=stripped_vocab
                    )
                )
                
                original_len = len(df_sample)
                df_sample["scores"] = results
                
                # Cache filtered out items for manual inspection
                df_filtered = df_sample[df_sample["scores"].isna()].copy()
                if not df_filtered.empty:
                    filtered_path = sample_path.parent / "df_sample_filtered.csv"
                    df_filtered.to_csv(filtered_path, index=False, encoding="utf-8")
                    logging.info(f"Filtered non-Greek documents saved to cache: {filtered_path}")
                
                df_sample = df_sample[df_sample["scores"].notna()].copy()
                filtered_len = len(df_sample)
                skipped_count = original_len - filtered_len
                
                df_sample["vocab_match_rate"] = [r["vocab_match_rate"] for r in df_sample["scores"]]
                df_sample["trigram_validity_rate"] = [r["trigram_validity_rate"] for r in df_sample["scores"]]
                df_sample.drop(columns=["scores"], inplace=True)
                
                df_sample.to_csv(sample_path, index=False, encoding="utf-8")
                logging.info(f"Scored results successfully saved to local workspace cache: {sample_path}")
                if skipped_count > 0:
                    logging.info(f"Filtered out {skipped_count:,} non-Greek documents ({skipped_count / original_len * 100:.2f}% of sample).")
                return df_sample
            else:
                logging.warning("Processing skipped: Target text content field identifier missing from structural schema.")
                return df_sample
        except Exception as e:
            logging.error(f"Pipeline execution step failed context: {e}")
            return pd.DataFrame()


def fetch_index_statistics(es_client: Elasticsearch, index_name: str) -> dict | None:
    """Queries and aggregates high-level metadata statistics from Elasticsearch."""
    if not es_client or not es_client.ping():
        logging.warning("Elasticsearch client is unavailable or disconnected.")
        return None
    try:
        count_res = es_client.count(index=index_name)
        stats_query = {
            "size": 0,
            "aggs": {
                "unique_media": {"cardinality": {"field": "media"}},
                "date_range": {"stats": {"field": "file_date"}},
                "words": {"stats": {"field": "word_count"}},
                "chars": {"stats": {"field": "char_count"}}
            }
        }
        agg_res = es_client.search(index=index_name, body=stats_query)
        return {"doc_count": count_res.get("count", 0), "aggregations": agg_res.get("aggregations", {})}
    except Exception as e:
        logging.error(f"Error compiling index metrics: {e}")
        return None


def fetch_latest_documents(es_client: Elasticsearch, index_name: str, size: int = 100) -> pd.DataFrame:
    """Fetches flat document hits into a structured analysis DataFrame."""
    if not es_client or not es_client.ping():
        return pd.DataFrame()
    try:
        response = es_client.search(index=index_name, query={"match_all": {}}, size=size)
        hits = response.get("hits", {}).get("hits", [])
        docs = []
        for h in hits:
            source = h.get("_source", {}).copy()
            source["_id"] = h.get("_id")
            docs.append(source)
        return pd.DataFrame(docs)
    except Exception as e:
        logging.error(f"Failed querying flat matching space for index '{index_name}': {e}")
        return pd.DataFrame()


def plot_strata_proportions(df_compare_media: pd.DataFrame, parent_year: pd.DataFrame, sample_year: pd.DataFrame) -> None:
    """Generates comparative visualizations showing media distributions and temporal delta lines."""
    plt.figure(figsize=(12, 5))
    sns.barplot(data=df_compare_media, y="key", x="percentage", hue="dataset", palette="muted")
    plt.title("Proportion Comparison by Media Source")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    sns.lineplot(data=parent_year, x="key", y="percentage", label="Full Collection", color="royalblue", linewidth=2)
    sns.lineplot(data=sample_year, x="key", y="percentage", label="Stratified Sample", color="teal", linestyle="--")
    plt.title("Proportion Comparison by Year")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def verify_strata_representation(es_client: Elasticsearch, index_name: str, df_sample: pd.DataFrame) -> None:
    """Audits sample deviations against parent distributions and prints summary visualization tables."""
    try:
        res_media = es_client.search(index=index_name, body={"size": 0, "aggs": {"by_media": {"terms": {"field": "media", "size": 15}}}})
        res_year = es_client.search(index=index_name, body={"size": 0, "aggs": {"by_year": {"terms": {"field": "year", "size": 60, "order": {"_key": "asc"}}}}})
        p_med = pd.DataFrame(res_media.get("aggregations", {}).get("by_media", {}).get("buckets", []))
        p_yr = pd.DataFrame(res_year.get("aggregations", {}).get("by_year", {}).get("buckets", []))
        
        p_med["percentage"] = (p_med["doc_count"] / p_med["doc_count"].sum()) * 100
        p_med["dataset"] = f"Full Collection (N={p_med['doc_count'].sum():,})"
        s_med = df_sample["stratum_media"].value_counts().reset_index(name="doc_count").rename(columns={"stratum_media": "key"})
        s_med["percentage"] = (s_med["doc_count"] / s_med["doc_count"].sum()) * 100
        s_med["dataset"] = f"Sample (n={s_med['doc_count'].sum():,})"
        
        p_yr["percentage"] = (p_yr["doc_count"] / p_yr["doc_count"].sum()) * 100
        s_yr = df_sample.groupby("year").size().reset_index(name="doc_count").rename(columns={"year": "key"})
        s_yr["percentage"] = (s_yr["doc_count"] / s_yr["doc_count"].sum()) * 100
        
        plot_strata_proportions(pd.concat([p_med[["key", "percentage", "dataset"]], s_med[["key", "percentage", "dataset"]]]), p_yr, s_yr)
        display_notebook_table(create_comparison_table(p_med.rename(columns={"key": "media"}), s_med.rename(columns={"key": "media"}), "media"), "Media Stratum Audit")
        display_notebook_table(create_comparison_table(p_yr.rename(columns={"key": "year"}), s_yr.rename(columns={"key": "year"}), "year").sort_values(by="Stratum Key").tail(10), "Temporal Stratum Audit (Recent 10 Years)")
    except Exception as e:
        logging.error(f"Error profiling distribution metrics maps: {e}")


def save_set_to_file(data_set: set[str], target_path: Path) -> None:
    """Writes a structural token set to a newline-separated plain text file."""
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text("\n".join(sorted(data_set)), encoding="utf-8")
        logging.info(f"Set cached cleanly: {target_path}")
    except IOError as e:
        logging.error(f"Failed to cache token metrics to storage path {target_path}: {e}")


def load_set_from_file(target_path: Path) -> set[str]:
    """Loads a unique structural set from a raw newline-delimited text file asset."""
    if not target_path.is_file():
        return set()
    return set(target_path.read_text(encoding="utf-8").splitlines())


def ensure_eval_directory(base_dir: str = "data/ocr_eval") -> Path:
    """Resolves and builds the local evaluation storage path workspace safely."""
    path = Path(base_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_root() -> Path:
    """Returns the project root directory by searching for an anchor file (pyproject.toml)."""
    current_path = Path(__file__).resolve()
    for parent in current_path.parents:
        if (parent / "pyproject.toml").exists() or (parent / ".env").exists():
            return parent
    return Path.cwd()


def explore_ocr_metrics_distribution(df_sample: pd.DataFrame, scan_all: bool, sample_path: Path, full_path: Path) -> None:
    """Calculates descriptive statistics and visualizes OCR quality distributions comparing sample to full if both available."""
    df_s = None
    df_f = None

    if df_sample is not None and not df_sample.empty:
        if scan_all:
            df_f = df_sample
        else:
            df_s = df_sample

    if df_s is None and sample_path.is_file():
        try:
            df_s = pd.read_csv(sample_path)
        except Exception:
            pass
    if df_f is None and full_path.is_file():
        try:
            df_f = pd.read_csv(full_path)
        except Exception:
            pass

    df_active = df_sample if (df_sample is not None and not df_sample.empty) else (df_f if df_f is not None else df_s)

    if df_active is None or df_active.empty:
        print("Warning: Active DataFrame is empty or not loaded.")
        return

    target_cols = ["vocab_match_rate", "trigram_validity_rate"]
    active_name = "Full Index" if (df_active is df_f) else "Stratified Sample"
    print(f"=== Descriptive Statistics for OCR Quality Metrics ({active_name}) ===")
    print(df_active[target_cols].describe().round(4))
    
    correlation = df_active["vocab_match_rate"].corr(df_active["trigram_validity_rate"])
    print(f"\nPearson correlation coefficient: {correlation:.4f}")
    
    if df_s is not None and df_f is not None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        sns.kdeplot(data=df_f, x="vocab_match_rate", fill=True, color="royalblue", alpha=0.3, label=f"Full Index (N={len(df_f):,})", ax=axes[0])
        sns.kdeplot(data=df_s, x="vocab_match_rate", fill=False, color="crimson", linewidth=2, linestyle="--", label=f"Stratified Sample (n={len(df_s):,})", ax=axes[0])
        axes[0].set_title("Vocabulary Match Rate: Sample vs. Full")
        axes[0].set_xlabel("Vocabulary Match Rate")
        axes[0].set_ylabel("Density")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.5)
        
        sns.kdeplot(data=df_f, x="trigram_validity_rate", fill=True, color="teal", alpha=0.3, label=f"Full Index (N={len(df_f):,})", ax=axes[1])
        sns.kdeplot(data=df_s, x="trigram_validity_rate", fill=False, color="darkorange", linewidth=2, linestyle="--", label=f"Stratified Sample (n={len(df_s):,})", ax=axes[1])
        axes[1].set_title("Trigram Validity Rate: Sample vs. Full")
        axes[1].set_xlabel("Trigram Validity Rate")
        axes[1].set_ylabel("Density")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.5)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for col, color in zip(target_cols, ["royalblue", "teal"]):
            sns.histplot(data=df_active, x=col, kde=True, stat="density", alpha=0.4, color=color, label=col.replace("_", " ").title(), ax=axes[0])
        axes[0].set_title(f"Distribution of OCR Quality Scores ({active_name})")
        axes[0].set_xlabel("Score Rate (0.0 to 1.0)")
        axes[0].set_ylabel("Density")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.5)
        
        sns.regplot(data=df_active, x="vocab_match_rate", y="trigram_validity_rate", scatter_kws={"alpha": 0.4, "color": "darkslateblue"}, line_kws={"color": "crimson", "linewidth": 1.5}, ax=axes[1])
        axes[1].set_title(f"Vocabulary Match vs. Trigram Validity (r = {correlation:.4f})")
        axes[1].set_xlabel("Vocabulary Match Rate")
        axes[1].set_ylabel("Trigram Validity Rate")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        
    plt.tight_layout()
    plt.show()


def analyze_high_quality_documents(df_sample: pd.DataFrame, scan_all: bool, threshold: float = 0.98) -> pd.DataFrame:
    """Filters target dataset for high-quality documents and calculates exact census counts or confidence intervals."""
    if df_sample is None or df_sample.empty:
        print("Warning: Sample DataFrame is empty or not loaded.")
        return pd.DataFrame()
        
    total_population = 222867  # N
    sample_size = len(df_sample)  # n
    
    df_high_quality = df_sample[df_sample["vocab_match_rate"] > threshold]
    k_high_quality = len(df_high_quality)
    p_hat = k_high_quality / sample_size
    
    print(f"=== Analysis of High-Quality Documents (> {threshold*100:.1f}% Match) ===")
    print(f"Dataset Statistics:")
    print(f"  - Dataset Size: {sample_size:,}")
    print(f"  - High-Quality Count (k): {k_high_quality} ({p_hat*100:.2f}%)")
    
    if scan_all:
        print(f"\nFull Index Census Results (N = {total_population:,}):")
        print(f"  - Exact High-Quality Documents: {k_high_quality:,} ({p_hat*100:.2f}%)")
    else:
        import math
        se_p = math.sqrt((p_hat * (1 - p_hat)) / sample_size)
        margin_of_error_p = 1.96 * se_p
        ci_p_lower = max(0.0, p_hat - margin_of_error_p)
        ci_p_upper = min(1.0, p_hat + margin_of_error_p)
        
        estimated_total = total_population * p_hat
        ci_total_lower = total_population * ci_p_lower
        ci_total_upper = total_population * ci_p_upper
        
        print(f"  - Margin of Error (95% CI): +/- {margin_of_error_p*100:.2f}%")
        print(f"\nFull Corpus Extrapolation (N = {total_population:,}):")
        print(f"  - Estimated High-Quality Documents: {int(estimated_total):,}")
        print(f"  - 95% Confidence Interval: [{int(ci_total_lower):,}, {int(ci_total_upper):,}]")
        
    if k_high_quality > 0:
        print(f"\nSample of High-Quality Document Metadata (showing top 5):")
        cols_to_show = ["_id", "media", "year", "vocab_match_rate", "trigram_validity_rate"]
        print(df_high_quality[cols_to_show].head(5).to_string(index=False))
        
        print("\n=== Distribution of High-Quality Documents by Media Source ===")
        print(df_high_quality["media"].value_counts().to_string())
        
        print("\n=== Distribution of High-Quality Documents by Year ===")
        print(df_high_quality["year"].value_counts().sort_index().to_string())
        
    return df_high_quality


def sample_and_inspect_texts(
    df: pd.DataFrame,
    index_name: str,
    size: int = 3,
    randomize: bool = False,
    min_score: float = None,
    max_score: float = None,
    max_chars: int = None
) -> None:
    """Randomly samples and displays metadata and text snippets for documents, optionally filtered by score."""
    if df is None or df.empty:
        print("Warning: No documents available to sample.")
        return

    if min_score is not None:
        df = df[df["vocab_match_rate"] >= min_score]
    if max_score is not None:
        df = df[df["vocab_match_rate"] <= max_score]

    if df.empty:
        print(f"Warning: No documents match the score filter [{min_score}, {max_score}].")
        return
        
    sample_size_to_inspect = min(size, len(df))
    df_inspect = df.sample(n=sample_size_to_inspect, random_state=None if randomize else 42)
    
    print(f"=== Inspecting {sample_size_to_inspect} Random Texts ===")
    for idx, (_, row) in enumerate(df_inspect.iterrows(), 1):
        print(f"\nDocument {idx}:")
        print(f"  - ID: {row['_id']}")
        print(f"  - Newspaper: {row['media']}")
        print(f"  - Year: {row['year']}")
        print(f"  - Vocabulary Match Rate: {row['vocab_match_rate']:.4f}")
        print(f"  - Trigram Validity Rate: {row['trigram_validity_rate']:.4f}")
        
        if "content" in row and pd.notna(row["content"]):
            text = str(row["content"])
        else:
            try:
                es = get_elasticsearch_client()
                if es:
                    res = es.get(index=index_name, id=row["_id"], _source=["content"])
                    text = res["_source"].get("content", "")
                else:
                    text = "[Error: Elasticsearch client unavailable]"
            except Exception as e:
                text = f"[Error fetching content: {e}]"
                
        if max_chars is not None:
            print(f"  - Text Snippet (first {max_chars} characters):")
            snippet = text[:max_chars] + "..." if len(text) > max_chars else text
        else:
            print("  - Full Text:")
            snippet = text
            
        print(f"    \"\"\"{snippet}\"\"\"")
        print("-" * 80)


def sample_and_inspect_texts_interactive(
    df: pd.DataFrame,
    index_name: str,
    size: int = 3,
    randomize: bool = False,
    min_score: float = None,
    max_score: float = None,
    max_chars: int = None
) -> None:
    """Creates an interactive dropdown menu to inspect selected documents in a Jupyter notebook."""
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    
    if df is None or df.empty:
        print("Warning: No documents available to sample.")
        return

    if min_score is not None:
        df = df[df["vocab_match_rate"] >= min_score]
    if max_score is not None:
        df = df[df["vocab_match_rate"] <= max_score]

    if df.empty:
        print(f"Warning: No documents match the score filter [{min_score}, {max_score}].")
        return
        
    sample_size_to_inspect = min(size, len(df))
    df_inspect = df.sample(n=sample_size_to_inspect, random_state=None if randomize else 42)
    
    docs_data = []
    options = []
    
    for idx, (_, row) in enumerate(df_inspect.iterrows(), 1):
        doc_id = row['_id']
        media = row['media']
        year = row['year']
        vocab = row['vocab_match_rate']
        trigram = row['trigram_validity_rate']
        
        if "content" in row and pd.notna(row["content"]):
            text = str(row["content"])
        else:
            try:
                es = get_elasticsearch_client()
                if es:
                    res = es.get(index=index_name, id=doc_id, _source=["content"])
                    text = res["_source"].get("content", "")
                else:
                    text = "[Error: Elasticsearch client unavailable]"
            except Exception as e:
                text = f"[Error fetching content: {e}]"
                
        label = f"[{idx}] {year} | {media} (Vocab: {vocab:.4f}, Trigram: {trigram:.4f}) - ID: {doc_id[:8]}"
        options.append((label, idx - 1))
        docs_data.append({
            "id": doc_id,
            "media": media,
            "year": year,
            "vocab": vocab,
            "trigram": trigram,
            "text": text
        })
        
    dropdown = widgets.Dropdown(
        options=options,
        description='Document:',
        style={'description_width': 'initial'},
        layout=widgets.Layout(width='50%')
    )
    
    output = widgets.Output()
    
    def on_change(change):
        if change['type'] == 'change' and change['name'] == 'value':
            with output:
                clear_output()
                doc_idx = change['new']
                doc = docs_data[doc_idx]
                print(f"Document ID: {doc['id']}")
                print(f"Newspaper: {doc['media']}")
                print(f"Year: {doc['year']}")
                print(f"Vocabulary Match Rate: {doc['vocab']:.4f}")
                print(f"Trigram Validity Rate: {doc['trigram']:.4f}")
                
                text = doc['text']
                if max_chars is not None:
                    print(f"Text Snippet (first {max_chars} characters):")
                    snippet = text[:max_chars] + "..." if len(text) > max_chars else text
                else:
                    print("Full Text:")
                    snippet = text
                    
                print(f"\n\"\"\"\n{snippet}\n\"\"\"")
                print("-" * 80)
                
    dropdown.observe(on_change, names='value')
    
    display(dropdown)
    display(output)
    
    # Trigger initial display
    on_change({'type': 'change', 'name': 'value', 'new': 0})



def inspect_filtered_documents(df_filtered: pd.DataFrame, size: int = 3) -> None:
    """Displays metadata and text snippets for documents that were filtered out by the language filter."""
    if df_filtered is None or df_filtered.empty:
        print("No filtered documents available to display.")
        return
        
    sample_size = min(size, len(df_filtered))
    df_inspect = df_filtered.sample(n=sample_size, random_state=42)
    
    print(f"=== Inspecting {sample_size} Sample Filtered Non-Greek Documents ===")
    for idx, (_, row) in enumerate(df_inspect.iterrows(), 1):
        print(f"\nFiltered Document {idx}:")
        print(f"  - ID: {row.get('_id')}")
        print(f"  - Newspaper: {row.get('media')}")
        print(f"  - Year: {row.get('year')}")
        
        ocr_text = str(row["content"]) if "content" in row and pd.notna(row["content"]) else ""
        nfd = unicodedata.normalize("NFD", ocr_text)
        gw = len(GREEK_WORD_PATTERN.findall(nfd))
        aw = len(ALL_WORD_PATTERN.findall(nfd))
        ratio = gw / aw if aw else 0
        print(f"  - Greek Word Ratio: {ratio:.2%} ({gw}/{aw} words)")
        
        print("  - Text Snippet (first 400 characters):")
        snippet = ocr_text[:400] + "..." if len(ocr_text) > 400 else ocr_text
        print(f"    \"\"\"{snippet}\"\"\"")
        print("-" * 80)
