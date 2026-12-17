pub mod cache;
pub mod filters;
pub mod manifest;
pub mod object_store_ext;
pub mod puffin;
pub mod sst;
pub mod vector_index;
pub mod vortex_store;

pub use cache::{
    CacheBlockKey, CachePoolKind, CacheStats, CachedVortexReadAt, CoalescedBatch, FoyerBlockCache,
    FoyerCacheConfig, FoyerVortexReaderFactory, RangeCoalescer,
};
pub use filters::{BlockedBloomFilter, CompactRibbonFilter, SstFilter};
pub use manifest::{
    GlobalCatalogManifest, ManifestBoundaryFence, ManifestManager, ReaderCheckpoint, SstFileMeta,
    TabletManifest, VortexFileMeta, now_unix_ms,
};
pub use object_store_ext::{
    CasGateReport, InstrumentedObjectStore, MetricsSnapshot, ObjectStoreMetrics,
    StorageTierProfile, run_cas_acceptance_gate,
};
pub use puffin::{
    Bm25Hit, CachedTantivySearcher, DeletionVectorBlob, PuffinBlobInput, PuffinBlobMeta,
    PuffinFile, PuffinFooter, TantivySidecarIndex, score_hot_bm25, tokenize_terms,
};
pub use sst::{FilterKind, SstBlockHandle, SstEntry, SstFooter, SstLevel, SstReader, SstWriter};
pub use vector_index::{
    HnswIndex, IvfSq8Index, SpFreshBlobHeader, SpFreshConfig, SpFreshIndex, SpFreshMutationStats,
    Sq8Quantizer, VectorHit, VectorSearchResult, distance_to_score, dot_product, exact_top_k,
    l2_norm, l2_squared, normalize_in_place, normalized_copy, vector_distance,
};
pub use vortex_store::{
    default_vortex_session, scan_vortex_to_batches, to_vortex_exclude_selection,
    write_parquet_batches, write_vortex_batches,
};
