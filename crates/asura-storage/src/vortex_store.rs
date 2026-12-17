use std::io::Cursor;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStoreExt, PutPayload};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression as ParquetCompression;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use roaring::RoaringTreemap;
use vortex::VortexSessionDefault;
use vortex::array::stream::ArrayStreamAdapter;
use vortex::arrow::ArrowSessionExt;
use vortex::buffer::ByteBufferMut;
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt};
use vortex::scan::selection::Selection;
use vortex::session::VortexSession;

use asura_core::{AsuraError, Result};

use crate::cache::{CachedVortexReadAt, FoyerBlockCache};
use crate::object_store_ext::InstrumentedObjectStore;

pub fn default_vortex_session() -> VortexSession {
    VortexSession::default()
}

/// Converts a `roaring 0.12` `RoaringTreemap` into Vortex 0.97's `Selection::ExcludeRoaring`.
pub fn to_vortex_exclude_selection(dv: &RoaringTreemap) -> Result<Selection> {
    if dv.is_empty() {
        return Ok(Selection::All);
    }
    let mut bytes = Vec::with_capacity(dv.serialized_size());
    dv.serialize_into(&mut bytes)
        .map_err(|e| AsuraError::Storage(format!("dv serialize: {e}")))?;
    let v11 = roaring_v11::RoaringTreemap::deserialize_from(Cursor::new(&bytes))
        .map_err(|e| AsuraError::Storage(format!("dv v11 deserialize: {e}")))?;
    Ok(Selection::ExcludeRoaring(v11))
}

/// Writes Arrow `RecordBatch`es into an immutable Vortex 0.97 columnar file on `ObjectStore`.
/// Uses Vortex's BtrBlocks/FastLanes/ALP/FSST adaptive compressor and 8,192-row zone stats.
pub async fn write_vortex_batches(
    store: &InstrumentedObjectStore,
    path: &ObjectPath,
    schema: SchemaRef,
    batches: &[RecordBatch],
    session: &VortexSession,
) -> Result<u64> {
    if batches.is_empty() {
        return Err(AsuraError::InvalidArgument(
            "cannot write empty Vortex file".into(),
        ));
    }

    let arrow_sess = session.arrow();
    let vx_dtype = arrow_sess
        .from_arrow_schema(&schema)
        .map_err(|e| AsuraError::Storage(format!("arrow->vortex schema: {e}")))?;

    let mut vx_arrays = Vec::with_capacity(batches.len());
    for batch in batches {
        let arr = arrow_sess
            .from_arrow_record_batch(batch.clone(), &schema)
            .map_err(|e| AsuraError::Storage(format!("arrow->vortex batch: {e}")))?;
        vx_arrays.push(Ok(arr));
    }

    let stream = ArrayStreamAdapter::new(vx_dtype, futures::stream::iter(vx_arrays));
    let mut buf = ByteBufferMut::empty();
    let _summary = session
        .write_options()
        .write(&mut buf, stream)
        .await
        .map_err(|e| AsuraError::Storage(format!("vortex write: {e}")))?;

    let bytes = Bytes::from(buf.freeze().to_vec());
    let size = bytes.len() as u64;
    store.put_if_absent(path, bytes, "vortex-write").await?;
    Ok(size)
}

/// Scans a Vortex file via `CachedVortexReadAt` (`foyer` RAM/NVMe + range coalescing)
/// pushing down `Selection::ExcludeRoaring` deletion vectors BEFORE decompression.
pub async fn scan_vortex_to_batches(
    store: Arc<InstrumentedObjectStore>,
    cache: Arc<FoyerBlockCache>,
    path: &ObjectPath,
    file_size: u64,
    schema: SchemaRef,
    exclude_rows: Option<&RoaringTreemap>,
    session: &VortexSession,
) -> Result<Vec<RecordBatch>> {
    let reader_at = Arc::new(CachedVortexReadAt::new(
        store,
        cache,
        path.clone(),
        Some(file_size),
    ));
    let vx_file = session
        .open_options()
        .with_file_size(file_size)
        .open_read(reader_at)
        .await
        .map_err(|e| AsuraError::Storage(format!("open vortex: {e}")))?;

    let mut scan_builder = vx_file
        .scan()
        .map_err(|e| AsuraError::Storage(format!("vortex scan builder: {e}")))?;
    if let Some(dv) = exclude_rows
        && !dv.is_empty()
    {
        scan_builder = scan_builder.with_selection(to_vortex_exclude_selection(dv)?);
    }

    let batches: Vec<RecordBatch> = scan_builder
        .into_array_stream()
        .map_err(|e| AsuraError::Storage(format!("vortex scan stream: {e}")))?
        .try_collect::<Vec<_>>()
        .await
        .map_err(|e| AsuraError::Storage(format!("vortex collect: {e}")))?
        .into_iter()
        .map(|arr| {
            use arrow_array::cast::AsArray;
            use vortex::array::VortexSessionExecute;
            use vortex::arrow::ExecuteArrowExt;
            let field = arrow_schema::Field::new_struct("", schema.fields().clone(), false);
            let mut ctx = session.create_execution_ctx();
            let arrow_arr = arr
                .execute_arrow(Some(&field), &mut ctx)
                .map_err(|e| AsuraError::Storage(format!("vortex->arrow: {e}")))?;
            Ok(RecordBatch::from(arrow_arr.as_struct().clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(batches)
}

/// Writes a Parquet file (supporting both default Zstd and Lance-style tuned small-page non-dict config)
/// for apples-to-apples Section 3.2 Vortex vs Parquet benchmarks.
pub async fn write_parquet_batches(
    store: &InstrumentedObjectStore,
    path: &ObjectPath,
    schema: SchemaRef,
    batches: &[RecordBatch],
    tuned_no_dict_small_pages: bool,
) -> Result<u64> {
    let mut buf = Vec::new();
    let props = if tuned_no_dict_small_pages {
        WriterProperties::builder()
            .set_compression(ParquetCompression::ZSTD(Default::default()))
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(64 * 1024)
            .set_max_row_group_row_count(Some(8192))
            .set_statistics_enabled(EnabledStatistics::Page)
            .build()
    } else {
        WriterProperties::builder()
            .set_compression(ParquetCompression::ZSTD(Default::default()))
            .build()
    };

    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props))
        .map_err(|e| AsuraError::Storage(format!("parquet writer: {e}")))?;
    for b in batches {
        writer
            .write(b)
            .map_err(|e| AsuraError::Storage(format!("parquet write batch: {e}")))?;
    }
    writer
        .close()
        .map_err(|e| AsuraError::Storage(format!("parquet close: {e}")))?;

    let size = buf.len() as u64;
    let payload = PutPayload::from(Bytes::from(buf));
    store
        .put(path, payload)
        .await
        .map_err(|e| AsuraError::ObjectStore(e.to_string()))?;
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{CachePoolKind, FoyerCacheConfig};
    use arrow_array::{Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn vortex_write_and_roaring_dv_pushdown_scan() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                pool_kind: CachePoolKind::OlapS3Fifo,
                ..Default::default()
            })
            .await
            .unwrap(),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("msg", DataType::Utf8, false),
        ]));
        let ids: Vec<i64> = (0..1000).collect();
        let msgs: Vec<String> = (0..1000).map(|i| format!("row-{i}")).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(msgs)),
            ],
        )
        .unwrap();

        let session = default_vortex_session();
        let path = ObjectPath::from("vortex/part_0001.vortex");
        let size = write_vortex_batches(&store, &path, Arc::clone(&schema), &[batch], &session)
            .await
            .unwrap();

        let mut dv = RoaringTreemap::new();
        dv.insert(0);
        dv.insert(42);
        dv.insert(999);

        let out = scan_vortex_to_batches(
            store,
            cache,
            &path,
            size,
            schema,
            Some(&dv),
            &session,
        )
        .await
        .unwrap();
        let total_rows: usize = out.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 997);
    }
}
