use std::sync::Arc;

use arrow_array::{
    ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, Float32Array, Float64Array,
    Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use serde::{Deserialize, Serialize};

use crate::error::{AsuraError, Result};
use crate::key::{IndexId, TableId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorMetric {
    Cosine,
    L2,
    Dot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnType {
    Int64,
    Float64,
    Utf8,
    Bool,
    Bytes,
    TimestampMicros,
    Vector(usize),
}

impl ColumnType {
    pub fn to_arrow(&self) -> DataType {
        match *self {
            ColumnType::Int64 => DataType::Int64,
            ColumnType::Float64 => DataType::Float64,
            ColumnType::Utf8 => DataType::Utf8,
            ColumnType::Bool => DataType::Boolean,
            ColumnType::Bytes => DataType::Binary,
            ColumnType::TimestampMicros => DataType::Timestamp(TimeUnit::Microsecond, None),
            ColumnType::Vector(dim) => DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnDef {
    pub name: String,
    pub col_type: ColumnType,
    pub nullable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexState {
    Absent,
    DeleteOnly,
    WriteAndDeleteOnly,
    Backfill,
    Public,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecondaryIndexDef {
    pub index_id: IndexId,
    pub name: String,
    pub key_columns: Vec<String>,
    pub include_columns: Vec<String>,
    pub state: IndexState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSchema {
    pub table_id: TableId,
    pub name: String,
    pub columns: Vec<ColumnDef>,
    pub primary_key: Vec<String>,
    pub order_by: Vec<String>,
    pub text_index_columns: Vec<String>,
    #[serde(default)]
    pub vector_index_columns: Vec<(String, VectorMetric)>,
    pub secondary_indexes: Vec<SecondaryIndexDef>,
    pub append_only: bool,
}

impl TableSchema {
    pub fn to_arrow_schema(&self) -> SchemaRef {
        let fields: Vec<Field> = self
            .columns
            .iter()
            .map(|c| Field::new(&c.name, c.col_type.to_arrow(), c.nullable))
            .collect();
        Arc::new(Schema::new(fields))
    }

    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c.name == name)
    }

    pub fn pk_indices(&self) -> Result<Vec<usize>> {
        self.primary_key
            .iter()
            .map(|pk| {
                self.column_index(pk)
                    .ok_or_else(|| AsuraError::InvalidArgument(format!("missing pk column {pk}")))
            })
            .collect()
    }

    pub fn encode_pk_from_row(&self, row: &Row) -> Result<Vec<u8>> {
        let pk_idx = self.pk_indices()?;
        let mut out = Vec::new();
        for (i, &idx) in pk_idx.iter().enumerate() {
            if i > 0 {
                out.push(0x1F);
            }
            match row.values.get(idx) {
                Some(Value::Int64(v)) => {
                    // Order-preserving signed int64 encoding
                    let flipped = (*v as u64) ^ (1u64 << 63);
                    out.extend_from_slice(&flipped.to_be_bytes());
                }
                Some(Value::Utf8(s)) => out.extend_from_slice(s.as_bytes()),
                Some(Value::Bytes(b)) => out.extend_from_slice(b),
                Some(Value::Timestamp(t)) => {
                    let flipped = (*t as u64) ^ (1u64 << 63);
                    out.extend_from_slice(&flipped.to_be_bytes());
                }
                Some(other) => {
                    return Err(AsuraError::InvalidArgument(format!(
                        "unsupported primary key value: {other:?}"
                    )));
                }
                None => return Err(AsuraError::InvalidArgument("row missing pk column".into())),
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Value {
    Null,
    Int64(i64),
    Float64(f64),
    Utf8(String),
    Bool(bool),
    Bytes(Vec<u8>),
    Timestamp(i64),
    Vector(Vec<f32>),
}

impl Value {
    pub fn as_vector(&self) -> Option<&[f32]> {
        match self {
            Value::Vector(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub values: Vec<Value>,
}

impl Row {
    pub fn new(values: Vec<Value>) -> Self {
        Self { values }
    }

    pub fn encode_compact(&self) -> Vec<u8> {
        // Fast compact binary row encoding: [num_cols u16][tag u8 + payload...]
        let mut out = Vec::with_capacity(self.values.len() * 12 + 2);
        out.extend_from_slice(&(self.values.len() as u16).to_le_bytes());
        for v in &self.values {
            match v {
                Value::Null => out.push(0),
                Value::Int64(x) => {
                    out.push(1);
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Value::Float64(x) => {
                    out.push(2);
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Value::Utf8(s) => {
                    out.push(3);
                    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
                Value::Bool(b) => {
                    out.push(4);
                    out.push(u8::from(*b));
                }
                Value::Bytes(b) => {
                    out.push(5);
                    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                    out.extend_from_slice(b);
                }
                Value::Timestamp(t) => {
                    out.push(6);
                    out.extend_from_slice(&t.to_le_bytes());
                }
                Value::Vector(vec) => {
                    out.push(7);
                    out.extend_from_slice(&(vec.len() as u32).to_le_bytes());
                    for &f in vec {
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    pub fn decode_compact(buf: &[u8]) -> Result<Self> {
        if buf.len() < 2 {
            return Err(AsuraError::Storage("compact row buffer too short".into()));
        }
        let n = u16::from_le_bytes(buf[0..2].try_into().unwrap()) as usize;
        let mut pos = 2;
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            if pos >= buf.len() {
                return Err(AsuraError::Storage("truncated compact row".into()));
            }
            let tag = buf[pos];
            pos += 1;
            match tag {
                0 => values.push(Value::Null),
                1 => {
                    if pos + 8 > buf.len() {
                        return Err(AsuraError::Storage("truncated i64".into()));
                    }
                    values.push(Value::Int64(i64::from_le_bytes(
                        buf[pos..pos + 8].try_into().unwrap(),
                    )));
                    pos += 8;
                }
                2 => {
                    if pos + 8 > buf.len() {
                        return Err(AsuraError::Storage("truncated f64".into()));
                    }
                    values.push(Value::Float64(f64::from_le_bytes(
                        buf[pos..pos + 8].try_into().unwrap(),
                    )));
                    pos += 8;
                }
                3 => {
                    if pos + 4 > buf.len() {
                        return Err(AsuraError::Storage("truncated str len".into()));
                    }
                    let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    if pos + len > buf.len() {
                        return Err(AsuraError::Storage("truncated str body".into()));
                    }
                    let s = std::str::from_utf8(&buf[pos..pos + len])
                        .map_err(|e| AsuraError::Storage(e.to_string()))?
                        .to_string();
                    values.push(Value::Utf8(s));
                    pos += len;
                }
                4 => {
                    if pos >= buf.len() {
                        return Err(AsuraError::Storage("truncated bool".into()));
                    }
                    values.push(Value::Bool(buf[pos] != 0));
                    pos += 1;
                }
                5 => {
                    if pos + 4 > buf.len() {
                        return Err(AsuraError::Storage("truncated bytes len".into()));
                    }
                    let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    if pos + len > buf.len() {
                        return Err(AsuraError::Storage("truncated bytes body".into()));
                    }
                    values.push(Value::Bytes(buf[pos..pos + len].to_vec()));
                    pos += len;
                }
                6 => {
                    if pos + 8 > buf.len() {
                        return Err(AsuraError::Storage("truncated ts".into()));
                    }
                    values.push(Value::Timestamp(i64::from_le_bytes(
                        buf[pos..pos + 8].try_into().unwrap(),
                    )));
                    pos += 8;
                }
                7 => {
                    if pos + 4 > buf.len() {
                        return Err(AsuraError::Storage("truncated vector len".into()));
                    }
                    let dim = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    let byte_len = dim.saturating_mul(4);
                    if pos + byte_len > buf.len() {
                        return Err(AsuraError::Storage("truncated vector body".into()));
                    }
                    let mut vec = Vec::with_capacity(dim);
                    for _ in 0..dim {
                        vec.push(f32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()));
                        pos += 4;
                    }
                    values.push(Value::Vector(vec));
                }
                other => {
                    return Err(AsuraError::Storage(format!(
                        "unknown compact row tag {other}"
                    )));
                }
            }
        }
        Ok(Self { values })
    }
}

/// Converts a slice of rows into an Arrow RecordBatch matching `schema`.
pub fn rows_to_record_batch(schema: &TableSchema, rows: &[Row]) -> Result<RecordBatch> {
    let arrow_schema = schema.to_arrow_schema();
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(schema.columns.len());
    for (col_idx, col) in schema.columns.iter().enumerate() {
        let arr: ArrayRef = match col.col_type {
            ColumnType::Int64 => {
                let iter = rows.iter().map(|r| match r.values.get(col_idx) {
                    Some(Value::Int64(v)) => Some(*v),
                    _ => None,
                });
                Arc::new(Int64Array::from_iter(iter))
            }
            ColumnType::Float64 => {
                let iter = rows.iter().map(|r| match r.values.get(col_idx) {
                    Some(Value::Float64(v)) => Some(*v),
                    _ => None,
                });
                Arc::new(Float64Array::from_iter(iter))
            }
            ColumnType::Utf8 => {
                let iter = rows.iter().map(|r| match r.values.get(col_idx) {
                    Some(Value::Utf8(s)) => Some(s.as_str()),
                    _ => None,
                });
                Arc::new(StringArray::from_iter(iter))
            }
            ColumnType::Bool => {
                let iter = rows.iter().map(|r| match r.values.get(col_idx) {
                    Some(Value::Bool(b)) => Some(*b),
                    _ => None,
                });
                Arc::new(BooleanArray::from_iter(iter))
            }
            ColumnType::Bytes => {
                let iter = rows.iter().map(|r| match r.values.get(col_idx) {
                    Some(Value::Bytes(b)) => Some(b.as_slice()),
                    _ => None,
                });
                Arc::new(BinaryArray::from_iter(iter))
            }
            ColumnType::TimestampMicros => {
                let iter = rows.iter().map(|r| match r.values.get(col_idx) {
                    Some(Value::Timestamp(t)) => Some(*t),
                    _ => None,
                });
                Arc::new(TimestampMicrosecondArray::from_iter(iter))
            }
            ColumnType::Vector(dim) => {
                let mut flat = Vec::with_capacity(rows.len() * dim);
                let mut validity = Vec::with_capacity(rows.len());
                let mut any_null = false;
                for r in rows {
                    match r.values.get(col_idx) {
                        Some(Value::Vector(v)) => {
                            if v.len() >= dim {
                                flat.extend_from_slice(&v[..dim]);
                            } else {
                                flat.extend_from_slice(v);
                                flat.resize(flat.len() + (dim - v.len()), 0.0);
                            }
                            validity.push(true);
                        }
                        _ => {
                            flat.resize(flat.len() + dim, 0.0);
                            validity.push(false);
                            any_null = true;
                        }
                    }
                }
                let field = Arc::new(Field::new("item", DataType::Float32, false));
                let values = Arc::new(Float32Array::from(flat));
                let nulls = if any_null {
                    Some(BooleanArray::from(validity).into_parts().0.into())
                } else {
                    None
                };
                Arc::new(
                    FixedSizeListArray::try_new_with_length(
                        field,
                        dim as i32,
                        values,
                        nulls,
                        rows.len(),
                    )
                    .map_err(|e| AsuraError::Storage(e.to_string()))?,
                )
            }
        };
        arrays.push(arr);
    }
    RecordBatch::try_new(arrow_schema, arrays).map_err(|e| AsuraError::Storage(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Array;

    #[test]
    fn vector_compact_and_arrow_roundtrip() {
        let schema = TableSchema {
            table_id: 99,
            name: "docs".into(),
            columns: vec![
                ColumnDef {
                    name: "id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "emb".into(),
                    col_type: ColumnType::Vector(4),
                    nullable: true,
                },
            ],
            primary_key: vec!["id".into()],
            order_by: vec!["id".into()],
            text_index_columns: vec![],
            vector_index_columns: vec![("emb".into(), VectorMetric::Cosine)],
            secondary_indexes: vec![],
            append_only: false,
        };
        let rows = vec![
            Row::new(vec![
                Value::Int64(1),
                Value::Vector(vec![0.1, 0.2, 0.3, 0.4]),
            ]),
            Row::new(vec![Value::Int64(2), Value::Null]),
        ];
        for r in &rows {
            let decoded = Row::decode_compact(&r.encode_compact()).unwrap();
            assert_eq!(&decoded, r);
        }
        let batch = rows_to_record_batch(&schema, &rows).unwrap();
        assert_eq!(batch.num_rows(), 2);
        let fsl = batch
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(fsl.value_length(), 4);
        assert!(!fsl.is_null(0));
        assert!(fsl.is_null(1));
    }
}
