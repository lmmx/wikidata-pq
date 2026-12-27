//! Zero-combine chunk-aware Arrow gather (`ChunkedTable`) for `sort_by_id`.
//!
//! PyArrow's `ChunkedArray.take` calls `Concatenate()` on nested columns (`references`,
//! `qualifiers`, `datavalue`) on every call, duplicating multi-GB buffers and triggering
//! heavy kernel page faults. `ChunkedTable` imports each column's chunks once via the
//! Arrow C Data Interface (zero copy) and gathers arbitrary index slices directly from
//! the source chunks without ever combining them.

use std::ffi::CString;
use std::sync::Arc;

use arrow_array::ffi::{from_ffi, to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, BooleanArray, GenericBinaryArray, GenericListArray, GenericStringArray,
    NullArray, OffsetSizeTrait, PrimitiveArray, StructArray,
};
use arrow_buffer::{BooleanBufferBuilder, Buffer, MutableBuffer, NullBuffer, OffsetBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};

/// Wraps an exported `(FFI_ArrowSchema, FFI_ArrowArray)` pair and implements
/// `__arrow_c_array__` so `pyarrow.array(obj)` imports it with zero leaks.
#[pyclass(unsendable)]
struct FfiArray {
    schema: Option<FFI_ArrowSchema>,
    array: Option<FFI_ArrowArray>,
}

#[pymethods]
impl FfiArray {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &mut self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = requested_schema;
        let schema = self
            .schema
            .take()
            .ok_or_else(|| PyValueError::new_err("FfiArray already consumed"))?;
        let array = self
            .array
            .take()
            .ok_or_else(|| PyValueError::new_err("FfiArray already consumed"))?;
        let s_name = CString::new("arrow_schema").unwrap();
        let a_name = CString::new("arrow_array").unwrap();
        let s_cap = PyCapsule::new(py, schema, Some(s_name))?;
        let a_cap = PyCapsule::new(py, array, Some(a_name))?;
        Ok(PyTuple::new(py, [s_cap, a_cap])?)
    }
}

fn export_array(py: Python<'_>, array: ArrayRef) -> PyResult<PyObject> {
    let data = array.to_data();
    let (ffi_array, ffi_schema) = to_ffi(&data)
        .map_err(|e| PyValueError::new_err(format!("Arrow FFI export failed: {e}")))?;
    let obj = Bound::new(
        py,
        FfiArray {
            schema: Some(ffi_schema),
            array: Some(ffi_array),
        },
    )?;
    Ok(obj.into_any().unbind())
}

fn import_array(obj: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    let pair = obj.call_method0("__arrow_c_array__")?;
    let tuple = pair.downcast::<PyTuple>()?;
    let s_cap = tuple.get_item(0)?;
    let a_cap = tuple.get_item(1)?;
    let s_cap = s_cap.downcast::<PyCapsule>()?;
    let a_cap = a_cap.downcast::<PyCapsule>()?;
    // SAFETY: `__arrow_c_array__` returns valid Arrow C Data Interface capsules.
    // We move the FFI structs out by value and replace the source with empty/released
    // markers so PyCapsule destructors do not double-release them.
    let s_ptr = s_cap.pointer();
    let a_ptr = a_cap.pointer();
    if s_ptr.is_null() || a_ptr.is_null() {
        return Err(PyValueError::new_err("Null Arrow C Data Interface capsule"));
    }
    let ffi_schema = unsafe { std::ptr::replace(s_ptr.cast::<FFI_ArrowSchema>(), FFI_ArrowSchema::empty()) };
    let ffi_array = unsafe { std::ptr::replace(a_ptr.cast::<FFI_ArrowArray>(), FFI_ArrowArray::empty()) };
    let data: ArrayData = unsafe { from_ffi(ffi_array, &ffi_schema) }
        .map_err(|e| PyValueError::new_err(format!("Arrow FFI import failed: {e}")))?;
    Ok(arrow_array::make_array(data))
}

/// Ensure every data type in a column schema is supported by our zero-combine gather.
fn check_supported(dt: &DataType) -> Result<(), String> {
    match dt {
        DataType::Null | DataType::Boolean => Ok(()),
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _) => Ok(()),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => Ok(()),
        DataType::List(f) | DataType::LargeList(f) => check_supported(f.data_type()),
        DataType::Struct(fields) => {
            for f in fields.iter() {
                check_supported(f.data_type())?;
            }
            Ok(())
        }
        other => Err(format!("unsupported Arrow type in ChunkedTable: {other:?}")),
    }
}

#[inline]
fn build_nulls(has_nulls: bool, mut null_b: BooleanBufferBuilder) -> Option<NullBuffer> {
    if has_nulls {
        Some(NullBuffer::new(null_b.finish()))
    } else {
        None
    }
}

fn gather_primitive<T: ArrowPrimitiveType>(
    chunks: &[ArrayRef],
    locs: &[(u32, u32)],
) -> ArrayRef
where
    T::Native: Copy + Default,
{
    let n = locs.len();
    let typed: Vec<&PrimitiveArray<T>> = chunks
        .iter()
        .map(|c| c.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap())
        .collect();
    let mut vals: Vec<T::Native> = Vec::with_capacity(n);
    let any_nulls = typed.iter().any(|a| a.null_count() > 0);
    if !any_nulls {
        for &(ci, ri) in locs {
            let a = typed[ci as usize];
            vals.push(a.value(ri as usize));
        }
        let buf = Buffer::from_vec(vals);
        return Arc::new(PrimitiveArray::<T>::new(buf.into(), None));
    }
    let mut nulls = BooleanBufferBuilder::new(n);
    let mut has_null = false;
    for &(ci, ri) in locs {
        let a = typed[ci as usize];
        let r = ri as usize;
        if a.is_valid(r) {
            vals.push(a.value(r));
            nulls.append(true);
        } else {
            vals.push(T::Native::default());
            nulls.append(false);
            has_null = true;
        }
    }
    let buf = Buffer::from_vec(vals);
    Arc::new(PrimitiveArray::<T>::new(buf.into(), build_nulls(has_null, nulls)))
}

fn gather_boolean(chunks: &[ArrayRef], locs: &[(u32, u32)]) -> ArrayRef {
    let n = locs.len();
    let typed: Vec<&BooleanArray> = chunks
        .iter()
        .map(|c| c.as_any().downcast_ref::<BooleanArray>().unwrap())
        .collect();
    let mut vals = BooleanBufferBuilder::new(n);
    let any_nulls = typed.iter().any(|a| a.null_count() > 0);
    if !any_nulls {
        for &(ci, ri) in locs {
            vals.append(typed[ci as usize].value(ri as usize));
        }
        return Arc::new(BooleanArray::new(vals.finish(), None));
    }
    let mut nulls = BooleanBufferBuilder::new(n);
    let mut has_null = false;
    for &(ci, ri) in locs {
        let a = typed[ci as usize];
        let r = ri as usize;
        if a.is_valid(r) {
            vals.append(a.value(r));
            nulls.append(true);
        } else {
            vals.append(false);
            nulls.append(false);
            has_null = true;
        }
    }
    Arc::new(BooleanArray::new(vals.finish(), build_nulls(has_null, nulls)))
}

fn gather_bytes<O: OffsetSizeTrait>(
    chunks: &[ArrayRef],
    locs: &[(u32, u32)],
    is_utf8: bool,
) -> Result<ArrayRef, String> {
    let n = locs.len();
    let is_large = O::IS_LARGE;
    let typed: Vec<(&[u8], &[O], Option<&NullBuffer>, usize)> = chunks
        .iter()
        .map(|c| {
            let (values, offsets, nulls, off) = if is_utf8 {
                let a = c.as_any().downcast_ref::<GenericStringArray<O>>().unwrap();
                (a.value_data(), a.value_offsets(), a.nulls(), a.offset())
            } else {
                let a = c.as_any().downcast_ref::<GenericBinaryArray<O>>().unwrap();
                (a.value_data(), a.value_offsets(), a.nulls(), a.offset())
            };
            (values, offsets.as_ref(), nulls, off)
        })
        .collect();

    // Pass 1: exact total byte length
    let mut total_bytes = 0usize;
    let mut has_null = false;
    for &(ci, ri) in locs {
        let (_data, offsets, nulls, base) = typed[ci as usize];
        let r = ri as usize;
        let valid = match nulls {
            Some(nb) => nb.is_valid(r),
            None => true,
        };
        if valid {
            let s = offsets[base + r].as_usize();
            let e = offsets[base + r + 1].as_usize();
            total_bytes += e - s;
        } else {
            has_null = true;
        }
    }
    if !is_large && total_bytes > i32::MAX as usize {
        return Err(format!("String/Binary gather overflowed i32 offsets ({total_bytes} bytes)"));
    }

    // Pass 2: fill exact preallocated offsets + data buffers
    let mut out_offsets: Vec<O> = Vec::with_capacity(n + 1);
    out_offsets.push(O::zero());
    let mut out_data = MutableBuffer::with_capacity(total_bytes);
    let mut nulls_b = BooleanBufferBuilder::new(if has_null { n } else { 0 });
    let mut cur = 0usize;

    for &(ci, ri) in locs {
        let (data, offsets, nulls, base) = typed[ci as usize];
        let r = ri as usize;
        let valid = match nulls {
            Some(nb) => nb.is_valid(r),
            None => true,
        };
        if valid {
            let s = offsets[base + r].as_usize();
            let e = offsets[base + r + 1].as_usize();
            out_data.extend_from_slice(&data[s..e]);
            cur += e - s;
            if has_null {
                nulls_b.append(true);
            }
        } else if has_null {
            nulls_b.append(false);
        }
        out_offsets.push(O::from_usize(cur).unwrap());
    }

    let offset_buf = OffsetBuffer::new(out_offsets.into());
    let data_buf = out_data.into();
    let nb = build_nulls(has_null, nulls_b);
    if is_utf8 {
        // SAFETY: every copied slice came verbatim from a valid Arrow UTF-8 array.
        Ok(Arc::new(unsafe {
            GenericStringArray::<O>::new_unchecked(offset_buf, data_buf, nb)
        }))
    } else {
        Ok(Arc::new(GenericBinaryArray::<O>::new(offset_buf, data_buf, nb)))
    }
}

fn gather_list<O: OffsetSizeTrait>(
    field: &Arc<Field>,
    chunks: &[ArrayRef],
    locs: &[(u32, u32)],
) -> Result<ArrayRef, String> {
    let n = locs.len();
    let is_large = O::IS_LARGE;
    let typed: Vec<(&GenericListArray<O>, usize)> = chunks
        .iter()
        .map(|c| {
            let a = c.as_any().downcast_ref::<GenericListArray<O>>().unwrap();
            (a, a.offset())
        })
        .collect();
    let child_chunks: Vec<ArrayRef> = typed.iter().map(|(a, _)| a.values().clone()).collect();

    // Pass 1: count total child elements + detect nulls
    let mut total_elems = 0usize;
    let mut has_null = false;
    for &(ci, ri) in locs {
        let (a, base) = typed[ci as usize];
        let r = ri as usize;
        if a.is_valid(r) {
            let s = a.value_offsets()[base + r].as_usize();
            let e = a.value_offsets()[base + r + 1].as_usize();
            total_elems += e - s;
        } else {
            has_null = true;
        }
    }
    if !is_large && total_elems > i32::MAX as usize {
        return Err(format!("List gather overflowed i32 offsets ({total_elems} elems)"));
    }

    // Pass 2: build child `(chunk_idx, elem_idx)` list + offsets + nulls
    let mut child_locs: Vec<(u32, u32)> = Vec::with_capacity(total_elems);
    let mut out_offsets: Vec<O> = Vec::with_capacity(n + 1);
    out_offsets.push(O::zero());
    let mut nulls_b = BooleanBufferBuilder::new(if has_null { n } else { 0 });

    for &(ci, ri) in locs {
        let (a, base) = typed[ci as usize];
        let r = ri as usize;
        if a.is_valid(r) {
            let s = a.value_offsets()[base + r].as_usize();
            let e = a.value_offsets()[base + r + 1].as_usize();
            for j in s..e {
                child_locs.push((ci, j as u32));
            }
            if has_null {
                nulls_b.append(true);
            }
        } else if has_null {
            nulls_b.append(false);
        }
        out_offsets.push(O::from_usize(child_locs.len()).unwrap());
    }

    let values = gather_any(field.data_type(), &child_chunks, &child_locs)?;
    drop(child_locs);
    Ok(Arc::new(GenericListArray::<O>::new(
        field.clone(),
        OffsetBuffer::new(out_offsets.into()),
        values,
        build_nulls(has_null, nulls_b),
    )))
}

fn gather_struct(
    fields: &Fields,
    chunks: &[ArrayRef],
    locs: &[(u32, u32)],
) -> Result<ArrayRef, String> {
    let n = locs.len();
    let typed: Vec<(&StructArray, usize)> = chunks
        .iter()
        .map(|c| {
            let a = c.as_any().downcast_ref::<StructArray>().unwrap();
            (a, a.offset())
        })
        .collect();
    let any_nulls = typed.iter().any(|(a, _)| a.null_count() > 0);
    let mut nulls_b = BooleanBufferBuilder::new(if any_nulls { n } else { 0 });
    let mut has_null = false;
    let mut child_locs: Vec<(u32, u32)> = Vec::with_capacity(n);

    if !any_nulls {
        for &(ci, ri) in locs {
            let (_, base) = typed[ci as usize];
            child_locs.push((ci, (base + ri as usize) as u32));
        }
    } else {
        for &(ci, ri) in locs {
            let (a, base) = typed[ci as usize];
            let r = ri as usize;
            child_locs.push((ci, (base + r) as u32));
            if a.is_valid(r) {
                nulls_b.append(true);
            } else {
                nulls_b.append(false);
                has_null = true;
            }
        }
    }

    let mut out_cols: Vec<ArrayRef> = Vec::with_capacity(fields.len());
    for fi in 0..fields.len() {
        let f_chunks: Vec<ArrayRef> = typed.iter().map(|(a, _)| a.column(fi).clone()).collect();
        out_cols.push(gather_any(fields[fi].data_type(), &f_chunks, &child_locs)?);
    }
    Ok(Arc::new(StructArray::new(
        fields.clone(),
        out_cols,
        build_nulls(has_null, nulls_b),
    )))
}

fn gather_any(dt: &DataType, chunks: &[ArrayRef], locs: &[(u32, u32)]) -> Result<ArrayRef, String> {
    match dt {
        DataType::Null => Ok(Arc::new(NullArray::new(locs.len()))),
        DataType::Boolean => Ok(gather_boolean(chunks, locs)),
        DataType::Int8 => Ok(gather_primitive::<Int8Type>(chunks, locs)),
        DataType::Int16 => Ok(gather_primitive::<Int16Type>(chunks, locs)),
        DataType::Int32 => Ok(gather_primitive::<Int32Type>(chunks, locs)),
        DataType::Int64 => Ok(gather_primitive::<Int64Type>(chunks, locs)),
        DataType::UInt8 => Ok(gather_primitive::<UInt8Type>(chunks, locs)),
        DataType::UInt16 => Ok(gather_primitive::<UInt16Type>(chunks, locs)),
        DataType::UInt32 => Ok(gather_primitive::<UInt32Type>(chunks, locs)),
        DataType::UInt64 => Ok(gather_primitive::<UInt64Type>(chunks, locs)),
        DataType::Float32 => Ok(gather_primitive::<Float32Type>(chunks, locs)),
        DataType::Float64 => Ok(gather_primitive::<Float64Type>(chunks, locs)),
        DataType::Date32 => Ok(gather_primitive::<Date32Type>(chunks, locs)),
        DataType::Date64 => Ok(gather_primitive::<Date64Type>(chunks, locs)),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => Ok(gather_primitive::<TimestampSecondType>(chunks, locs)),
            TimeUnit::Millisecond => Ok(gather_primitive::<TimestampMillisecondType>(chunks, locs)),
            TimeUnit::Microsecond => Ok(gather_primitive::<TimestampMicrosecondType>(chunks, locs)),
            TimeUnit::Nanosecond => Ok(gather_primitive::<TimestampNanosecondType>(chunks, locs)),
        },
        DataType::Utf8 => gather_bytes::<i32>(chunks, locs, true),
        DataType::LargeUtf8 => gather_bytes::<i64>(chunks, locs, true),
        DataType::Binary => gather_bytes::<i32>(chunks, locs, false),
        DataType::LargeBinary => gather_bytes::<i64>(chunks, locs, false),
        DataType::List(f) => gather_list::<i32>(f, chunks, locs),
        DataType::LargeList(f) => gather_list::<i64>(f, chunks, locs),
        DataType::Struct(fields) => gather_struct(fields, chunks, locs),
        other => Err(format!("unsupported Arrow type in ChunkedTable: {other:?}")),
    }
}

fn map_indices(
    arr: &ArrayRef,
    chunk_starts: &[usize],
    total_rows: usize,
) -> Result<Vec<(u32, u32)>, String> {
    let n = arr.len();
    let mut locs = Vec::with_capacity(n);
    macro_rules! fill {
        ($T:ty) => {{
            let a = arr.as_any().downcast_ref::<PrimitiveArray<$T>>().unwrap();
            if a.null_count() > 0 {
                return Err("null index in ChunkedTable.take_indices".into());
            }
            let n_chunks = chunk_starts.len();
            for i in 0..n {
                let g = a.value(i) as usize;
                if g >= total_rows {
                    return Err(format!("index {g} out of bounds for {total_rows} rows"));
                }
                // Fast path: binary search on chunk_starts (starts[0] == 0)
                let ci = if n_chunks == 1 {
                    0
                } else {
                    chunk_starts.partition_point(|&s| s <= g) - 1
                };
                let ri = g - chunk_starts[ci];
                locs.push((ci as u32, ri as u32));
            }
        }};
    }
    match arr.data_type() {
        DataType::UInt64 => fill!(UInt64Type),
        DataType::Int64 => fill!(Int64Type),
        DataType::UInt32 => fill!(UInt32Type),
        DataType::Int32 => fill!(Int32Type),
        other => return Err(format!("unsupported index type: {other:?}")),
    }
    Ok(locs)
}

#[pyclass(frozen)]
pub struct ChunkedTable {
    chunk_starts: Vec<usize>,
    total_rows: usize,
    cols: Vec<Vec<ArrayRef>>,
    types: Vec<DataType>,
    _schema: Arc<Schema>,
}

#[pymethods]
impl ChunkedTable {
    /// Construct from `cols_chunks`: list of columns, each a list of `pyarrow.Array` chunks
    /// with identical chunk lengths across all columns (aligned to Parquet row groups).
    #[new]
    fn new(cols_chunks: Vec<Vec<Bound<'_, PyAny>>>) -> PyResult<Self> {
        if cols_chunks.is_empty() {
            return Err(PyValueError::new_err("ChunkedTable requires at least one column"));
        }
        let mut cols: Vec<Vec<ArrayRef>> = Vec::with_capacity(cols_chunks.len());
        let mut types: Vec<DataType> = Vec::with_capacity(cols_chunks.len());
        let mut fields: Vec<Field> = Vec::with_capacity(cols_chunks.len());
        for (ci, raw_chunks) in cols_chunks.into_iter().enumerate() {
            let mut arrs = Vec::with_capacity(raw_chunks.len());
            for rc in raw_chunks {
                arrs.push(import_array(&rc)?);
            }
            if arrs.is_empty() {
                return Err(PyValueError::new_err("ChunkedTable column has no chunks"));
            }
            let dt = arrs[0].data_type().clone();
            check_supported(&dt).map_err(PyNotImplementedError::new_err)?;
            for a in &arrs[1..] {
                if a.data_type() != &dt {
                    return Err(PyValueError::new_err(format!("mismatched chunk types in column {ci}")));
                }
            }
            fields.push(Field::new(format!("c{ci}"), dt.clone(), true));
            types.push(dt);
            cols.push(arrs);
        }
        let n_chunks = cols[0].len();
        let mut chunk_starts = Vec::with_capacity(n_chunks);
        let mut total_rows = 0usize;
        for j in 0..n_chunks {
            let len = cols[0][j].len();
            for col in &cols[1..] {
                if col.len() != n_chunks || col[j].len() != len {
                    return Err(PyValueError::new_err("ChunkedTable columns must have aligned chunk lengths"));
                }
            }
            chunk_starts.push(total_rows);
            total_rows += len;
        }
        Ok(ChunkedTable {
            chunk_starts,
            total_rows,
            cols,
            types,
            _schema: Arc::new(Schema::new(fields)),
        })
    }

    /// Gather rows at `indices` (any integer PyArrow array, non-null) across every column
    /// without combining source chunks. Returns a list of `__arrow_c_array__` providers.
    fn take_indices(&self, py: Python<'_>, indices: &Bound<'_, PyAny>) -> PyResult<Vec<PyObject>> {
        let idx_arr = import_array(indices)?;
        let out_arrs: Vec<ArrayRef> = py
            .allow_threads(|| -> Result<Vec<ArrayRef>, String> {
                let locs = map_indices(&idx_arr, &self.chunk_starts, self.total_rows)?;
                let mut res = Vec::with_capacity(self.cols.len());
                for (dt, chunks) in self.types.iter().zip(self.cols.iter()) {
                    res.push(gather_any(dt, chunks, &locs)?);
                }
                Ok(res)
            })
            .map_err(PyValueError::new_err)?;
        let mut py_out = Vec::with_capacity(out_arrs.len());
        for a in out_arrs {
            py_out.push(export_array(py, a)?);
        }
        Ok(py_out)
    }

    /// Number of rows held by this ChunkedTable.
    #[getter]
    fn num_rows(&self) -> usize {
        self.total_rows
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ChunkedTable>()
}
