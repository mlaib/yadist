//! File input and output: NumPy `.npy`, raw binary and delimited text.

use crate::points::Points;
use crate::{Error, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

#[cfg(not(target_endian = "little"))]
compile_error!("yadist reads and writes little-endian files on little-endian hosts only");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F64,
}

impl Dtype {
    pub fn parse(s: &str) -> Result<Dtype> {
        match s {
            "f4" | "f32" | "float32" => Ok(Dtype::F32),
            "f8" | "f64" | "float64" => Ok(Dtype::F64),
            _ => Err(Error::Invalid(format!("unknown dtype '{s}' (use f32 or f64)"))),
        }
    }
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F64 => 8,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "float32",
            Dtype::F64 => "float64",
        }
    }
}

enum Store {
    Mmap(#[allow(dead_code)] memmap2::Mmap),
    Owned(#[allow(dead_code)] Vec<f64>),
}

/// A set of points from a file. Binary files are memory-mapped: the
/// operating system pages the data in and out, so the file can be larger
/// than the memory.
pub struct Dataset {
    _store: Store,
    ptr: *const u8,
    n: usize,
    d: usize,
    dtype: Dtype,
    fortran: bool,
    mapped: bool,
}

unsafe impl Sync for Dataset {}
unsafe impl Send for Dataset {}

impl Dataset {
    /// Opens a file. The extension selects the format: `.npy`; `.csv`,
    /// `.tsv`, `.txt` (text); anything else needs `raw = Some((dtype, d))`.
    pub fn open(path: &Path, raw: Option<(Dtype, usize)>) -> Result<Dataset> {
        if let Some((dtype, d)) = raw {
            return Self::open_raw(path, dtype, d);
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "npy" => Self::open_npy(path),
            "csv" | "tsv" | "txt" | "dat" => Self::read_text(path),
            _ => Err(Error::Invalid(format!(
                "{}: unknown format. Use .npy, .csv, or give --dtype and --dim for raw binary",
                path.display()
            ))),
        }
    }

    fn from_mmap(
        path: &Path,
        offset: usize,
        n: usize,
        d: usize,
        dtype: Dtype,
        fortran: bool,
    ) -> Result<Dataset> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let need = n
            .checked_mul(d)
            .and_then(|v| v.checked_mul(dtype.size()))
            .and_then(|v| v.checked_add(offset))
            .filter(|&v| v as u64 <= len && v <= isize::MAX as usize)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "{}: file has {len} bytes, less than the shape ({n}, {d}) needs",
                    path.display()
                ))
            })?;
        let (store, ptr) = if need == 0 {
            (Store::Owned(Vec::new()), std::ptr::NonNull::<f64>::dangling().as_ptr() as *const u8)
        } else {
            let map = unsafe { memmap2::Mmap::map(&file)? };
            let ptr = unsafe { map.as_ptr().add(offset) };
            (Store::Mmap(map), ptr)
        };
        if ptr as usize % dtype.size() != 0 {
            return Err(Error::Invalid(format!(
                "{}: data is not aligned in the file",
                path.display()
            )));
        }
        Ok(Dataset { _store: store, ptr, n, d, dtype, fortran, mapped: true })
    }

    pub fn open_raw(path: &Path, dtype: Dtype, d: usize) -> Result<Dataset> {
        if d == 0 {
            return Err(Error::Invalid("--dim must be at least 1".into()));
        }
        let len = std::fs::metadata(path)?.len() as usize;
        let row = d
            .checked_mul(dtype.size())
            .ok_or_else(|| Error::Invalid(format!("--dim {d} is too large")))?;
        if len % row != 0 {
            return Err(Error::Invalid(format!(
                "{}: size {len} is not a multiple of {row} bytes per point",
                path.display()
            )));
        }
        Self::from_mmap(path, 0, len / row, d, dtype, false)
    }

    pub fn open_npy(path: &Path) -> Result<Dataset> {
        let mut f = File::open(path)?;
        let mut head = [0u8; 12];
        f.read_exact(&mut head)?;
        if &head[..6] != b"\x93NUMPY" {
            return Err(Error::Invalid(format!("{}: not a .npy file", path.display())));
        }
        let (hlen, start) = match head[6] {
            1 => (u16::from_le_bytes([head[8], head[9]]) as usize, 10),
            2 | 3 => (u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize, 12),
            v => return Err(Error::Invalid(format!("{}: .npy version {v}", path.display()))),
        };
        f.seek(SeekFrom::Start(start as u64))?;
        if (start + hlen) as u64 > f.metadata()?.len() {
            return Err(Error::Invalid(format!("{}: the .npy header is cut", path.display())));
        }
        let mut hbytes = vec![0u8; hlen];
        f.read_exact(&mut hbytes)?;
        let header = String::from_utf8_lossy(&hbytes).to_string();
        let bad = |what: &str| Error::Invalid(format!("{}: {what} in .npy header", path.display()));

        let descr = field(&header, "descr").ok_or_else(|| bad("no descr"))?;
        let descr = descr.trim().trim_matches(|c| c == '\'' || c == '"');
        let dtype = match descr {
            "<f4" | "=f4" | "|f4" => Dtype::F32,
            "<f8" | "=f8" | "|f8" => Dtype::F64,
            other => {
                return Err(Error::Invalid(format!(
                    "{}: dtype {other} is not supported (use little-endian float32 or float64)",
                    path.display()
                )))
            }
        };
        let fortran = field(&header, "fortran_order")
            .ok_or_else(|| bad("no fortran_order"))?
            .trim()
            .starts_with("True");
        let shape = field(&header, "shape").ok_or_else(|| bad("no shape"))?;
        let open = shape.find('(').ok_or_else(|| bad("bad shape"))?;
        let close = shape.find(')').filter(|&c| c > open).ok_or_else(|| bad("bad shape"))?;
        let dims: Vec<usize> = shape[open + 1..close]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(|_| bad("bad shape")))
            .collect::<Result<_>>()?;
        let (n, d) = match dims.as_slice() {
            [n] => (*n, 1),
            [n, d] => (*n, *d),
            _ => return Err(bad("the array is not 1-D or 2-D")),
        };
        Self::from_mmap(path, start + hlen, n, d, dtype, fortran && d > 1)
    }

    /// Reads delimited text into memory. See `for_each_text_row`.
    pub fn read_text(path: &Path) -> Result<Dataset> {
        let mut data = Vec::<f64>::new();
        let mut d = 0usize;
        let mut n = 0usize;
        for_each_text_row(path, &mut |row| {
            if n == 0 {
                d = row.len();
            }
            data.extend_from_slice(row);
            n += 1;
            Ok(())
        })?;
        let ptr = data.as_ptr() as *const u8;
        Ok(Dataset {
            _store: Store::Owned(data),
            ptr,
            n,
            d,
            dtype: Dtype::F64,
            fortran: false,
            mapped: false,
        })
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }
    /// True if the data is a memory-mapped file.
    pub fn is_mapped(&self) -> bool {
        self.mapped
    }
    pub fn is_fortran(&self) -> bool {
        self.fortran
    }
}

impl Points for Dataset {
    fn n(&self) -> usize {
        self.n
    }
    fn d(&self) -> usize {
        self.d
    }
    #[inline]
    fn row_f64(&self, i: usize, out: &mut [f64]) {
        assert!(i < self.n && out.len() == self.d);
        let (n, d) = (self.n, self.d);
        unsafe {
            match (self.dtype, self.fortran) {
                (Dtype::F32, false) => {
                    let row = std::slice::from_raw_parts((self.ptr as *const f32).add(i * d), d);
                    for (o, &v) in out.iter_mut().zip(row) {
                        *o = v as f64;
                    }
                }
                (Dtype::F64, false) => {
                    let row = std::slice::from_raw_parts((self.ptr as *const f64).add(i * d), d);
                    out.copy_from_slice(row);
                }
                (Dtype::F32, true) => {
                    let p = self.ptr as *const f32;
                    for (k, o) in out.iter_mut().enumerate() {
                        *o = *p.add(k * n + i) as f64;
                    }
                }
                (Dtype::F64, true) => {
                    let p = self.ptr as *const f64;
                    for (k, o) in out.iter_mut().enumerate() {
                        *o = *p.add(k * n + i);
                    }
                }
            }
        }
    }
    fn storage_id(&self) -> Option<(usize, std::any::TypeId, bool)> {
        let ty = match self.dtype {
            Dtype::F32 => std::any::TypeId::of::<f32>(),
            Dtype::F64 => std::any::TypeId::of::<f64>(),
        };
        Some((self.ptr as usize, ty, self.fortran))
    }
}

/// Value of `'key': value` in a .npy header, up to the next key.
fn field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("'{key}'");
    let at = header.find(&pat)? + pat.len();
    let rest = header[at..].trim_start().strip_prefix(':')?;
    let end = if key == "shape" {
        rest.find(')').map(|e| e + 1)?
    } else {
        rest.find(',').unwrap_or(rest.len())
    };
    Some(&rest[..end])
}

/// Calls `f` for each numeric row of a text file.
///
/// The first line with data selects the separator for the whole file: a
/// semicolon, else a tab, else a comma, else spaces. With a semicolon, a
/// tab or a comma, an empty field is an error. The decimal mark is the
/// point. Empty lines and lines that start with `#` are skipped. The first
/// line is a header when none of its fields is a number; a line with
/// numbers and other text is an error.
pub fn for_each_text_row(path: &Path, f: &mut dyn FnMut(&[f64]) -> Result<()>) -> Result<()> {
    let reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut row = Vec::<f64>::new();
    let mut d = 0usize;
    let mut sep: Option<Option<char>> = None;
    let mut first = true;
    let spaces = |c: char| c == ' ' || c == '\r' || c == '\n';
    for (ln, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| {
            Error::Invalid(format!("{}: line {} cannot be read: {e}", path.display(), ln + 1))
        })?;
        let mut text = line.as_str();
        if ln == 0 {
            text = text.strip_prefix('\u{feff}').unwrap_or(text);
        }
        if text.trim().is_empty() || text.trim_start().starts_with('#') {
            continue;
        }
        let sep = *sep.get_or_insert_with(|| [';', '\t', ','].into_iter().find(|&c| text.contains(c)));
        let text = match sep {
            Some(_) => text.trim_matches(spaces),
            None => text.trim(),
        };
        let fail = |what: String| {
            Error::Invalid(format!("{}: line {}: {what}", path.display(), ln + 1))
        };
        row.clear();
        let (mut fields, mut bad, mut words) = (0usize, None::<String>, false);
        let mut token = |tok: &str| {
            let tok = tok.trim_matches(spaces).trim_matches('"').trim_matches(spaces);
            fields += 1;
            match tok.parse::<f64>() {
                Ok(v) => row.push(v),
                Err(_) => {
                    words |= !tok.is_empty();
                    bad.get_or_insert_with(|| tok.to_string());
                }
            }
        };
        match sep {
            Some(c) => text.split(c).for_each(&mut token),
            None => text.split_whitespace().for_each(&mut token),
        }
        if let Some(tok) = bad {
            if first && row.is_empty() && words {
                // No field is a number: the line is a header.
                first = false;
                continue;
            }
            let hint = if sep == Some(';') && tok.contains(',') {
                " (the decimal mark must be a point)"
            } else {
                ""
            };
            return Err(fail(if tok.is_empty() {
                format!("field {} of {fields} is empty", row.len() + 1)
            } else {
                format!("'{tok}' is not a number{hint}")
            }));
        }
        if d == 0 {
            d = row.len();
        }
        if row.len() != d {
            return Err(fail(format!("{} values, expected {d}", row.len())));
        }
        first = false;
        f(&row)?;
    }
    Ok(())
}

/// Bytes reserved for the header of a `.npy` file that this crate writes.
const NPY_HEADER_BYTES: usize = 128;

fn npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")
        ),
    };
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    let mut out = Vec::with_capacity(NPY_HEADER_BYTES);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    let hlen = NPY_HEADER_BYTES - 10;
    assert!(dict.len() < hlen, "shape too long for the header");
    out.extend_from_slice(&(hlen as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.resize(NPY_HEADER_BYTES - 1, b' ');
    out.push(b'\n');
    out
}

/// A `.npy` file that is written piece by piece.
pub struct NpyWriter {
    w: BufWriter<File>,
    descr: &'static str,
}

impl NpyWriter {
    /// `descr` is `<f4`, `<f8`, `<u4` or `<i8`.
    pub fn create(path: &Path, descr: &'static str, shape: &[usize]) -> Result<NpyWriter> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        w.write_all(&npy_header(descr, shape))?;
        Ok(NpyWriter { w, descr })
    }

    pub fn write_f64(&mut self, v: &[f64]) -> Result<()> {
        match self.descr {
            "<f8" => self.w.write_all(bytes_of(v))?,
            "<f4" => {
                for &x in v {
                    self.w.write_all(&(x as f32).to_le_bytes())?;
                }
            }
            _ => return Err(Error::Invalid("writer is not a float file".into())),
        }
        Ok(())
    }

    pub fn write_u32(&mut self, v: &[u32]) -> Result<()> {
        self.w.write_all(bytes_of(v))?;
        Ok(())
    }

    /// Writes the final shape and closes the file.
    pub fn finish(mut self, shape: &[usize]) -> Result<()> {
        self.w.flush()?;
        let mut f = self.w.into_inner().map_err(|e| Error::Io(e.into_error()))?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&npy_header(self.descr, shape))?;
        f.sync_data().ok();
        Ok(())
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
