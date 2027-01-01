//! Read access to a set of points.

/// A set of `n` points in `d` dimensions.
pub trait Points: Sync {
    fn n(&self) -> usize;
    fn d(&self) -> usize;
    /// Copies point `i` into `out` as float64. `out.len()` is `d`.
    fn row_f64(&self, i: usize, out: &mut [f64]);
    /// Optional identity of the backing buffer: `(ptr, element_type, col_major)`.
    /// Two sets with the same shape and the same `Some(...)` identity hold
    /// the same values.
    #[doc(hidden)]
    fn storage_id(&self) -> Option<(usize, std::any::TypeId, bool)> {
        None
    }
}

/// Element types that the input can have.
pub trait Scalar: Copy + Sync + Send + 'static {
    fn to_f64(self) -> f64;
}

impl Scalar for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Scalar for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

/// Points stored one after the other (C order, NumPy default).
#[derive(Clone, Copy)]
pub struct RowMajor<'a, T> {
    data: &'a [T],
    n: usize,
    d: usize,
}

impl<'a, T: Scalar> RowMajor<'a, T> {
    pub fn new(data: &'a [T], n: usize, d: usize) -> Self {
        assert_eq!(data.len(), n * d, "data length is not n * d");
        RowMajor { data, n, d }
    }
}

impl<T: Scalar> Points for RowMajor<'_, T> {
    fn n(&self) -> usize {
        self.n
    }
    fn d(&self) -> usize {
        self.d
    }
    #[inline]
    fn row_f64(&self, i: usize, out: &mut [f64]) {
        let row = &self.data[i * self.d..(i + 1) * self.d];
        for (o, &v) in out.iter_mut().zip(row) {
            *o = v.to_f64();
        }
    }
    fn storage_id(&self) -> Option<(usize, std::any::TypeId, bool)> {
        Some((self.data.as_ptr() as usize, std::any::TypeId::of::<T>(), false))
    }
}

/// Points stored one coordinate after the other (Fortran order, R matrices).
#[derive(Clone, Copy)]
pub struct ColMajor<'a, T> {
    data: &'a [T],
    n: usize,
    d: usize,
}

impl<'a, T: Scalar> ColMajor<'a, T> {
    pub fn new(data: &'a [T], n: usize, d: usize) -> Self {
        assert_eq!(data.len(), n * d, "data length is not n * d");
        ColMajor { data, n, d }
    }
}

impl<T: Scalar> Points for ColMajor<'_, T> {
    fn n(&self) -> usize {
        self.n
    }
    fn d(&self) -> usize {
        self.d
    }
    #[inline]
    fn row_f64(&self, i: usize, out: &mut [f64]) {
        assert!(i < self.n);
        for (k, o) in out.iter_mut().enumerate() {
            *o = self.data[k * self.n + i].to_f64();
        }
    }
    fn storage_id(&self) -> Option<(usize, std::any::TypeId, bool)> {
        Some((self.data.as_ptr() as usize, std::any::TypeId::of::<T>(), true))
    }
}

/// Points in either storage order.
#[derive(Clone, Copy)]
pub enum AnyOrder<'a, T> {
    Row(RowMajor<'a, T>),
    Col(ColMajor<'a, T>),
}

impl<T: Scalar> Points for AnyOrder<'_, T> {
    fn n(&self) -> usize {
        match self {
            AnyOrder::Row(p) => p.n(),
            AnyOrder::Col(p) => p.n(),
        }
    }
    fn d(&self) -> usize {
        match self {
            AnyOrder::Row(p) => p.d(),
            AnyOrder::Col(p) => p.d(),
        }
    }
    #[inline]
    fn row_f64(&self, i: usize, out: &mut [f64]) {
        match self {
            AnyOrder::Row(p) => p.row_f64(i, out),
            AnyOrder::Col(p) => p.row_f64(i, out),
        }
    }
    fn storage_id(&self) -> Option<(usize, std::any::TypeId, bool)> {
        match self {
            AnyOrder::Row(p) => p.storage_id(),
            AnyOrder::Col(p) => p.storage_id(),
        }
    }
}
