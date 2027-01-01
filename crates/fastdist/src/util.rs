//! Small helpers: a cache-line aligned buffer.

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::ops::{Deref, DerefMut};

/// A zero-initialised buffer aligned to 64 bytes.
pub struct ABuf<T> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for ABuf<T> {}
unsafe impl<T: Sync> Sync for ABuf<T> {}

impl<T: Copy> ABuf<T> {
    fn layout(len: usize) -> Layout {
        let bytes = (len * std::mem::size_of::<T>()).max(64);
        Layout::from_size_align(bytes, 64).expect("buffer too large")
    }

    /// Only for plain numeric types, where all-zero bytes are a valid value.
    pub fn zeroed(len: usize) -> Self {
        let layout = Self::layout(len);
        let ptr = unsafe { alloc_zeroed(layout) } as *mut T;
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        ABuf { ptr, len }
    }
}

impl<T> Deref for ABuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> DerefMut for ABuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for ABuf<T> {
    fn drop(&mut self) {
        let bytes = (self.len * std::mem::size_of::<T>()).max(64);
        unsafe { dealloc(self.ptr as *mut u8, Layout::from_size_align_unchecked(bytes, 64)) }
    }
}
