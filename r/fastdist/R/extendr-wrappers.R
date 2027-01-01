# Calls into the compiled Rust code.

knn_impl <- function(x, queries, exclude_self, k, metric, threads, memory)
  .Call(wrap__knn_impl, x, queries, exclude_self, k, metric, threads, memory)

pdist_impl <- function(x, metric, threads)
  .Call(wrap__pdist_impl, x, metric, threads)

cdist_impl <- function(a, b, metric, threads)
  .Call(wrap__cdist_impl, a, b, metric, threads)

simd_path_impl <- function() .Call(wrap__simd_path_impl)
