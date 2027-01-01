# Bytes from a number or from text such as "512M" or "4G" (NULL = 1 GiB).
memory_bytes <- function(memory) {
  if (is.null(memory)) return(0)
  if (length(memory) != 1L || is.na(memory)) {
    stop("cannot read memory size")
  }
  if (is.numeric(memory)) {
    bytes <- as.numeric(memory)
  } else if (is.character(memory)) {
    text <- sub("I?B?$", "", toupper(trimws(memory)))
    units <- c(K = 2^10, M = 2^20, G = 2^30, T = 2^40)
    last <- substr(text, nchar(text), nchar(text))
    if (nzchar(text) && last %in% names(units)) {
      num <- trimws(substr(text, 1L, nchar(text) - 1L))
      mult <- units[[last]]
    } else {
      num <- text
      mult <- 1
    }
    v <- suppressWarnings(as.numeric(num))
    if (is.na(v)) stop("cannot read memory size '", memory, "'")
    bytes <- v * mult
  } else {
    stop("cannot read memory size")
  }
  if (!is.finite(bytes) || bytes <= 0) {
    stop("memory size is not positive")
  }
  if (bytes < 1 || bytes >= 1.8e19) {
    stop("memory size is not between 1 byte and the address space")
  }
  bytes
}

METRICS <- c("euclidean", "sqeuclidean", "cosine")

as_points <- function(x, name) {
  if (is.data.frame(x)) x <- as.matrix(x)
  if (is.null(dim(x))) x <- matrix(x, ncol = 1)
  if (!is.matrix(x) || !is.numeric(x)) {
    stop(name, " must be a numeric matrix (points in rows)")
  }
  storage.mode(x) <- "double"
  x
}

#' Exact k nearest neighbors
#'
#' @param x Numeric matrix, one reference point per row.
#' @param k Number of neighbors.
#' @param queries Optional matrix of query points. Without it, the queries
#'   are the rows of `x` and a point is not its own neighbor.
#' @param metric "euclidean", "sqeuclidean" or "cosine".
#' @param threads Number of threads (0 = all available).
#' @param memory Budget for the working buffers, in bytes or as text
#'   ("512M", "4G"). Default: 1 GiB. The result does not depend on it.
#' @return A list with `indices` (integer matrix, 1-based, neighbors ordered
#'   by distance, then by index) and `distances` (numeric matrix).
knn <- function(x, k, queries = NULL, metric = "euclidean", threads = 0, memory = NULL) {
  x <- as_points(x, "x")
  metric <- match.arg(metric, METRICS)
  exclude_self <- is.null(queries)
  if (length(k) != 1 || is.na(k) || k < 1 || k > nrow(x) - exclude_self) {
    stop("k must be between 1 and the number of available neighbors")
  }
  q <- if (exclude_self) x else as_points(queries, "queries")
  if (ncol(q) != ncol(x)) stop("queries and x must have the same number of columns")
  knn_impl(x, q, exclude_self, as.integer(k), metric, as.integer(threads), memory_bytes(memory))
}

#' Exact distance matrix of one set of points
#'
#' @param x Numeric matrix, one point per row.
#' @param metric "euclidean", "sqeuclidean" or "cosine".
#' @param threads Number of threads (0 = all available).
#' @return An object of class `dist`.
pdist <- function(x, metric = "euclidean", threads = 0) {
  x <- as_points(x, "x")
  metric <- match.arg(metric, METRICS)
  v <- pdist_impl(x, metric, as.integer(threads))
  # The row-wise upper triangle has the same order as the `dist` class.
  n <- nrow(x)
  structure(v, Size = n, Labels = rownames(x), Diag = FALSE, Upper = FALSE,
            method = metric, class = "dist")
}

#' Exact distance matrix between two sets of points
#'
#' @param a,b Numeric matrices, one point per row.
#' @param metric "euclidean", "sqeuclidean" or "cosine".
#' @param threads Number of threads (0 = all available).
#' @return A numeric matrix with `nrow(a)` rows and `nrow(b)` columns.
cdist <- function(a, b, metric = "euclidean", threads = 0) {
  metric <- match.arg(metric, METRICS)
  a <- as_points(a, "a")
  b <- as_points(b, "b")
  if (ncol(a) != ncol(b)) stop("a and b must have the same number of columns")
  cdist_impl(a, b, metric, as.integer(threads))
}

#' Name of the SIMD path in use on this CPU
simd_path <- function() simd_path_impl()
