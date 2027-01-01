library(yadist)

# The definition: a float64 loop in index order.
plain_sq <- function(x, y) {
  acc <- 0
  for (k in seq_along(x)) {
    t <- x[k] - y[k]
    acc <- acc + t * t
  }
  acc
}

set.seed(1)
x <- matrix(1e3 + rnorm(120 * 6), ncol = 6)
k <- 5

res <- knn(x, k, metric = "sqeuclidean", threads = 2)
for (i in seq_len(nrow(x))) {
  d <- vapply(seq_len(nrow(x)), function(j) plain_sq(x[i, ], x[j, ]), 0)
  d[i] <- Inf
  ord <- order(d, seq_along(d))[1:k]
  stopifnot(identical(res$indices[i, ], ord))
  stopifnot(identical(res$distances[i, ], d[ord]))
}

# The memory budget and the number of threads do not change the result.
res2 <- knn(x, k, metric = "sqeuclidean", threads = 1, memory = "30K")
stopifnot(identical(res, res2))

# Queries.
q <- matrix(rnorm(10 * 6), ncol = 6)
rq <- knn(x, 3, queries = q)
stopifnot(all(dim(rq$indices) == c(10, 3)))
d1 <- sqrt(vapply(seq_len(nrow(x)), function(j) plain_sq(q[1, ], x[j, ]), 0))
stopifnot(identical(rq$distances[1, ], sort(d1)[1:3]))

# Distance matrices agree with stats::dist.
p <- pdist(x)
stopifnot(inherits(p, "dist"), isTRUE(all.equal(as.vector(p), as.vector(dist(x)), tolerance = 1e-12)))
cm <- cdist(x[1:7, ], x)
stopifnot(isTRUE(all.equal(cm, as.matrix(dist(x))[1:7, ], check.attributes = FALSE, tolerance = 1e-12)))
stopifnot(identical(cdist(x[1:7, ], x, metric = "sqeuclidean")[2, 5], plain_sq(x[2, ], x[5, ])))

# Errors.
stopifnot(inherits(try(knn(x, 1000), silent = TRUE), "try-error"))
stopifnot(inherits(try(knn(x, nrow(x)), silent = TRUE), "try-error"))
stopifnot(inherits(try(knn(x, 2, metric = "manhattan"), silent = TRUE), "try-error"))
for (bad in c(NA_real_, NaN, Inf, -Inf)) {
  xb <- x
  xb[3, 2] <- bad
  stopifnot(inherits(try(knn(xb, 2), silent = TRUE), "try-error"))
  qb <- q
  qb[2, 1] <- bad
  stopifnot(inherits(try(knn(x, 2, queries = qb), silent = TRUE), "try-error"))
}
for (bad_mem in list(0, -1, 0.5, "0", "0.5", "-4M", "abc", "", NA, Inf, TRUE)) {
  stopifnot(inherits(try(knn(x, 2, memory = bad_mem), silent = TRUE), "try-error"))
}
cat("yadist R tests passed, SIMD path:", simd_path(), "\n")
