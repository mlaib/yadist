// Forwards the routine registration from C to Rust.
void R_init_fastdist_extendr(void *dll);

void R_init_fastdist(void *dll) {
    R_init_fastdist_extendr(dll);
}
