// Forwards the routine registration from C to Rust.
void R_init_exactdist_extendr(void *dll);

void R_init_exactdist(void *dll) {
    R_init_exactdist_extendr(dll);
}
