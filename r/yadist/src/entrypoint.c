// Forwards the routine registration from C to Rust.
void R_init_yadist_extendr(void *dll);

void R_init_yadist(void *dll) {
    R_init_yadist_extendr(dll);
}
