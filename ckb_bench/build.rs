fn main() {
    for key in ["BENCH_KIND","BENCH_SIZE","BENCH_START","BENCH_END","BENCH_LEAF_INDEX"] { println!("cargo:rerun-if-env-changed={key}"); }
    println!("cargo:rerun-if-changed=src/lenet_vectors.rs");
    println!("cargo:rerun-if-changed=src/batch_vectors.rs");
    println!("cargo:rerun-if-changed=src/main.rs");
    println!("cargo:rerun-if-changed=src/merkle_vectors.rs");
}
