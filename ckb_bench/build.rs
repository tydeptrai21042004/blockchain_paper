fn main() {
    for file in ["src/lenet_vectors.rs", "src/batch_vectors.rs", "src/main.rs"] {
        println!("cargo:rerun-if-changed={file}");
    }
}
