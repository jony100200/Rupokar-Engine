use rupokar_native::gguf::Gguf;
use std::{fs, path::PathBuf};
fn u32v(b: &mut Vec<u8>, v: u32) {
    b.extend(v.to_le_bytes());
}
fn u64v(b: &mut Vec<u8>, v: u64) {
    b.extend(v.to_le_bytes());
}
fn string(b: &mut Vec<u8>, s: &str) {
    u64v(b, s.len() as u64);
    b.extend(s.as_bytes());
}
fn fixture(offset: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    u32v(&mut b, 3);
    u64v(&mut b, 2);
    u64v(&mut b, 2);
    string(&mut b, "general.alignment");
    u32v(&mut b, 4);
    u32v(&mut b, 32);
    string(&mut b, "some.array");
    u32v(&mut b, 9);
    u32v(&mut b, 8);
    u64v(&mut b, 2);
    string(&mut b, "a");
    string(&mut b, "b");
    for (name, kind, off) in [("a", 0, 0), ("b", 8, offset)] {
        string(&mut b, name);
        u32v(&mut b, 1);
        u64v(&mut b, 32);
        u32v(&mut b, kind);
        u64v(&mut b, off);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend([0u8; 128]);
    b.extend([17u8; 34]);
    b
}
#[test]
fn bounded_catalog_and_payload() {
    let p: PathBuf = std::env::temp_dir().join(format!("rupokar-gguf-{}.gguf", std::process::id()));
    let result = std::panic::catch_unwind(|| {
        fs::write(&p, fixture(128)).unwrap();
        let mut g = Gguf::open(&p, 4096).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.tensors["b"].bytes, 34);
        let mut out = [0u8; 4];
        g.read_range("b", 30, &mut out).unwrap();
        assert_eq!(out, [17; 4]);
        assert!(g.read_range("b", 31, &mut out).is_err());
        assert!(Gguf::open(&p, 32).is_err());
        drop(g);
        fs::write(&p, fixture(96)).unwrap();
        assert!(Gguf::open(&p, 4096).is_err());
        fs::write(&p, fixture(129)).unwrap();
        assert!(Gguf::open(&p, 4096).is_err());
        let mut v = fixture(128);
        v.pop();
        fs::write(&p, v).unwrap();
        assert!(Gguf::open(&p, 4096).is_err());
    });
    let _ = fs::remove_file(p);
    result.unwrap();
}
