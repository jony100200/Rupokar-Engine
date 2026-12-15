use rupokar_native::teacache::{Config, Decision, Error, State};

#[test]
fn matches_original_comfyui_oracle() {
    let mut state = State::default();
    let mut last = "";
    let mut count = 0;
    for line in include_str!("fixtures/teacache.tsv").lines().skip(1) {
        let f: Vec<_> = line.split('\t').collect();
        assert_eq!(f.len(), 11);
        if last != f[0] {
            state.reset();
            last = f[0];
        }
        let cfg =
            Config::new(f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap(), f[5].parse().unwrap())
                .unwrap();
        let input: Vec<f32> = f[6].split(',').map(|s| s.parse().unwrap()).collect();
        let result = state.advance(cfg, &input).unwrap();
        assert_eq!(result == Decision::Reuse, f[7] == "1", "{} step {}", f[0], f[1]);
        assert!((state.accumulated() - f[8].parse::<f64>().unwrap()).abs() < 1e-6);
        assert_eq!(state.counts(), (f[9].parse().unwrap(), f[10].parse().unwrap()));
        count += 1;
    }
    assert_eq!(count, 25);
}

#[test]
fn rejects_invalid_inputs_without_advancing() {
    let cfg = Config::new(0.1, 0, -1, 2).unwrap();
    let mut state = State::default();
    assert_eq!(state.advance(cfg, &[]), Err(Error::InvalidInput));
    assert_eq!(state.advance(cfg, &[f32::NAN]), Err(Error::InvalidInput));
    assert_eq!(state.counts(), (0, 0));
    assert_eq!(state.advance(cfg, &[1.0]), Ok(Decision::Compute));
    assert_eq!(state.advance(cfg, &[1.0, 2.0]), Err(Error::ShapeChanged));
    assert_eq!(state.advance(cfg, &[1.0]), Ok(Decision::Compute));
    assert_eq!(state.advance(cfg, &[1.0]), Err(Error::Finished));
}

#[test]
fn rejects_bad_config() {
    assert!(Config::new(f64::NAN, 0, -1, 5).is_err());
    assert!(Config::new(0.1, 0, -6, 5).is_err());
    assert!(Config::new(0.1, 0, 1, 0).is_err());
}
