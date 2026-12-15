use rupokar_native::h3::VideoShape;
#[test]
fn rust_anything_recorded_geometry_matches_production() {
    let cases: Vec<[usize; 4]> = serde_json::from_str(include_str!("fixtures/h3_temporal_ra.json")).unwrap();
    assert!(cases.len() >= 500);
    for [requested, frames, latent, audio] in cases {
        let got = VideoShape::new(32, 32, requested).unwrap();
        assert_eq!([got.frames, got.latent_frames, got.audio_frames], [frames, latent, audio], "requested {requested}");
    }
}
