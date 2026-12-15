use rupokar_native::conditioning::{frame_starts, priority_keep, Error};

#[test]
fn matches_recorded_priority_masks() {
    let mut n = 0;
    for line in include_str!("fixtures/codec_priority.tsv").lines().skip(1) {
        let f: Vec<_> = line.split('\t').collect();
        let parse = |s: &str| s.split(',').map(|v| v.parse::<f32>().unwrap()).collect::<Vec<_>>();
        let m = parse(f[1]);
        let r = parse(f[2]);
        let actual = priority_keep(&m, &r, f[0].parse().unwrap()).unwrap();
        let expected: Vec<_> = f[3].bytes().map(|b| b == b'1').collect();
        assert_eq!(actual, expected, "fixture {}", n);
        n += 1;
    }
    assert_eq!(n, 205);
}

#[test]
fn matches_temporal_groups() {
    let mut n = 0;
    for line in include_str!("fixtures/codec_frames.tsv").lines().skip(1) {
        let f: Vec<_> = line.split('\t').collect();
        let c = if f[1] == "none" { None } else { Some(f[1].parse().unwrap()) };
        let expected: Vec<usize> = f[2].split(',').map(|v| v.parse().unwrap()).collect();
        assert_eq!(frame_starts(f[0].parse().unwrap(), c, 4).unwrap(), expected);
        n += 1;
    }
    assert_eq!(n, 512);
}

#[test]
fn rejects_invalid_inputs() {
    assert_eq!(priority_keep(&[], &[], 0.7), Err(Error::InvalidInput));
    assert_eq!(priority_keep(&[1.0], &[f32::NAN], 0.7), Err(Error::InvalidInput));
    assert_eq!(priority_keep(&[1.0], &[1.0], 1.0), Err(Error::InvalidDrop));
    assert!(frame_starts(1, Some(0), 4).is_err());
}
