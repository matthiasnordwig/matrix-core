//! Tests for `onnx_proto.rs` on small ONNX models written here byte by byte (protobuf wire format).
//! The real image encoder is checked in `tests_vision_directml.rs`.

use std::collections::HashMap;

use proptest::prelude::*;

use super::onnx_proto::*;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
fn bytes_field(n: u64, b: &[u8], out: &mut Vec<u8>) {
    varint(n << 3 | 2, out);
    varint(b.len() as u64, out);
    out.extend_from_slice(b);
}
fn int_field(n: u64, v: i64, out: &mut Vec<u8>) {
    varint(n << 3, out);
    varint(v as u64, out);
}

/// A node: op type, inputs, outputs, integer attributes (name, value). Each attribute also carries
/// its `type` field (20 = INT) after the value, as exporters write it.
fn node(op: &str, inputs: &[&str], outputs: &[&str], ints: &[(&str, i64)]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        bytes_field(1, i.as_bytes(), &mut n);
    }
    for o in outputs {
        bytes_field(2, o.as_bytes(), &mut n);
    }
    bytes_field(4, op.as_bytes(), &mut n);
    for (name, v) in ints {
        let mut a = Vec::new();
        bytes_field(1, name.as_bytes(), &mut a);
        int_field(3, *v, &mut a);
        int_field(20, 2, &mut a);
        bytes_field(5, &a, &mut n);
    }
    n
}
/// An int64 initializer, raw little-endian data (`raw`) or packed `int64_data`.
fn int64_init(name: &str, data: &[i64], raw: bool) -> Vec<u8> {
    let mut t = Vec::new();
    int_field(1, data.len() as i64, &mut t);
    int_field(2, 7, &mut t);
    bytes_field(8, name.as_bytes(), &mut t);
    if raw {
        let b: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        bytes_field(9, &b, &mut t);
    } else {
        let mut p = Vec::new();
        for x in data {
            varint(*x as u64, &mut p);
        }
        bytes_field(7, &p, &mut t);
    }
    t
}
fn model(nodes: &[Vec<u8>], inits: &[Vec<u8>], inputs: &[&str]) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        bytes_field(1, n, &mut g);
    }
    for i in inits {
        bytes_field(5, i, &mut g);
    }
    for i in inputs {
        let mut vi = Vec::new();
        bytes_field(1, i.as_bytes(), &mut vi);
        bytes_field(11, &vi, &mut g);
    }
    let mut m = Vec::new();
    int_field(1, 8, &mut m); // ir_version before the graph
    bytes_field(7, &g, &mut m);
    m
}

#[test]
fn allowzero_off_changes_only_reshape_with_one() {
    let m = model(
        &[
            node("Reshape", &["x", "s"], &["y"], &[("allowzero", 1)]),
            node("Reshape", &["y", "s"], &["z"], &[("allowzero", 0)]),
            node("Gather", &["z", "i"], &["w"], &[("allowzero", 1), ("axis", 1)]),
            node("Reshape", &["w", "s"], &["v"], &[]),
        ],
        &[],
        &["x"],
    );
    let (out, changed) = allowzero_off(&m).unwrap();
    assert_eq!(changed, 1);
    assert_eq!(out.len(), m.len());
    assert_eq!(out.iter().zip(&m).filter(|(a, b)| a != b).count(), 1, "exactly one byte differs");
    let g = graph(&out).unwrap();
    assert_eq!(g.nodes[0].int("allowzero").unwrap().value, 0);
    assert_eq!(g.nodes[2].int("allowzero").unwrap().value, 1, "only Reshape is touched");
    assert_eq!(g.nodes[2].int("axis").unwrap().value, 1);
    assert_eq!(allowzero_off(&out).unwrap(), (out.clone(), 0), "a second pass changes nothing");
}

#[test]
fn graph_reads_nodes_inputs_and_int64_initializers() {
    let m = model(
        &[node("Shape", &["px"], &["s"], &[("start", 0), ("end", 1)])],
        &[int64_init("a", &[-1, 64], true), int64_init("b", &[768], false)],
        &["px", "pos"],
    );
    let g = graph(&m).unwrap();
    assert_eq!(g.inputs, ["px", "pos"]);
    assert_eq!(g.nodes[0].op_type, "Shape");
    assert_eq!(g.nodes[0].outputs, ["s"]);
    assert_eq!(g.int64["a"], [-1, 64]);
    assert_eq!(g.int64["b"], [768]);
}

#[test]
fn reshape_targets_follow_shape_and_concat() {
    let m = model(
        &[
            node("Shape", &["px"], &["b"], &[("start", 0), ("end", 1)]),
            node("Shape", &["px"], &["p"], &[("start", 1), ("end", 2)]),
            node("Concat", &["b", "p", "c"], &["t"], &[("axis", 0)]),
            node("Reshape", &["x", "t"], &["y"], &[("allowzero", 1)]),
            node("Reshape", &["y", "m1"], &["z"], &[("allowzero", 1)]),
        ],
        &[int64_init("c", &[-1, 64], true), int64_init("m1", &[-1], false)],
        &["px"],
    );
    let shapes = HashMap::from([("px", vec![2, 1260, 768])]);
    assert_eq!(reshape_targets(&m, &shapes).unwrap(), vec![(3, vec![2, 1260, -1, 64]), (4, vec![-1])]);
}

#[test]
fn reshape_targets_refuse_what_they_cannot_follow() {
    // A target computed by another op (could hold a 0 the reader cannot see).
    let m = model(
        &[node("Mul", &["a", "a"], &["t"], &[]), node("Reshape", &["x", "t"], &["y"], &[])],
        &[int64_init("a", &[2], true)],
        &["x"],
    );
    assert!(reshape_targets(&m, &HashMap::new()).unwrap_err().contains("Mul"));
    // Shape of a tensor that is not a graph input with a given shape.
    let m = model(&[node("Shape", &["h"], &["t"], &[]), node("Reshape", &["x", "t"], &["y"], &[])], &[], &["x"]);
    assert!(reshape_targets(&m, &HashMap::new()).is_err());
}

#[test]
fn broken_bytes_are_errors_not_panics() {
    assert!(graph(&[]).is_err(), "no graph");
    assert!(graph(&[0x3a, 0x05, 0x01]).is_err(), "length past the end");
    assert!(graph(&[0x08]).is_err(), "truncated varint");
}

proptest! {
    /// Any mix of nodes: afterwards no Reshape keeps allowzero = 1, every other attribute keeps its
    /// value, the length stays and only the changed bytes differ.
    #[test]
    fn allowzero_off_keeps_everything_else(spec in prop::collection::vec((0usize..3, 0i64..3, -5i64..300), 0..12)) {
        let ops = ["Reshape", "Gather", "Concat"];
        let nodes: Vec<Vec<u8>> = spec.iter().map(|&(op, az, other)| node(ops[op], &["x", "s"], &["y"], &[("allowzero", az), ("k", other)])).collect();
        let m = model(&nodes, &[], &["x"]);
        let (out, changed) = allowzero_off(&m).unwrap();
        prop_assert_eq!(out.len(), m.len());
        prop_assert_eq!(out.iter().zip(&m).filter(|(a, b)| a != b).count(), changed);
        prop_assert_eq!(changed, spec.iter().filter(|&&(op, az, _)| op == 0 && az == 1).count());
        let (before, after) = (graph(&m).unwrap(), graph(&out).unwrap());
        for (b, a) in before.nodes.iter().zip(&after.nodes) {
            let reshape_one = b.op_type == "Reshape" && b.int("allowzero").unwrap().value == 1;
            let want = if reshape_one { 0 } else { b.int("allowzero").unwrap().value };
            prop_assert_eq!(a.int("allowzero").unwrap().value, want);
            prop_assert_eq!(a.int("k").unwrap().value, b.int("k").unwrap().value);
        }
    }

    /// Random bytes never panic the reader.
    #[test]
    fn reader_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..200)) {
        let _ = graph(&bytes);
        let _ = allowzero_off(&bytes);
    }
}
