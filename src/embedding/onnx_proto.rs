//! A small reader for ONNX model files (protobuf wire format), only as far as the image encoder's
//! preparation for DirectML needs it (`vision_directml.rs`): the graph's nodes with their inputs,
//! outputs and integer attributes, its inputs and its int64 initializers. Not a general ONNX
//! parser; the app runs it only on a file whose checksum it knows. Pure, tested in
//! `tests_onnx_proto.rs`.
//!
//! - [`allowzero_off`]: every `Reshape` with `allowzero = 1` gets `allowzero = 0`. Both values are
//!   one byte on the wire, so the bytes are changed in place and the file keeps its length; the
//!   weights (in the `.onnx_data` file beside it) are not touched. DirectML stops at `Reshape` with
//!   `allowzero = 1`; the two values differ only where a target shape holds a 0.
//! - [`reshape_targets`]: the target shape of every `Reshape` for given input shapes, as far as it
//!   is built from initializers and the shapes of graph inputs (`Shape`, `Concat`); anything else is
//!   an error. Proves for a known file that no target shape holds a 0.

use std::collections::HashMap;

/// One field of a protobuf message: its number and value, with the value's byte offset in the
/// whole buffer.
enum Value<'a> {
    Varint(u64, usize),
    Bytes(&'a [u8]),
    Other,
}

fn varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(*pos).ok_or("truncated varint")?;
        *pos += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("varint too long".into())
}

/// The fields of the message `buf`, which starts at `base` in the whole buffer.
fn fields(buf: &[u8], base: usize) -> Result<Vec<(u64, Value<'_>)>, String> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let key = varint(buf, &mut pos)?;
        let value = match key & 7 {
            0 => {
                let at = base + pos;
                Value::Varint(varint(buf, &mut pos)?, at)
            }
            1 => {
                pos += 8;
                Value::Other
            }
            2 => {
                let len = usize::try_from(varint(buf, &mut pos)?).map_err(|_| "length too large")?;
                let end = pos.checked_add(len).filter(|&e| e <= buf.len()).ok_or("length past the end")?;
                let bytes = &buf[pos..end];
                pos = end;
                Value::Bytes(bytes)
            }
            5 => {
                pos += 4;
                Value::Other
            }
            w => return Err(format!("unsupported wire type {w}")),
        };
        if pos > buf.len() {
            return Err("field past the end".into());
        }
        out.push((key >> 3, value));
    }
    Ok(out)
}

/// Offset of `inner` inside `outer` (a sub-slice of it).
fn offset(outer: &[u8], inner: &[u8]) -> usize {
    inner.as_ptr() as usize - outer.as_ptr() as usize
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// An integer attribute of a node: its value and the offset of that value's varint.
#[derive(Debug, Clone, PartialEq)]
pub struct IntAttr {
    pub name: String,
    pub value: i64,
    pub at: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub ints: Vec<IntAttr>,
}

impl Node {
    pub fn int(&self, name: &str) -> Option<&IntAttr> {
        self.ints.iter().find(|a| a.name == name)
    }
}

/// What [`graph`] reads of a model.
#[derive(Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    /// Names of the graph's inputs, in order.
    pub inputs: Vec<String>,
    /// Int64 initializers (other types are left out).
    pub int64: HashMap<String, Vec<i64>>,
}

/// ONNX field numbers used here (onnx.proto3).
const MODEL_GRAPH: u64 = 7;
const GRAPH_NODE: u64 = 1;
const GRAPH_INITIALIZER: u64 = 5;
const GRAPH_INPUT: u64 = 11;
const NODE_INPUT: u64 = 1;
const NODE_OUTPUT: u64 = 2;
const NODE_OP_TYPE: u64 = 4;
const NODE_ATTRIBUTE: u64 = 5;
const ATTR_NAME: u64 = 1;
const ATTR_I: u64 = 3;
const TENSOR_DATA_TYPE: u64 = 2;
const TENSOR_INT64_DATA: u64 = 7;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW_DATA: u64 = 9;
const VALUE_INFO_NAME: u64 = 1;
const INT64: u64 = 7;

fn int64_tensor(buf: &[u8]) -> Result<Option<(String, Vec<i64>)>, String> {
    let (mut name, mut int64, mut data) = (String::new(), false, Vec::new());
    for (n, v) in fields(buf, 0)? {
        match (n, v) {
            (TENSOR_NAME, Value::Bytes(b)) => name = text(b),
            (TENSOR_DATA_TYPE, Value::Varint(t, _)) => int64 = t == INT64,
            (TENSOR_RAW_DATA, Value::Bytes(b)) => {
                data.extend(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))))
            }
            (TENSOR_INT64_DATA, Value::Varint(x, _)) => data.push(x as i64),
            (TENSOR_INT64_DATA, Value::Bytes(b)) => {
                let mut p = 0;
                while p < b.len() {
                    data.push(varint(b, &mut p)? as i64);
                }
            }
            _ => {}
        }
    }
    Ok(int64.then_some((name, data)))
}

fn node(model: &[u8], buf: &[u8]) -> Result<Node, String> {
    let mut node = Node { op_type: String::new(), inputs: Vec::new(), outputs: Vec::new(), ints: Vec::new() };
    for (n, v) in fields(buf, offset(model, buf))? {
        match (n, v) {
            (NODE_INPUT, Value::Bytes(b)) => node.inputs.push(text(b)),
            (NODE_OUTPUT, Value::Bytes(b)) => node.outputs.push(text(b)),
            (NODE_OP_TYPE, Value::Bytes(b)) => node.op_type = text(b),
            (NODE_ATTRIBUTE, Value::Bytes(a)) => {
                let (mut name, mut int) = (String::new(), None);
                for (an, av) in fields(a, offset(model, a))? {
                    match (an, av) {
                        (ATTR_NAME, Value::Bytes(b)) => name = text(b),
                        (ATTR_I, Value::Varint(x, at)) => int = Some((x as i64, at)),
                        _ => {}
                    }
                }
                if let Some((value, at)) = int {
                    node.ints.push(IntAttr { name, value, at });
                }
            }
            _ => {}
        }
    }
    Ok(node)
}

/// The graph of the ONNX model `model` (the `.onnx` file's bytes).
pub fn graph(model: &[u8]) -> Result<Graph, String> {
    let mut g = Graph::default();
    let mut found = false;
    for (n, v) in fields(model, 0)? {
        let (MODEL_GRAPH, Value::Bytes(gb)) = (n, v) else { continue };
        found = true;
        for (gn, gv) in fields(gb, offset(model, gb))? {
            match (gn, gv) {
                (GRAPH_NODE, Value::Bytes(b)) => g.nodes.push(node(model, b)?),
                (GRAPH_INITIALIZER, Value::Bytes(b)) => {
                    if let Some((name, data)) = int64_tensor(b)? {
                        g.int64.insert(name, data);
                    }
                }
                (GRAPH_INPUT, Value::Bytes(b)) => {
                    for (vn, vv) in fields(b, 0)? {
                        if let (VALUE_INFO_NAME, Value::Bytes(name)) = (vn, vv) {
                            g.inputs.push(text(name));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    found.then_some(g).ok_or_else(|| "no graph in the model".into())
}

/// `model` with `allowzero = 0` on every `Reshape` that had 1, and how many were changed.
pub fn allowzero_off(model: &[u8]) -> Result<(Vec<u8>, usize), String> {
    let g = graph(model)?;
    let mut out = model.to_vec();
    let mut changed = 0;
    for a in g.nodes.iter().filter(|n| n.op_type == "Reshape").filter_map(|n| n.int("allowzero")) {
        if a.value == 1 {
            // A varint 1 is the single byte 0x01; 0 is 0x00.
            if out[a.at] != 1 {
                return Err(format!("allowzero at {} is not a one-byte 1", a.at));
            }
            out[a.at] = 0;
            changed += 1;
        }
    }
    Ok((out, changed))
}

/// The target shape of every `Reshape` (`(node index, shape)`) when the graph inputs have the
/// shapes `input_shapes` (by name). Target shapes must be built from int64 initializers, `Shape`
/// of a graph input (with its `start`/`end`) and `Concat`; any other source is an error.
pub fn reshape_targets(model: &[u8], input_shapes: &HashMap<&str, Vec<i64>>) -> Result<Vec<(usize, Vec<i64>)>, String> {
    let g = graph(model)?;
    let producer: HashMap<&str, &Node> = g.nodes.iter().flat_map(|n| n.outputs.iter().map(move |o| (o.as_str(), n))).collect();
    fn value(name: &str, g: &Graph, producer: &HashMap<&str, &Node>, inputs: &HashMap<&str, Vec<i64>>) -> Result<Vec<i64>, String> {
        if let Some(v) = g.int64.get(name) {
            return Ok(v.clone());
        }
        let n = producer.get(name).ok_or_else(|| format!("{name}: neither initializer nor node output"))?;
        match n.op_type.as_str() {
            "Concat" => {
                let mut out = Vec::new();
                for i in &n.inputs {
                    out.extend(value(i, g, producer, inputs)?);
                }
                Ok(out)
            }
            "Shape" => {
                let src = &n.inputs[0];
                let dims = inputs.get(src.as_str()).ok_or_else(|| format!("Shape of {src}, not a graph input with a given shape"))?;
                let rank = dims.len() as i64;
                let clamp = |x: i64| (if x < 0 { x + rank } else { x }).clamp(0, rank) as usize;
                let start = clamp(n.int("start").map_or(0, |a| a.value));
                let end = clamp(n.int("end").map_or(rank, |a| a.value));
                Ok(dims.get(start..end.max(start)).unwrap_or_default().to_vec())
            }
            other => Err(format!("{name}: built by {other}, not followed")),
        }
    }
    g.nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op_type == "Reshape")
        .map(|(i, n)| {
            let target = n.inputs.get(1).ok_or_else(|| format!("Reshape #{i} without a shape input"))?;
            Ok((i, value(target, &g, &producer, input_shapes)?))
        })
        .collect()
}
