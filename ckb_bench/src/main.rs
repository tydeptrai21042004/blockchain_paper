#![no_std]
#![no_main]

mod batch_vectors;
mod lenet_vectors;
use ckb_hash::blake2b_256;
use ckb_std::{default_alloc, entry, env::argv};
use core::ptr::{addr_of_mut, write_volatile};
use lenet_vectors::{checkpoint_matches, load_checkpoint, CONV1_B, CONV1_W,
    CONV2_B, CONV2_W, FC1_B, FC1_W, FC2_B, FC2_W, FC3_B, FC3_W,
    LENET_STATE_LENS, SHIFTS};
entry!(program_entry);
default_alloc!();
static mut SINK: i64 = 0;
const TRACE_MAX_STATE: usize = 4704;

fn hash_pair(left: &[u8;32], right: &[u8;32]) -> [u8;32] {
    let mut data = [0u8;64];
    data[..32].copy_from_slice(left);
    data[32..].copy_from_slice(right);
    blake2b_256(&data)
}

#[inline(always)]
fn quantize_i64(acc: i64, shift: u32) -> i32 {
    let shifted = acc >> shift;
    if shifted > 32767 {
        32767
    } else if shifted < -32768 {
        -32768
    } else {
        shifted as i32
    }
}

#[inline(never)]
fn qconv2d(
    input: &[i32],
    cin: usize,
    h: usize,
    w: usize,
    cout: usize,
    kernel: usize,
    weights: &[i8],
    bias: &[i32],
    shift: u32,
    output: &mut [i32],
) -> usize {
    let oh = h - kernel + 1;
    let ow = w - kernel + 1;
    let out_len = cout * oh * ow;
    if input.len() != cin * h * w
        || weights.len() != cout * cin * kernel * kernel
        || bias.len() != cout
        || output.len() < out_len
    {
        return 0;
    }

    for oc in 0..cout {
        for y in 0..oh {
            for x in 0..ow {
                let mut acc = bias[oc] as i64;
                for ic in 0..cin {
                    for ky in 0..kernel {
                        for kx in 0..kernel {
                            let src = ic * h * w + (y + ky) * w + (x + kx);
                            let wi = ((oc * cin + ic) * kernel + ky) * kernel + kx;
                            acc += (input[src] as i64) * (weights[wi] as i64);
                        }
                    }
                }
                output[oc * oh * ow + y * ow + x] = quantize_i64(acc, shift);
            }
        }
    }
    out_len
}

#[inline(never)]
fn qrelu(input: &[i32], output: &mut [i32]) -> usize {
    if output.len() < input.len() {
        return 0;
    }
    for (dst, src) in output[..input.len()].iter_mut().zip(input.iter()) {
        *dst = if *src > 0 { *src } else { 0 };
    }
    input.len()
}

#[inline(never)]
fn qmaxpool2x2(
    input: &[i32],
    channels: usize,
    h: usize,
    w: usize,
    output: &mut [i32],
) -> usize {
    if input.len() != channels * h * w || h % 2 != 0 || w % 2 != 0 {
        return 0;
    }
    let oh = h / 2;
    let ow = w / 2;
    let out_len = channels * oh * ow;
    if output.len() < out_len {
        return 0;
    }

    let mut out_index = 0usize;
    for c in 0..channels {
        let base = c * h * w;
        for y in 0..oh {
            for x in 0..ow {
                let i0 = base + (2 * y) * w + 2 * x;
                let mut m = input[i0];
                let v1 = input[i0 + 1];
                let v2 = input[i0 + w];
                let v3 = input[i0 + w + 1];
                if v1 > m { m = v1; }
                if v2 > m { m = v2; }
                if v3 > m { m = v3; }
                output[out_index] = m;
                out_index += 1;
            }
        }
    }
    out_len
}

#[inline(never)]
fn qcopy(input: &[i32], output: &mut [i32]) -> usize {
    if output.len() < input.len() {
        return 0;
    }
    output[..input.len()].copy_from_slice(input);
    input.len()
}

#[inline(never)]
fn qfc(
    input: &[i32],
    outputs: usize,
    weights: &[i8],
    bias: &[i32],
    shift: u32,
    output: &mut [i32],
) -> usize {
    let inputs = input.len();
    if weights.len() != outputs * inputs || bias.len() != outputs || output.len() < outputs {
        return 0;
    }
    for o in 0..outputs {
        let mut acc = bias[o] as i64;
        let base = o * inputs;
        for i in 0..inputs {
            acc += (input[i] as i64) * (weights[base + i] as i64);
        }
        output[o] = quantize_i64(acc, shift);
    }
    outputs
}

#[inline(never)]
fn apply_lenet_op(op: usize, input: &[i32], output: &mut [i32]) -> usize {
    match op {
        1 => qconv2d(input, 1, 32, 32, 6, 5, &CONV1_W, &CONV1_B, SHIFTS[0], output),
        2 => qrelu(input, output),
        3 => qmaxpool2x2(input, 6, 28, 28, output),
        4 => qconv2d(input, 6, 14, 14, 16, 5, &CONV2_W, &CONV2_B, SHIFTS[1], output),
        5 => qrelu(input, output),
        6 => qmaxpool2x2(input, 16, 10, 10, output),
        7 => qcopy(input, output),
        8 => qfc(input, 120, &FC1_W, &FC1_B, SHIFTS[2], output),
        9 => qrelu(input, output),
        10 => qfc(input, 84, &FC2_W, &FC2_B, SHIFTS[3], output),
        11 => qrelu(input, output),
        12 => qfc(input, 10, &FC3_W, &FC3_B, SHIFTS[4], output),
        _ => 0,
    }
}

// The full checkpoint equality is the verification criterion. This bounded
// checksum only feeds the volatile sink; it is not a cryptographic commitment.
// At most TRACE_MAX_STATE i32 values are summed, so the result fits in i64
// and cannot equal the reserved i64::MIN failure sentinel.
#[inline(never)]
fn checksum_state(state: &[i32]) -> i64 {
    state.iter().map(|&value| i64::from(value)).sum()
}

#[inline(never)]
fn bench_lenet_block(start: usize, end: usize, corrupt: bool) -> i64 {
    // A genuine state-chained interval verifier.  It loads the exact committed
    // checkpoint S_start generated by generate_lenet_vectors.py, re-executes
    // f_{start+1}..f_end using deterministic quantized LeNet-5 dimensions, and
    // accepts the benchmark only when the result exactly equals S_end.
    //
    // This benchmark includes checkpoint memory copy, arithmetic, and final
    // state comparison.  It still excludes transaction/witness syscalls and
    // Merkle authentication, which are measured separately.
    if start >= end || end > 12 {
        return i64::MIN;
    }

    let mut a = [0i32; TRACE_MAX_STATE];
    let mut b = [0i32; TRACE_MAX_STATE];
    let mut len = load_checkpoint(start, &mut a);
    if len != LENET_STATE_LENS[start] {
        return i64::MIN;
    }

    let mut current_in_a = true;
    let mut op = start + 1;
    while op <= end {
        let next_len = if current_in_a {
            apply_lenet_op(op, &a[..len], &mut b)
        } else {
            apply_lenet_op(op, &b[..len], &mut a)
        };
        if next_len == 0 || next_len != LENET_STATE_LENS[op] {
            return i64::MIN;
        }
        len = next_len;
        current_in_a = !current_in_a;
        op += 1;
    }

    // Negative test: perturb the computed checkpoint before the actual equality check.
    if corrupt { if current_in_a { a[0] ^= 1; } else { b[0] ^= 1; } }
    let final_state = if current_in_a { &a[..len] } else { &b[..len] };
    if !checkpoint_matches(end, final_state, len) {
        return i64::MIN;
    }
    checksum_state(final_state)
}

#[inline(never)]
fn bench_batch(case: usize, corrupt: bool) -> i64 {
    use batch_vectors::{CASES, ROOT};
    let (leaves, proof) = match CASES.get(case) { Some(v) => *v, None => return i64::MIN };
    let mut nodes = [[0u8;32];32];
    let mut present = [false;32];
    for (index, value) in leaves.iter().chain(proof.iter()) {
        if *index == 0 || *index >= 32 || present[*index] { return i64::MIN; }
        nodes[*index] = *value; present[*index] = true;
    }
    if corrupt { nodes[proof[0].0][0] ^= 1; }
    for i in (1..16).rev() {
        if present[2*i] && present[2*i+1] {
            if present[i] { return i64::MIN; }
            nodes[i] = hash_pair(&nodes[2*i], &nodes[2*i+1]); present[i] = true;
        }
    }
    if !present[1] || nodes[1] != ROOT { return i64::MIN; }
    let mut out = [0u8;8]; out.copy_from_slice(&nodes[1][..8]); i64::from_le_bytes(out)
}

fn program_entry() -> i8 {
    // ckb-debugger 1.1.1 --mode fast forwards positional args unchanged.
    let args = argv();
    let number = |i: usize| -> Option<usize> { args.get(i)?.to_str().ok()?.parse().ok() };
    let kind = match args.first() { Some(a) => a.to_bytes(), None => return 2 };
    let checksum = match kind {
        b"lenet" | b"lenet_bad" if args.len() == 3 => {
            match (number(1), number(2)) {
                (Some(i), Some(j)) if i < j && j <= 12 => bench_lenet_block(i,j,kind==b"lenet_bad"),
                _ => return 2,
            }
        },
        b"batch" | b"batch_bad" if args.len() == 2 => {
            match number(1) { Some(k) if k < batch_vectors::CASES.len() => bench_batch(k,kind==b"batch_bad"), _ => return 2 }
        },
        _ => return 2,
    };
    if checksum == i64::MIN { return 1; }
    unsafe { write_volatile(addr_of_mut!(SINK), checksum); }
    0
}
