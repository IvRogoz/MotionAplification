// A level is a contiguous plane, followed immediately by the next coarser one.
// Only the packed input/output plane crosses the PCIe bus.
struct Params {
    w: u32, h: u32, start: u32, coarse: u32,
    b0: f32, a1: f32, a2: f32, gain: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> pyramid: array<f32>;
@group(0) @binding(3) var<storage, read_write> detail: array<f32>;
@group(0) @binding(4) var<storage, read_write> previous: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> registers: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> weighted: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> horizontal: array<vec4f>;

fn outside(q: vec3u) -> bool { return q.x >= p.w || q.y >= p.h; }
fn at(q: vec3u) -> u32 { return q.y*p.w + q.x; }

@compute @workgroup_size(16, 16)
fn unpack(@builtin(global_invocation_id) q: vec3u) {
    let i = at(q) * 4u;
    if q.x >= p.w || i >= p.w * p.h { return; }
    let bytes = unpack4x8unorm(pixels[i / 4u]);
    for (var k = 0u; k < 4u && i+k < p.w*p.h; k++) { pyramid[i+k] = bytes[k]; }
}

@compute @workgroup_size(16, 16)
fn pack(@builtin(global_invocation_id) q: vec3u) {
    let i = at(q)*4u;
    if q.x >= p.w || i >= p.w * p.h { return; }
    var bytes = vec4f(0.0);
    for (var k = 0u; k < 4u && i+k < p.w*p.h; k++) { bytes[k] = pyramid[i+k]; }
    pixels[i / 4u] = pack4x8unorm(bytes);
}

// Only the two pixels on either side of the image may need REFLECT_101.
fn mirror(i: i32, size: u32) -> u32 {
    let last = i32(size)-1;
    return u32(max(0, last - abs(last - abs(i))));
}

@compute @workgroup_size(16, 16)
fn down(@builtin(global_invocation_id) q: vec3u) {
    if q.x*2u >= p.w || q.y*2u >= p.h { return; }
    let k = array<f32,5>(1., 4., 6., 4., 1.);
    var sum = 0.;
    for (var y = 0; y < 5; y++) {
        let row = p.start + mirror(i32(2u*q.y) + y - 2, p.h)*p.w;
        var col = 0.;
        for (var x = 0; x < 5; x++) {
            col += k[x]*pyramid[row + mirror(i32(2u*q.x) + x - 2, p.w)];
        }
        sum += col*k[y];
    }
    pyramid[p.coarse + q.y*((p.w+1u)/2u) + q.x] = sum*(1./256.);
}

// pyrUp uses reflection on the left/top and repeats the last real sample
// on the right/bottom. Odd dimensions then need a half-pixel bilinear resize.
fn expanded_row(x: u32, y: u32) -> f32 {
    let stride = (p.w+1u)/2u;
    let row = p.coarse + y*stride;
    let i = x/2u;
    let a = pyramid[row+i];
    let b = pyramid[row+min(i+1u, stride-1u)];
    if x%2u == 1u { return (a+b)*0.5; }
    let c = pyramid[row+min(u32(abs(i32(i)-1)), stride-1u)];
    return (c + a*6. + b)*0.125;
}

fn expanded(x: u32, y: u32) -> f32 {
    let last = (p.h-1u)/2u;
    let i = y/2u;
    let a = expanded_row(x, i);
    let b = expanded_row(x, min(i+1u,last));
    if y%2u == 1u { return (a+b)*0.5; }
    let c = expanded_row(x, min(u32(abs(i32(i)-1)),last));
    return (c + a*6. + b)*0.125;
}

fn resize_x(x: u32, y: u32) -> f32 {
    let a = expanded(x,y);
    if p.w%2u == 0u { return a; }
    return mix(a, expanded(x+1u,y), (f32(x)+0.5)/f32(p.w));
}

fn up(q: vec3u) -> f32 {
    let a = resize_x(q.x,q.y);
    if p.h%2u == 0u { return a; }
    return mix(a,resize_x(q.x,q.y+1u),(f32(q.y)+0.5)/f32(p.h));
}

@compute @workgroup_size(16, 16)
fn subtract(@builtin(global_invocation_id) q: vec3u) {
    if outside(q) { return; }
    let i = p.start + at(q);
    detail[i] = pyramid[i] - up(q);
}

@compute @workgroup_size(16, 16)
fn phase(@builtin(global_invocation_id) q: vec3u) {
    if outside(q) { return; }
    let i = p.start + at(q);
    let dx = detail[i-min(1u,q.x)] - detail[i+min(1u,p.w-q.x-1u)];
    let dy = detail[i-min(1u,q.y)*p.w] - detail[i+min(1u,p.h-q.y-1u)*p.w];
    let curr = vec3f(detail[i], dx*0.5, dy*0.5);
    let prev = previous[i].xyz;
    previous[i] = vec4f(curr,0.);
    let real = dot(curr,prev);
    let axis = prev.x*curr.yz - curr.x*prev.yz;
    let mag = sqrt(real*real + dot(axis,axis)) + 1e-8;
    var delta = vec2f(0.);
    if any(curr != prev) {
        delta = axis * (acos(clamp(real/mag,-1.,1.)) / (length(axis)+1e-8));
    }
    // Combine phase accumulation and the Butterworth numerator:
    // (1-z^-2)/(1-z^-1) = 1+z^-1. No unbounded phase accumulator.
    let z = registers[i];
    let input = delta * p.b0;
    let filtered = input + z.xy;
    registers[i] = vec4f(input+z.zw-p.a1*filtered,-p.a2*filtered);
    weighted[at(q)] = vec4f(filtered,1.,0.) * sqrt(mag);
}

const GAUSS = array<f32,7>(0.1996756275, 0.1762131228, 0.1211093901,
    0.0648251851, 0.0270231576, 0.0087731348, 0.0022181959);

fn reflect(i: i32, n: u32) -> u32 {
    if i >= 0 && i < i32(n) { return u32(i); }
    let j = u32(max(i,-1-i)) % (n*2u);
    return min(j,n*2u-1u-j);
}

@compute @workgroup_size(16, 16)
fn blur_x(@builtin(global_invocation_id) q: vec3u) {
    if outside(q) { return; }
    let row = q.y*p.w;
    var sum = weighted[at(q)]*GAUSS[0];
    for (var k = 1; k <= 6; k++) {
        let l = row+reflect(i32(q.x)-k,p.w);
        let r = row+reflect(i32(q.x)+k,p.w);
        sum += (weighted[l]+weighted[r])*GAUSS[k];
    }
    horizontal[at(q)] = sum;
}

@compute @workgroup_size(16, 16)
fn blur_y_rotate(@builtin(global_invocation_id) q: vec3u) {
    if outside(q) { return; }
    var sum = horizontal[at(q)]*GAUSS[0];
    for (var k = 1; k <= 6; k++) {
        let t = reflect(i32(q.y)-k,p.h)*p.w+q.x;
        let b = reflect(i32(q.y)+k,p.h)*p.w+q.x;
        sum += (horizontal[t]+horizontal[b])*GAUSS[k];
    }
    let shift = sum.xy * (p.gain/(sum.z+1e-8));
    let angle = length(shift) + 1e-8;
    let i = p.start + at(q);
    let c = previous[i].xyz;
    detail[i] = cos(angle)*c.x - dot(shift,c.yz)*(sin(angle)/angle);
}

@compute @workgroup_size(16, 16)
fn reconstruct(@builtin(global_invocation_id) q: vec3u) {
    if outside(q) { return; }
    let i = p.start + at(q);
    pyramid[i] = up(q) + detail[i];
}
