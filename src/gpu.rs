use crate::Settings;
use anyhow::{Context, Result, ensure};
use futures_executor::block_on;
use std::sync::mpsc;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

struct Level {
    group: wgpu::BindGroup,
    w: u32,
    h: u32,
}

struct Channel {
    pixels: wgpu::Buffer,
    levels: Vec<Level>,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    channels: Vec<Channel>,
    stages: [wgpu::ComputePipeline; 8],
    readback: wgpu::Buffer,
    pixel_count: usize,
    stride: usize,
}

impl Gpu {
    pub fn new(width: usize, height: usize, planes: usize, settings: Settings) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no Vulkan adapter")?;
        let info = adapter.get_info();
        ensure!(
            info.device_type != wgpu::DeviceType::Cpu,
            "only a software Vulkan adapter was found"
        );
        let (mut w, mut h) = (width as u32, height as u32);
        let mut dims = Vec::new();
        let mut offset = 0u32;
        for _ in 0..settings.levels {
            dims.push((w, h, offset));
            offset += w * h;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        let count = width * height;
        let stride = count.next_multiple_of(4);
        let history_bytes = u64::from(offset) * 16;
        let limits = adapter.limits();
        ensure!(
            history_bytes <= u64::from(limits.max_storage_buffer_binding_size)
                && history_bytes <= limits.max_buffer_size,
            "video exceeds this adapter's storage buffer limit"
        );
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                max_buffer_size: limits.max_buffer_size,
                ..Default::default()
            },
            ..Default::default()
        }))?;
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::include_wgsl!("riesz.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &(0..8)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage { read_only: false }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let stages = [
            "unpack",
            "down",
            "subtract",
            "phase",
            "blur_x",
            "blur_y_rotate",
            "reconstruct",
            "pack",
        ]
        .map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let readback = buffer((stride * planes) as u64, Usage::MAP_READ | Usage::COPY_DST);
        // Channels run in order, so only their temporal histories and I/O must be independent.
        let pyramid = buffer(u64::from(offset + w * h) * 4, Usage::STORAGE);
        let detail = buffer(u64::from(offset) * 4, Usage::STORAGE);
        let weighted = buffer(count as u64 * 16, Usage::STORAGE);
        let horizontal = buffer(count as u64 * 16, Usage::STORAGE);
        let mut channels = Vec::new();
        for _ in 0..planes {
            let pixels = buffer(
                stride as u64,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            );
            let previous = buffer(history_bytes, Usage::STORAGE);
            let registers = buffer(history_bytes, Usage::STORAGE);
            let f = settings.filter;
            let levels = dims
                .iter()
                .map(|&(w, h, start)| {
                    let params = [
                        w,
                        h,
                        start,
                        start + w * h,
                        f.b0.to_bits(),
                        f.a1.to_bits(),
                        f.a2.to_bits(),
                        settings.gain.to_bits(),
                    ];
                    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: bytemuck::cast_slice(&params),
                        usage: Usage::UNIFORM,
                    });
                    let bindings = [
                        &uniform,
                        &pixels,
                        &pyramid,
                        &detail,
                        &previous,
                        &registers,
                        &weighted,
                        &horizontal,
                    ];
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &layout,
                        entries: &bindings
                            .iter()
                            .enumerate()
                            .map(|(i, b)| wgpu::BindGroupEntry {
                                binding: i as u32,
                                resource: b.as_entire_binding(),
                            })
                            .collect::<Vec<_>>(),
                    });
                    Level { group, w, h }
                })
                .collect();
            channels.push(Channel { pixels, levels });
        }
        let validation = block_on(device.pop_error_scope());
        let allocation = block_on(device.pop_error_scope());
        if let Some(err) = validation.or(allocation) {
            anyhow::bail!("{err}");
        }
        eprintln!("Vulkan GPU  {}", info.name);
        Ok(Self {
            device,
            queue,
            channels,
            stages,
            readback,
            pixel_count: count,
            stride,
        })
    }

    pub fn process(&self, input: &[u8], output: &mut [u8]) -> Result<()> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let [
            unpack,
            down,
            subtract,
            phase,
            blur_x,
            rotate,
            reconstruct,
            pack,
        ] = &self.stages;
        for (c, channel) in self.channels.iter().enumerate() {
            let bytes = &input[c * self.pixel_count..(c + 1) * self.pixel_count];
            if self.stride == self.pixel_count {
                self.queue.write_buffer(&channel.pixels, 0, bytes);
            } else {
                let mut padded = self
                    .queue
                    .write_buffer_with(
                        &channel.pixels,
                        0,
                        wgpu::BufferSize::new(self.stride as u64).unwrap(),
                    )
                    .context("GPU upload allocation failed")?;
                padded[..bytes.len()].copy_from_slice(bytes);
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let mut dispatch =
                    |level: &Level, stage: &wgpu::ComputePipeline, sx: u32, sy: u32| {
                        pass.set_pipeline(stage);
                        pass.set_bind_group(0, &level.group, &[]);
                        pass.dispatch_workgroups(
                            level.w.div_ceil(16 * sx),
                            level.h.div_ceil(16 * sy),
                            1,
                        );
                    };
                let base = &channel.levels[0];
                dispatch(base, unpack, 1, 4);
                for level in &channel.levels {
                    dispatch(level, down, 2, 2);
                    for stage in [subtract, phase, blur_x, rotate] {
                        dispatch(level, stage, 1, 1);
                    }
                }
                for level in channel.levels.iter().rev() {
                    dispatch(level, reconstruct, 1, 1);
                }
                dispatch(base, pack, 1, 4);
            }
            encoder.copy_buffer_to_buffer(
                &channel.pixels,
                0,
                &self.readback,
                (c * self.stride) as u64,
                self.stride as u64,
            );
        }
        self.queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        {
            let data = slice.get_mapped_range();
            for (dst, src) in output
                .chunks_exact_mut(self.pixel_count)
                .zip(data.chunks_exact(self.stride))
            {
                dst.copy_from_slice(&src[..self.pixel_count]);
            }
        }
        self.readback.unmap();
        Ok(())
    }
}

#[test]
#[ignore = "requires a hardware Vulkan adapter"]
fn gpu_matches_cpu_on_independent_color_planes() -> Result<()> {
    let cfg = Settings {
        levels: 4,
        gain: 20.0,
        filter: crate::Filter::new(30.0, 0.4, 3.0),
    };
    // Non-aligned plane sizes exercise the last partial packed word. Keep one
    // channel stationary to detect state leaking from a different channel.
    let (w, h) = (127, 73);
    let n = w * h;
    let gpu = Gpu::new(w, h, 3, cfg)?;
    let mut cpu = (0..3)
        .map(|_| crate::phase::Phase::new(w, h, cfg))
        .collect::<Vec<_>>();
    let mut actual = vec![0; n * 3];
    let mut expected = vec![0; n * 3];
    for t in 0..15 {
        let frame = (0..n * 3)
            .map(|i| {
                let (x, y, c) = (i % w, i % n / w, i / n);
                ((x * 31 + y * 17 + x * y % 73 + c * t * 7) % 197 + 16) as u8
            })
            .collect::<Vec<_>>();
        for ((channel, src), dst) in cpu
            .iter_mut()
            .zip(frame.chunks(n))
            .zip(expected.chunks_mut(n))
        {
            channel.process(src, dst);
        }
        gpu.process(&frame, &mut actual)?;
        assert_eq!(&actual[..n], &frame[..n]);
        if t == 0 {
            assert_eq!(actual, frame);
        }
        let error = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| a.abs_diff(*b) as usize)
            .sum::<usize>();
        assert!(
            error < 2 * n,
            "GPU drift on frame {t}: {error} total byte error"
        );
    }
    Ok(())
}
