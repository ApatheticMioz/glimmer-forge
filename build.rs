use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn parse_cuda_version_dir(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix('v')?;
    let mut parts = rest.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn detect_cuda_root(is_windows: bool) -> PathBuf {
    if let Ok(path) = env::var("CUDA_PATH") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(path) = env::var("CUDA_HOME") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if is_windows {
        let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = fs::read_dir(&base) {
            let mut candidates: Vec<((u32, u32), PathBuf)> = entries
                .flatten()
                .filter_map(|entry| {
                    let path = entry.path();
                    let name = entry.file_name();
                    let ver = parse_cuda_version_dir(name.to_str()?)?;
                    if path.join("bin").join("nvcc.exe").is_file() {
                        Some((ver, path))
                    } else {
                        None
                    }
                })
                .collect();
            candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
            if let Some((_, best)) = candidates.into_iter().next() {
                return best;
            }
        }
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")
    } else {
        PathBuf::from("/usr/local/cuda")
    }
}

/// Recursively collect files under `root` with the given extension,
/// sorted deterministically (lexicographic by path).
fn discover_files(root: &Path, extension: &str) -> Vec<PathBuf> {
    if !root.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", dir.display(), e))
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some(extension) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Recursively collect every directory under `root` (including `root`),
/// sorted deterministically.
fn discover_dirs(root: &Path) -> Vec<PathBuf> {
    if !root.is_dir() {
        return Vec::new();
    }
    let mut out = vec![root.to_path_buf()];
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", dir.display(), e))
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                out.push(path.clone());
                stack.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Unique, deterministic object name for a `.cu` file: its path relative
/// to `cuda/` with separators folded to `_` and the extension dropped.
/// E.g. `cuda/iq/foo.cu` -> `iq_foo.obj`, `cuda/glimmer_gemm.cu` ->
/// `glimmer_gemm.obj`. Guards against stem collisions between subdirs.
fn object_name(cu: &Path, is_windows: bool) -> String {
    let rel = cu.strip_prefix("cuda").unwrap_or(cu);
    let mut parts: Vec<String> = rel
        .parent()
        .map(|parent| {
            parent
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let stem = rel
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    parts.push(stem);
    format!(
        "{}.{}",
        parts.join("_"),
        if is_windows { "obj" } else { "o" }
    )
}

fn is_gemm_or_attn(cu: &Path) -> bool {
    // Match on the full path (not just the file name) so units under
    // `cuda/attn/` (e.g. `cuda/attn/decode_gqa16.cu`) also get
    // `--register-usage-level=6`.
    let path = cu.to_string_lossy().to_ascii_lowercase();
    path.contains("gemm") || path.contains("attn")
}

/// Compile one `.cu` translation unit with `nvcc`. Inherits stdout/stderr
/// so `-Xptxas -v` diagnostics stay visible. Returns a descriptive error
/// instead of panicking so the caller can report all failed units.
fn compile_one(
    nvcc: &Path,
    cu: &Path,
    obj: &Path,
    cuda_arch: &str,
    is_windows: bool,
    include_dirs: &[PathBuf],
) -> Result<(), String> {
    let mut cmd = Command::new(nvcc);
    cmd.args([
        "-c",
        &cu.display().to_string(),
        "-o",
        &obj.display().to_string(),
        &format!("-arch={}", cuda_arch),
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-Xptxas",
        "-v",
    ]);
    for dir in include_dirs {
        cmd.arg("-I").arg(dir.display().to_string());
    }
    if is_gemm_or_attn(cu) {
        // decode_global_i8_fast12 hits 0 spills at --register-usage-level=5 (16 B spill at 6).
        let is_fast12 = cu.to_string_lossy().to_ascii_lowercase().contains("fast12");
        cmd.args(["-Xptxas", if is_fast12 { "--register-usage-level=5" } else { "--register-usage-level=6" }]);
    }
    // gemm/*.cu and attn/*.cu instantiate templated __global__ kernels
    // explicitly (the defining unit only, dispatch.cu sees declarations in
    // common.cuh); without this the host stubs get internal linkage and
    // dispatch fails to link. Other units keep the nvcc default.
    if is_gemm_or_attn(cu) {
        cmd.arg("-static-global-template-stub=false");
    }
    if is_windows {
        cmd.args(["-Xcompiler", "/O2 /MD /EHsc /W3"]);
    } else {
        cmd.args(["-Xcompiler", "-O3 -fPIC -Wall"]);
    }
    let status = cmd.status().map_err(|e| {
        format!(
            "failed to invoke nvcc on {} (ensure CUDA Toolkit is installed and CUDA_PATH is set): {}",
            cu.display(),
            e
        )
    })?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "nvcc failed on {} (exit status {})",
            cu.display(),
            status
        ))
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=GLIMMER_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=GLIMMER_CHECK_ONLY");

    // Recursive discovery first, so every .cu/.cuh gets a rerun directive
    // even in GLIMMER_CHECK_ONLY mode. Directory directives cover files
    // added/removed after the last run (a new .cu is absent from the
    // previous run's file directives and would otherwise never rerun).
    let cuda_dir = Path::new("cuda");
    let cu_files = discover_files(cuda_dir, "cu");
    let header_files = discover_files(cuda_dir, "cuh");
    for file in cu_files.iter().chain(header_files.iter()) {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    for dir in discover_dirs(cuda_dir) {
        println!("cargo:rerun-if-changed={}", dir.display());
    }

    if env::var("GLIMMER_CHECK_ONLY").as_deref() == Ok("1") {
        return;
    }

    if cu_files.is_empty() {
        panic!("no .cu files discovered under cuda/ (recursive search)");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set by cargo"));
    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let cuda_arch = env::var("GLIMMER_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());

    let cuda_root = detect_cuda_root(is_windows);

    let nvcc = cuda_root
        .join("bin")
        .join(if is_windows { "nvcc.exe" } else { "nvcc" });
    let cuda_lib = if is_windows {
        cuda_root.join("lib").join("x64")
    } else {
        let lib64 = cuda_root.join("lib64");
        if lib64.exists() { lib64 } else { cuda_root.join("lib") }
    };

    let include_dirs = discover_dirs(cuda_dir);

    let mut objs = Vec::with_capacity(cu_files.len());
    let mut seen_names = HashSet::new();
    for cu in &cu_files {
        let name = object_name(cu, is_windows);
        if !seen_names.insert(name.clone()) {
            panic!("duplicate object name {} for {}", name, cu.display());
        }
        objs.push(out_dir.join(name));
    }

    // Compile translation units in parallel batches of 4 nvcc invocations;
    // collect results in discovery (sorted) order so failures are reported
    // deterministically. Bounding concurrency keeps concurrent nvcc/cl/ptxas
    // processes within host process quotas as the .cu count grows.
    let mut results: Vec<Result<(), String>> = Vec::with_capacity(cu_files.len());
    for chunk in cu_files.chunks(4).zip(objs.chunks(4)) {
        let batch: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk.0.len());
            for (cu, obj) in chunk.0.iter().zip(chunk.1.iter()) {
                let nvcc = nvcc.clone();
                let cu = cu.clone();
                let obj = obj.clone();
                let cuda_arch = cuda_arch.clone();
                let include_dirs = include_dirs.clone();
                handles.push(scope.spawn(move || {
                    compile_one(&nvcc, &cu, &obj, &cuda_arch, is_windows, &include_dirs)
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or_else(|_| {
                    Err("nvcc worker thread panicked".to_string())
                }))
                .collect()
        });
        results.extend(batch);
    }
    let failures: Vec<String> = results
        .into_iter()
        .filter_map(Result::err)
        .collect();
    if !failures.is_empty() {
        panic!(
            "nvcc failed on {} file(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    if is_windows {
        let lib_path = out_dir.join("glimmer_cuda.lib");
        let mut lib_cmd = Command::new("lib.exe");
        lib_cmd.arg("/NOLOGO");
        lib_cmd.arg(format!("/OUT:{}", lib_path.display()));
        for obj in &objs {
            lib_cmd.arg(obj);
        }
        let status = lib_cmd
            .status()
            .expect("failed to invoke lib.exe (run inside VS Build Tools x64 Dev Shell / vcvars64.bat)");
        if !status.success() {
            panic!("lib.exe failed");
        }
    } else {
        let lib_path = out_dir.join("libglimmer_cuda.a");
        let mut ar_cmd = Command::new("ar");
        ar_cmd.arg("rcs").arg(&lib_path);
        for obj in &objs {
            ar_cmd.arg(obj);
        }
        let status = ar_cmd.status().expect("failed to invoke ar");
        if !status.success() {
            panic!("ar failed");
        }
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=glimmer_cuda");

    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    if !is_windows {
        // On Linux/WSL (e.g. cuda-toolkit-13-1), libcuda.so lives in stubs/ (SONAME libcuda.so.1)
        for rel in [
            "lib64/stubs",
            "lib/stubs",
            "targets/x86_64-linux/lib/stubs",
            "targets/x86_64-linux/lib",
        ] {
            let p = PathBuf::from(&cuda_root).join(rel);
            if p.exists() {
                println!("cargo:rustc-link-search=native={}", p.display());
            }
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cuda");
    if !is_windows {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
