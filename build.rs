use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::UNIX_EPOCH;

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
    // `--register-usage-level=6`. `iq_qe_*` units (e.g.
    // `cuda/iq/iq_qe_iq3.cu`) instantiate templated __global__ kernels
    // explicitly and need the same --register-usage-level=6 /
    // -static-global-template-stub=false treatment (the IQ3_S 128x128
    // kernel otherwise spills to STACK).
    let path = cu.to_string_lossy().to_ascii_lowercase();
    path.contains("gemm") || path.contains("attn") || path.contains("iq_qe_")
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= b as u64;
        *hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
}

fn file_sig(path: &Path) -> (u64, u128) {
    let Ok(meta) = fs::metadata(path) else {
        return (0, 0);
    };
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (len, mtime)
}

fn parse_local_includes(path: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("#include") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(after_quote) = rest.strip_prefix('"') else {
            continue;
        };
        if let Some(end) = after_quote.find('"') {
            out.push(after_quote[..end].to_string());
        }
    }
    out
}

fn collect_transitive_includes(
    root: &Path,
    include_dirs: &[PathBuf],
    inc_cache: &mut HashMap<PathBuf, Vec<String>>,
) -> Vec<PathBuf> {
    let mut visited = HashSet::new();
    let mut stack = vec![root.to_path_buf()];
    visited.insert(root.to_path_buf());
    while let Some(cur) = stack.pop() {
        let incs = inc_cache
            .entry(cur.clone())
            .or_insert_with(|| parse_local_includes(&cur))
            .clone();
        let parent = cur.parent().map(Path::to_path_buf);
        for inc in incs {
            let mut found = None;
            if let Some(ref p) = parent {
                let cand = p.join(&inc);
                if cand.is_file() {
                    found = Some(cand);
                }
            }
            if found.is_none() {
                for dir in include_dirs {
                    let cand = dir.join(&inc);
                    if cand.is_file() {
                        found = Some(cand);
                        break;
                    }
                }
            }
            if let Some(path) = found {
                let norm = fs::canonicalize(&path).unwrap_or(path);
                if visited.insert(norm.clone()) {
                    stack.push(norm);
                }
            }
        }
    }
    let mut deps: Vec<PathBuf> = visited.into_iter().collect();
    deps.sort();
    deps
}

fn cu_flags_tag(cu: &Path, cuda_arch: &str, is_windows: bool, nvcc: &Path) -> String {
    let gemm_attn = is_gemm_or_attn(cu);
    let rul = if gemm_attn {
        if cu.to_string_lossy().to_ascii_lowercase().contains("fast12") {
            "5"
        } else {
            "6"
        }
    } else {
        "none"
    };
    format!(
        "v1|arch={cuda_arch}|win={is_windows}|ga={gemm_attn}|rul={rul}|nvcc={}",
        nvcc.display()
    )
}

fn compute_cu_stamp(
    cu: &Path,
    deps: &[PathBuf],
    cuda_arch: &str,
    is_windows: bool,
    nvcc: &Path,
    build_rs_sig: (u64, u128),
) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let tag = cu_flags_tag(cu, cuda_arch, is_windows, nvcc);
    fnv1a_update(&mut h, tag.as_bytes());
    fnv1a_update(&mut h, &build_rs_sig.0.to_le_bytes());
    fnv1a_update(&mut h, &build_rs_sig.1.to_le_bytes());
    for d in deps {
        fnv1a_update(&mut h, d.to_string_lossy().as_bytes());
        fnv1a_update(&mut h, b"\0");
        let (len, mtime) = file_sig(d);
        fnv1a_update(&mut h, &len.to_le_bytes());
        fnv1a_update(&mut h, &mtime.to_le_bytes());
    }
    format!("{h:016x}")
}

fn nvcc_job_count(n_tasks: usize) -> usize {
    if n_tasks == 0 {
        return 0;
    }
    let from_env = env::var("GLIMMER_NVCC_JOBS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1);
    let default_jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(4, 12);
    from_env.unwrap_or(default_jobs).min(n_tasks)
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

    let build_rs_sig = file_sig(Path::new("build.rs"));
    let mut inc_cache: HashMap<PathBuf, Vec<String>> = HashMap::new();
    let mut stale: Vec<(usize, PathBuf, PathBuf, PathBuf, String)> = Vec::new();
    for (idx, (cu, obj)) in cu_files.iter().zip(objs.iter()).enumerate() {
        let cu_norm = fs::canonicalize(cu).unwrap_or_else(|_| cu.clone());
        let deps = collect_transitive_includes(&cu_norm, &include_dirs, &mut inc_cache);
        let stamp = compute_cu_stamp(cu, &deps, &cuda_arch, is_windows, &nvcc, build_rs_sig);
        let stamp_path = PathBuf::from(format!("{}.stamp", obj.display()));
        let up_to_date = obj.is_file()
            && fs::read_to_string(&stamp_path)
                .map(|s| s.trim() == stamp)
                .unwrap_or(false);
        if !up_to_date {
            stale.push((idx, cu.clone(), obj.clone(), stamp_path, stamp));
        }
    }
    let skipped = cu_files.len() - stale.len();
    if skipped > 0 {
        println!(
            "cargo:warning=CUDA incremental build: {} up-to-date, {} compiling",
            skipped,
            stale.len()
        );
    }

    // Dynamic work-stealing pool over stale translation units (default 4..=12
    // workers from available_parallelism, override via GLIMMER_NVCC_JOBS).
    // Results are stored by original index so failure reporting is deterministic.
    let mut results: Vec<Result<(), String>> = (0..stale.len()).map(|_| Ok(())).collect();
    if !stale.is_empty() {
        let jobs = nvcc_job_count(stale.len());
        let next = AtomicUsize::new(0);
        let stale_ref = &stale;
        let out_slots: Vec<std::sync::Mutex<Option<Result<(), String>>>> =
            (0..stale.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(jobs);
            for _ in 0..jobs {
                let nvcc = &nvcc;
                let cuda_arch = &cuda_arch;
                let include_dirs = &include_dirs;
                let next = &next;
                let out_slots = &out_slots;
                handles.push(scope.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= stale_ref.len() {
                            break;
                        }
                        let (_, ref cu, ref obj, ref stamp_path, ref stamp) = stale_ref[i];
                        let res = compile_one(nvcc, cu, obj, cuda_arch, is_windows, include_dirs);
                        if res.is_ok() {
                            let _ = fs::write(stamp_path, stamp);
                        }
                        *out_slots[i].lock().unwrap() = Some(res);
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        for (i, slot) in out_slots.into_iter().enumerate() {
            results[i] = slot
                .into_inner()
                .unwrap_or(None)
                .unwrap_or_else(|| Err("nvcc worker thread exited without result".to_string()));
        }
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
