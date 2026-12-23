use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=GLIMMER_CUDA_ARCH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let cuda_arch = env::var("GLIMMER_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());

    let cuda_root = env::var("CUDA_PATH").unwrap_or_else(|_| {
        if is_windows {
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1".to_string()
        } else {
            "/usr/local/cuda".to_string()
        }
    });

    let nvcc = PathBuf::from(&cuda_root)
        .join("bin")
        .join(if is_windows { "nvcc.exe" } else { "nvcc" });
    let cuda_lib = if is_windows {
        PathBuf::from(&cuda_root).join("lib").join("x64")
    } else {
        let lib64 = PathBuf::from(&cuda_root).join("lib64");
        if lib64.exists() { lib64 } else { PathBuf::from(&cuda_root).join("lib") }
    };

    let cu_files = [
        "cuda/glimmer_kernels.cu",
        "cuda/glimmer_gemm.cu",
        "cuda/glimmer_attn.cu",
        "cuda/glimmer_dflash.cu",
        "cuda/glimmer_vision.cu",
        "cuda/glimmer_w8a8.cu",
    ];

    let mut objs = Vec::new();
    for cu in &cu_files {
        if !PathBuf::from(cu).exists() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", cu);
        let stem = PathBuf::from(cu)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        let obj = out_dir.join(format!("{}.{}", stem, if is_windows { "obj" } else { "o" }));
        let mut cmd = Command::new(&nvcc);
        cmd.args([
            "-c",
            cu,
            "-o",
            obj.to_str().unwrap(),
            &format!("-arch={}", cuda_arch),
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Icuda",
            "--expt-relaxed-constexpr",
            "-Xptxas",
            "-v",
        ]);
        if is_windows {
            cmd.args(["-Xcompiler", "/O2 /MD /EHsc /W3"]);
        } else {
            cmd.args(["-Xcompiler", "-O3 -fPIC -Wall"]);
        }
        let status = cmd.status().expect("failed to invoke nvcc (ensure CUDA Toolkit is installed and CUDA_PATH is set)");
        if !status.success() {
            panic!("nvcc failed on {}", cu);
        }
        objs.push(obj);
    }

    if !objs.is_empty() {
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
    }

    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cuda");
    if !is_windows {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
