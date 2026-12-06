//! hfget: fast, resumable downloads from the Hugging Face Hub.
//!
//! Each file is split into fixed-size chunks that N worker threads fetch with HTTP byte-range requests straight
//! from the CDN the Hub redirects to, writing them in place into a preallocated (sparse) file. A small state file
//! next to the download records the finished chunks, so an interrupted run resumes where it stopped. Finished files
//! are checked against the SHA-256 the Hub lists, on a background thread while the next file downloads.
//!
//!   hfget <owner/repo> <path-or-folder>... [--dir D] [--connections N] [--chunk 64M] [--rev main] [--no-verify]
//!
//! A path ending in `/` (or naming a folder) takes every file under it; `*` works as a wildcard.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

const HUB: &str = "https://huggingface.co";

struct Opts {
    repo: String,
    patterns: Vec<String>,
    dir: PathBuf,
    connections: usize,
    chunk: u64,
    rev: String,
    verify: bool,
}

#[derive(Clone)]
struct RepoFile {
    path: String,
    size: u64,
    sha256: Option<String>,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("hfget: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let o = parse_args()?;
    let agent = agent();
    let token = hf_token();
    let all = list_repo(&agent, &o.repo, &o.rev, token.as_deref())?;
    let mut files: Vec<RepoFile> = Vec::new();
    for p in &o.patterns {
        let hit: Vec<&RepoFile> = all.iter().filter(|f| matches(p, &f.path)).collect();
        ensure!(!hit.is_empty(), "nothing in {} matches `{p}`", o.repo);
        for f in hit {
            if !files.iter().any(|g| g.path == f.path) {
                files.push(f.clone());
            }
        }
    }
    let total: u64 = files.iter().map(|f| f.size).sum();
    println!("{} file(s), {} -> {}", files.len(), gib(total), o.dir.display());

    let mut hashers: Vec<std::thread::JoinHandle<Result<()>>> = Vec::new();
    let t0 = Instant::now();
    let mut fetched = 0u64;
    for f in &files {
        let dest = o.dir.join(&f.path);
        if dest.exists() && std::fs::metadata(&dest)?.len() == f.size && !state_path(&dest).exists() {
            println!("  {} already complete, skipped", f.path);
            continue;
        }
        fetched += download(&agent, &o, token.as_deref(), f, &dest)?;
        if o.verify {
            if let Some(want) = f.sha256.clone() {
                let (dest, name) = (dest.clone(), f.path.clone());
                hashers.push(std::thread::spawn(move || verify(&dest, &want, &name)));
            }
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    if fetched > 0 {
        println!("downloaded {} in {:.0} s ({:.0} MB/s)", gib(fetched), secs, fetched as f64 / secs / 1e6);
    }
    if !hashers.is_empty() {
        println!("waiting for SHA-256 checks...");
    }
    let mut bad = 0;
    for h in hashers {
        if let Err(e) = h.join().unwrap() {
            eprintln!("  {e:#}");
            bad += 1;
        }
    }
    ensure!(bad == 0, "{bad} file(s) failed the SHA-256 check (delete them and run again)");
    Ok(())
}

fn parse_args() -> Result<Opts> {
    let mut pos = Vec::new();
    let (mut dir, mut connections, mut chunk, mut rev, mut verify) = (None, 16usize, 64u64 << 20, "main".to_owned(), true);
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = |name: &str| it.next().with_context(|| format!("{name} needs a value"));
        match a.as_str() {
            "--dir" => dir = Some(PathBuf::from(val("--dir")?)),
            "--connections" | "-j" => connections = val("--connections")?.parse().context("--connections: expected a number")?,
            "--chunk" => chunk = parse_size(&val("--chunk")?)?,
            "--rev" => rev = val("--rev")?,
            "--no-verify" => verify = false,
            "-h" | "--help" => {
                println!("{}", USAGE);
                std::process::exit(0);
            }
            s if s.starts_with("--") => bail!("unknown flag {s}\n\n{USAGE}"),
            _ => pos.push(a),
        }
    }
    if pos.len() < 2 {
        bail!("{USAGE}");
    }
    ensure!((1..=64).contains(&connections), "--connections: 1 to 64");
    ensure!(chunk >= 1 << 20, "--chunk: at least 1M");
    let repo = pos.remove(0);
    ensure!(repo.split('/').count() == 2, "expected a repository as owner/name, got `{repo}`");
    let dir = dir.unwrap_or_else(|| default_dir(&repo));
    Ok(Opts { repo, patterns: pos, dir, connections, chunk, rev, verify })
}

const USAGE: &str = "usage: hfget <owner/repo> <path-or-folder>... [--dir D] [--connections N] [--chunk 64M] [--rev main] [--no-verify]\n\
  e.g. hfget unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/ mmproj-BF16.gguf\n\
  default --dir: D:\\.lmstudio\\models\\<owner>\\<name> (or ~/.lmstudio/models/..., else the current folder)\n\
  HF_TOKEN (or the hf CLI's saved token) is sent to huggingface.co only, never to the CDN";

/// LM Studio's model folder layout when one exists, else the current folder.
fn default_dir(repo: &str) -> PathBuf {
    let mut roots = vec![PathBuf::from("D:/.lmstudio/models")];
    if let Some(h) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        roots.push(Path::new(&h).join(".lmstudio").join("models"));
    }
    for r in roots {
        if r.is_dir() {
            return repo.split('/').fold(r, |p, s| p.join(s));
        }
    }
    PathBuf::from(".")
}

fn parse_size(s: &str) -> Result<u64> {
    let s = s.trim().to_ascii_uppercase();
    let (num, mul) = match s.chars().last() {
        Some('K') => (&s[..s.len() - 1], 1u64 << 10),
        Some('M') => (&s[..s.len() - 1], 1 << 20),
        Some('G') => (&s[..s.len() - 1], 1 << 30),
        _ => (&s[..], 1),
    };
    Ok(num.parse::<u64>().with_context(|| format!("bad size `{s}`"))? * mul)
}

/// `UD-IQ4_XS/` and `UD-IQ4_XS` match everything under that folder; `*` matches any run of characters.
fn matches(pat: &str, path: &str) -> bool {
    let p = pat.trim_end_matches('/');
    if path == p || path.starts_with(&format!("{p}/")) {
        return true;
    }
    if !pat.contains('*') {
        return false;
    }
    let parts: Vec<&str> = pat.split('*').collect();
    let mut rest = path;
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            match rest.strip_prefix(part) {
                Some(r) => rest = r,
                None => return false,
            }
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            match rest.find(part) {
                Some(k) => rest = &rest[k + part.len()..],
                None => return false,
            }
        }
    }
    rest.is_empty()
}

fn gib(b: u64) -> String {
    if b >= 1 << 30 { format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64) } else { format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64) }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_body(Some(Duration::from_secs(60)))
        .user_agent("hfget/0.1")
        .build()
        .into()
}

/// HF_TOKEN, else the token file the hf CLI saves at login.
fn hf_token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN") {
        if !t.trim().is_empty() {
            return Some(t.trim().to_owned());
        }
    }
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
        std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(|h| Path::new(&h).join(".cache").join("huggingface"))
    })?;
    std::fs::read_to_string(home.join("token")).ok().map(|t| t.trim().to_owned()).filter(|t| !t.is_empty())
}

fn hub_get(agent: &ureq::Agent, url: &str, token: Option<&str>) -> Result<ureq::http::Response<ureq::Body>> {
    let mut req = agent.get(url);
    if let Some(t) = token {
        req = req.header("Authorization", &format!("Bearer {t}"));
    }
    Ok(req.call().with_context(|| format!("GET {url}"))?)
}

/// Every file in the repository (recursive tree listing, following the API's pagination).
fn list_repo(agent: &ureq::Agent, repo: &str, rev: &str, token: Option<&str>) -> Result<Vec<RepoFile>> {
    let mut url = format!("{HUB}/api/models/{repo}/tree/{rev}?recursive=true&expand=false");
    let mut out = Vec::new();
    loop {
        let (status, next, body) = retry(&format!("listing {repo}"), || {
            let resp = hub_get(agent, &url, token)?;
            let status = resp.status().as_u16();
            let next = resp.headers().get("link").and_then(|v| v.to_str().ok()).and_then(next_link);
            Ok((status, next, resp.into_body().read_to_string()?))
        })?;
        ensure!(status == 200, "listing {repo}: HTTP {status}: {}", body.chars().take(300).collect::<String>());
        let v: serde_json::Value = serde_json::from_str(&body).context("parsing the file list")?;
        for e in v.as_array().context("file list is not an array")? {
            if e["type"] != "file" {
                continue;
            }
            out.push(RepoFile {
                path: e["path"].as_str().unwrap_or_default().to_owned(),
                size: e["lfs"]["size"].as_u64().or_else(|| e["size"].as_u64()).unwrap_or(0),
                sha256: e["lfs"]["oid"].as_str().map(str::to_owned),
            });
        }
        match next {
            Some(n) => url = n,
            None => break,
        }
    }
    Ok(out)
}

/// `<https://...>; rel="next"` from a Link header.
fn next_link(h: &str) -> Option<String> {
    h.split(',').find(|p| p.contains("rel=\"next\"")).and_then(|p| Some(p[p.find('<')? + 1..p.find('>')?].to_owned()))
}

/// Follow the Hub's redirects for a file to the CDN URL the byte ranges are fetched from. The token goes only to
/// huggingface.co, never to the CDN host.
fn resolve(agent: &ureq::Agent, repo: &str, rev: &str, path: &str, token: Option<&str>) -> Result<String> {
    let mut url = format!("{HUB}/{repo}/resolve/{rev}/{}", path.split('/').map(url_escape).collect::<Vec<_>>().join("/"));
    for _ in 0..8 {
        let on_hub = url.starts_with(HUB);
        let resp: ureq::http::Response<ureq::Body> = retry(&format!("resolving {path}"), || {
            let mut req = agent.get(&url).header("Range", "bytes=0-0");
            if let (true, Some(t)) = (on_hub, token) {
                req = req.header("Authorization", &format!("Bearer {t}"));
            }
            Ok(req.call()?)
        })?;
        let status = resp.status().as_u16();
        match status {
            301 | 302 | 303 | 307 | 308 => {
                let loc = resp.headers().get("location").and_then(|v| v.to_str().ok()).context("redirect without Location")?.to_owned();
                url = if loc.starts_with('/') { format!("{HUB}{loc}") } else { loc };
            }
            200 | 206 => return Ok(url),
            401 | 403 => bail!("{path}: HTTP {status} (gated or private repository? set HF_TOKEN)"),
            _ => bail!("{path}: HTTP {status} while resolving"),
        }
    }
    bail!("{path}: too many redirects")
}

/// Run `f` up to 6 times with growing pauses: connections to the Hub fail transiently (TLS handshakes cut off).
fn retry<T>(what: &str, mut f: impl FnMut() -> Result<T>) -> Result<T> {
    let mut attempt = 0;
    loop {
        match f() {
            Ok(v) => return Ok(v),
            Err(e) if attempt < 5 => {
                attempt += 1;
                eprintln!("  {what}: {e:#}; retrying ({attempt}/5)");
                std::thread::sleep(Duration::from_millis(500 << attempt));
            }
            Err(e) => return Err(e.context(what.to_owned())),
        }
    }
}

fn url_escape(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn state_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".hfget");
    PathBuf::from(s)
}

fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// Finished-chunk map, persisted as `size chunk` on one line and a 0/1 string on the next.
struct ChunkState {
    path: PathBuf,
    size: u64,
    chunk: u64,
    done: Vec<bool>,
}

impl ChunkState {
    fn load_or_new(path: PathBuf, size: u64, chunk: u64) -> Self {
        let n = size.div_ceil(chunk).max(1) as usize;
        if let Ok(s) = std::fs::read_to_string(&path) {
            let mut lines = s.lines();
            let head: Vec<u64> = lines.next().unwrap_or("").split_whitespace().filter_map(|x| x.parse().ok()).collect();
            let bits = lines.next().unwrap_or("");
            if head == [size, chunk] && bits.len() == n {
                return Self { path, size, chunk, done: bits.chars().map(|c| c == '1').collect() };
            }
        }
        Self { path, size, chunk, done: vec![false; n] }
    }

    fn save(&self) -> Result<()> {
        let bits: String = self.done.iter().map(|&d| if d { '1' } else { '0' }).collect();
        let tmp = self.path.with_extension("hfget.tmp");
        std::fs::write(&tmp, format!("{} {}\n{bits}\n", self.size, self.chunk))?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}

/// Download one file; returns the bytes fetched in this run.
fn download(agent: &ureq::Agent, o: &Opts, token: Option<&str>, f: &RepoFile, dest: &Path) -> Result<u64> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = part_path(dest);
    let mut state = ChunkState::load_or_new(state_path(dest), f.size, o.chunk);
    if !part.exists() {
        state.done.iter_mut().for_each(|d| *d = false);
    }
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&part)?;
    set_sparse(&file);
    file.set_len(f.size)?;
    let todo: Vec<usize> = (0..state.done.len()).filter(|&i| !state.done[i]).collect();
    let already = (state.done.len() - todo.len()) as u64 * o.chunk;
    if already > 0 {
        println!("  {}: resuming, {} of {} already there", f.path, gib(already.min(f.size)), gib(f.size));
    }
    let url = RwLock::new(resolve(agent, &o.repo, &o.rev, &f.path, token)?);
    let next = AtomicUsize::new(0);
    let got = AtomicU64::new(0);
    let failed = AtomicBool::new(false);
    let state = Mutex::new(state);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let to_fetch: u64 = todo.iter().map(|&i| chunk_len(i, o.chunk, f.size)).sum();
    let start = Instant::now();
    let done_flag = AtomicBool::new(false);

    std::thread::scope(|s| {
        // progress line
        s.spawn(|| {
            let mut last = (Instant::now(), 0u64);
            let mut rate = 0f64;
            while !done_flag.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                let g = got.load(Ordering::Relaxed);
                let dt = last.0.elapsed().as_secs_f64();
                let inst = (g - last.1) as f64 / dt;
                rate = if rate == 0.0 { inst } else { 0.8 * rate + 0.2 * inst };
                last = (Instant::now(), g);
                let eta = if rate > 0.0 { (to_fetch - g.min(to_fetch)) as f64 / rate } else { 0.0 };
                print!(
                    "\r  {}: {:5.1}%  {:>10} / {:<10} {:6.1} MB/s  ETA {:>4.0} s   ",
                    short(&f.path),
                    (already.min(f.size) + g) as f64 * 100.0 / f.size.max(1) as f64,
                    gib(already.min(f.size) + g),
                    gib(f.size),
                    rate / 1e6,
                    eta
                );
                let _ = std::io::stdout().flush();
            }
        });
        let workers: Vec<_> = (0..o.connections.min(todo.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut buf = vec![0u8; 1 << 20];
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            return;
                        }
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&ci) = todo.get(k) else { return };
                        let off = ci as u64 * o.chunk;
                        let len = chunk_len(ci, o.chunk, f.size);
                        let r = fetch_chunk(agent, o, token, f, &url, &file, off, len, &got, &mut buf);
                        match r {
                            Ok(()) => {
                                let mut st = state.lock().unwrap();
                                st.done[ci] = true;
                                if let Err(e) = st.save() {
                                    *first_err.lock().unwrap() = Some(e);
                                    failed.store(true, Ordering::Relaxed);
                                }
                            }
                            Err(e) => {
                                first_err.lock().unwrap().get_or_insert(e);
                                failed.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                })
            })
            .collect();
        for w in workers {
            let _ = w.join();
        }
        done_flag.store(true, Ordering::Relaxed);
    });
    println!();
    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e.context(format!("{}: stopped; run the same command again to resume", f.path)));
    }
    file.sync_all()?;
    drop(file);
    std::fs::rename(&part, dest)?;
    let _ = std::fs::remove_file(state_path(dest));
    let secs = start.elapsed().as_secs_f64();
    println!("  {} done: {} in {:.0} s ({:.0} MB/s)", f.path, gib(to_fetch), secs, to_fetch as f64 / secs.max(1e-3) / 1e6);
    Ok(to_fetch)
}

fn chunk_len(i: usize, chunk: u64, size: u64) -> u64 {
    (size - (i as u64 * chunk).min(size)).min(chunk)
}

fn short(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

/// Fetch bytes [off, off+len) into the file, retrying with backoff and picking up where a broken connection left
/// off. An expired CDN signature (401/403/410) re-resolves the URL once for everyone.
#[allow(clippy::too_many_arguments)]
fn fetch_chunk(
    agent: &ureq::Agent, o: &Opts, token: Option<&str>, f: &RepoFile, url: &RwLock<String>, file: &File, off: u64, len: u64,
    got: &AtomicU64, buf: &mut [u8],
) -> Result<()> {
    let mut written = 0u64;
    let mut attempt = 0u32;
    while written < len {
        let u = url.read().unwrap().clone();
        let range = format!("bytes={}-{}", off + written, off + len - 1);
        let res: Result<()> = (|| {
            let resp = agent.get(&u).header("Range", &range).header("Accept-Encoding", "identity").call()?;
            match resp.status().as_u16() {
                206 => {}
                200 if off + written == 0 && len == f.size => {}
                401 | 403 | 410 => {
                    let mut w = url.write().unwrap();
                    if *w == u {
                        *w = resolve(agent, &o.repo, &o.rev, &f.path, token)?;
                    }
                    bail!("CDN URL expired, re-resolved");
                }
                s => bail!("HTTP {s} for {range}"),
            }
            let mut rd = resp.into_body().into_reader();
            while written < len {
                let want = buf.len().min((len - written) as usize);
                let n = rd.read(&mut buf[..want])?;
                if n == 0 {
                    bail!("connection closed early");
                }
                write_at(file, &buf[..n], off + written)?;
                written += n as u64;
                got.fetch_add(n as u64, Ordering::Relaxed);
            }
            Ok(())
        })();
        if let Err(e) = res {
            attempt += 1;
            if attempt > 8 {
                return Err(e.context(format!("{} bytes {off}+{len}", f.path)));
            }
            std::thread::sleep(Duration::from_millis(250 * (1 << attempt.min(5))));
        } else {
            attempt = 0;
        }
    }
    Ok(())
}

#[cfg(windows)]
fn write_at(file: &File, mut data: &[u8], mut off: u64) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        let n = file.seek_write(data, off)?;
        ensure!(n > 0, "write returned 0");
        data = &data[n..];
        off += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn write_at(file: &File, data: &[u8], off: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    Ok(file.write_all_at(data, off)?)
}

/// Mark the file sparse on NTFS: otherwise a write far past the end of the written data makes NTFS zero-fill the
/// gap first, which stalls every worker on a hard disk.
#[cfg(windows)]
fn set_sparse(file: &File) {
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            h: *mut std::ffi::c_void, code: u32, inb: *const std::ffi::c_void, insz: u32, outb: *mut std::ffi::c_void, outsz: u32,
            ret: *mut u32, ov: *mut std::ffi::c_void,
        ) -> i32;
    }
    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    let mut ret = 0u32;
    unsafe {
        DeviceIoControl(file.as_raw_handle(), FSCTL_SET_SPARSE, std::ptr::null(), 0, std::ptr::null_mut(), 0, &mut ret, std::ptr::null_mut());
    }
}

#[cfg(not(windows))]
fn set_sparse(_file: &File) {}

fn verify(path: &Path, want: &str, name: &str) -> Result<()> {
    let t = Instant::now();
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    ensure!(got.eq_ignore_ascii_case(want), "{name}: SHA-256 mismatch (got {got}, expected {want})");
    println!("  {name}: SHA-256 OK ({:.0} s)", t.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        assert!(matches("UD-IQ4_XS/", "UD-IQ4_XS/a-00001-of-00002.gguf"));
        assert!(matches("UD-IQ4_XS", "UD-IQ4_XS/a.gguf"));
        assert!(!matches("UD-IQ4_XS", "UD-IQ4_XS_more/a.gguf"));
        assert!(matches("mmproj-BF16.gguf", "mmproj-BF16.gguf"));
        assert!(matches("*IQ4_XS*", "UD-IQ4_XS/a.gguf"));
        assert!(matches("mmproj-*.gguf", "mmproj-F16.gguf"));
        assert!(!matches("mmproj-*.gguf", "mmproj-F16.ggufx"));
    }

    #[test]
    fn sizes_and_links() {
        assert_eq!(parse_size("64M").unwrap(), 64 << 20);
        assert_eq!(chunk_len(2, 10, 25), 5);
        assert_eq!(next_link("<https://x/a?cursor=1>; rel=\"next\"").as_deref(), Some("https://x/a?cursor=1"));
    }
}
