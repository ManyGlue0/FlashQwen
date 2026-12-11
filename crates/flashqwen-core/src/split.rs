//! A model stored as several GGUF files: Unsloth ships Qwen4 as `<name>-00001-of-00002.gguf` (weights and all
//! metadata) plus `-00002-of-00002.gguf` (the n-gram embedding, "engram"). Opening any shard opens them all and
//! presents one tensor directory; metadata comes from the first shard.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::gguf::{Gguf, TensorInfo, Value};

pub struct Model {
    /// shards in order; shards[0] holds the metadata
    pub shards: Vec<Gguf>,
    pub paths: Vec<PathBuf>,
    /// tensor name -> (shard, index in that shard's tensor list)
    index: HashMap<String, (usize, usize)>,
}

/// `<stem>-NNNNN-of-MMMMM.gguf` -> (stem, NNNNN, MMMMM)
fn split_name(path: &Path) -> Option<(String, usize, usize)> {
    let name = path.file_name()?.to_str()?;
    let base = name.strip_suffix(".gguf")?;
    let (rest, total) = base.rsplit_once("-of-")?;
    let (stem, no) = rest.rsplit_once('-')?;
    if no.len() != 5 || total.len() != 5 {
        return None;
    }
    Some((stem.to_owned(), no.parse().ok()?, total.parse().ok()?))
}

impl Model {
    /// Open a single GGUF, or every shard of a split model given any one of them.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let paths: Vec<PathBuf> = match split_name(path) {
            Some((stem, _, total)) => {
                let dir = path.parent().unwrap_or(Path::new("."));
                (1..=total).map(|i| dir.join(format!("{stem}-{i:05}-of-{total:05}.gguf"))).collect()
            }
            None => vec![path.to_path_buf()],
        };
        for p in &paths {
            ensure!(p.is_file(), "missing model shard {} (a split model needs every part in the same folder)", p.display());
        }
        let shards = paths.iter().map(Gguf::open).collect::<Result<Vec<_>>>()?;
        if let Some(n) = shards[0].get("split.count").and_then(Value::as_u64) {
            ensure!(n as usize == shards.len(), "{} says the model has {n} parts, found {}", paths[0].display(), shards.len());
        }
        let mut index = HashMap::new();
        for (s, g) in shards.iter().enumerate() {
            for (i, t) in g.tensors.iter().enumerate() {
                let dup = index.insert(t.name.clone(), (s, i));
                ensure!(dup.is_none(), "tensor `{}` appears in two shards", t.name);
            }
        }
        if let Some(n) = shards[0].get("split.tensors.count").and_then(Value::as_u64) {
            ensure!(n as usize == index.len(), "the split header lists {n} tensors, the shards hold {}", index.len());
        }
        Ok(Self { shards, paths, index })
    }

    /// Open one file on its own, without looking for or checking the other parts of a split model (inspecting a
    /// single shard, or a header whose tensor data is still downloading).
    pub fn open_part(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let g = Gguf::open(&path)?;
        let index = g.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), (0, i))).collect();
        Ok(Self { shards: vec![g], paths: vec![path], index })
    }

    /// Metadata (from the first shard).
    pub fn meta(&self) -> &Gguf {
        &self.shards[0]
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&(s, i)| &self.shards[s].tensors[i])
    }

    pub fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name).with_context(|| format!("missing tensor `{name}`"))
    }

    /// Which shard holds a tensor.
    pub fn shard_of(&self, name: &str) -> Option<usize> {
        self.index.get(name).map(|&(s, _)| s)
    }

    /// Raw bytes of a tensor, from whichever shard holds it.
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        let (s, _) = self.index[&t.name];
        self.shards[s].data(t)
    }

    /// Read byte ranges (offset into the tensor, length) of a tensor in with concurrent I/O (see Gguf::prefetch).
    pub fn prefetch(&self, t: &TensorInfo, ranges: &[(usize, usize)]) {
        let (s, _) = self.index[&t.name];
        self.shards[s].prefetch(t, ranges)
    }

    /// Read tensor `t` into RAM in the background (Gguf::warm).
    pub fn warm(&self, t: &TensorInfo) {
        let (s, _) = self.index[&t.name];
        self.shards[s].warm(t)
    }

    /// Block until every shard's background reads are through (Gguf::wait_warm).
    pub fn wait_warm(&self) {
        self.shards.iter().for_each(|s| s.wait_warm());
    }

    pub fn release(&self, t: &TensorInfo) {
        let (s, _) = self.index[&t.name];
        self.shards[s].release(t)
    }

    /// Every tensor, shard by shard.
    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo> {
        self.shards.iter().flat_map(|g| g.tensors.iter())
    }

    pub fn n_tensors(&self) -> usize {
        self.index.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_names() {
        let p = Path::new("x/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        assert_eq!(split_name(p), Some(("Qwen4-35B-A3B-UD-IQ4_XS".into(), 1, 2)));
        assert_eq!(split_name(Path::new("mmproj-BF16.gguf")), None);
        assert_eq!(split_name(Path::new("a-1-of-2.gguf")), None);
    }
}
