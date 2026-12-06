//! KV cache formats of the sparse attention layers (layout in kernels/kv.cuh): rows of 256 channels, quantized in
//! groups of 32 with an f16 scale.

use anyhow::{Result, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvType {
    F16 = 0,
    Q8 = 1,
    Q6 = 2,
    Q4 = 3,
}

impl KvType {
    /// The formats, best first.
    pub const ALL: [KvType; 4] = [KvType::F16, KvType::Q8, KvType::Q6, KvType::Q4];

    /// Bytes of one cache row (one cell of one KV head, 256 channels).
    pub fn row_bytes(self) -> usize {
        match self {
            KvType::F16 => 512,
            KvType::Q8 => 272,
            KvType::Q6 => 208,
            KvType::Q4 => 144,
        }
    }

    /// The format id the kernels take.
    pub fn id(self) -> i32 {
        self as i32
    }

    pub fn name(self) -> &'static str {
        match self {
            KvType::F16 => "f16",
            KvType::Q8 => "q8",
            KvType::Q6 => "q6",
            KvType::Q4 => "q4",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "16" => KvType::F16,
            "q8" | "q8_0" | "8" => KvType::Q8,
            "q6" | "6" => KvType::Q6,
            "q4" | "q4_0" | "4" => KvType::Q4,
            _ => bail!("unknown KV cache type `{s}` (expected f16, q8, q6 or q4)"),
        })
    }

    /// `K` or `K:V`.
    pub fn parse_pair(s: &str) -> Result<(Self, Self)> {
        match s.split_once(':') {
            Some((k, v)) => Ok((Self::parse(k)?, Self::parse(v)?)),
            None => {
                let t = Self::parse(s)?;
                Ok((t, t))
            }
        }
    }

    /// K and V formats from FLASHQWEN_KV (`K` or `K:V`), overridden by FLASHQWEN_KV_K / FLASHQWEN_KV_V; each
    /// defaults to `DEFAULT`.
    pub fn from_env() -> Result<(Self, Self)> {
        let get = |n: &str| std::env::var(n).ok().filter(|v| !v.trim().is_empty());
        let (mut k, mut v) = match get("FLASHQWEN_KV") {
            Some(s) => Self::parse_pair(&s)?,
            None => (Self::DEFAULT, Self::DEFAULT),
        };
        if let Some(s) = get("FLASHQWEN_KV_K") {
            k = Self::parse(&s)?;
        }
        if let Some(s) = get("FLASHQWEN_KV_V") {
            v = Self::parse(&s)?;
        }
        Ok((k, v))
    }

    pub const DEFAULT: KvType = KvType::Q8;
}

/// "q8" or "q8:q6".
pub fn pair_name(k: KvType, v: KvType) -> String {
    if k == v { k.name().to_string() } else { format!("{}:{}", k.name(), v.name()) }
}
