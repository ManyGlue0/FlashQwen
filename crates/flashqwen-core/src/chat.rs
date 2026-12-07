//! Qwen4 chat format: a native rendering of the GGUF's Jinja chat template (OpenAI-style messages, tools, reasoning
//! effort) and a streaming parser of the model's output (reasoning, answer text, tool calls).
//!
//! Prompt:
//!   <|im_start|>system\nReasoning effort is set to E.[\n\n# Tools ... <tools>{spec}\n...</tools> ... format]<|im_end|>\n
//!   per message: <|im_start|>ROLE\nCONTENT<|im_end|>\n (developer renders as system); assistant turns
//!   <|im_start|>assistant\n<think>REASONING</think>CONTENT[<tool_call>...</tool_call>...]<|im_end|>\n; tool results
//!   <|im_start|>tool\nCONTENT\n<|im_end|>\n
//!   then the generation prompt <|im_start|>assistant\n<think> (and </think> right away at effort `off`).
//! A tool call: <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>, with
//! string values written as they are and other values as JSON.

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value};

/// The template's reasoning efforts; `high` is its default.
pub const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// Python `json.dumps(v, ensure_ascii=False)` (the template's `tojson`): ", " and ": " separators, keys in order.
pub fn py_dumps(v: &Value) -> String {
    let mut s = String::new();
    dump(v, &mut s);
    s
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                dump(x, out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out);
            }
            out.push(']');
        }
        _ => out.push_str(&serde_json::to_string(v).unwrap()),
    }
}

fn get<'a>(v: &'a Value, k: &str) -> Option<&'a Value> {
    v.get(k).filter(|x| !x.is_null())
}

/// A rendered prompt: the text and the byte ranges that came from the request (message text, reasoning, tool specs,
/// tool call names and arguments), in order. Tokenize it with `Tokenizer::encode_prompt`: control-token strings
/// inside those ranges stay plain text, so message text cannot forge turn boundaries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rendered {
    pub text: String,
    pub user: Vec<std::ops::Range<usize>>,
    /// the effort the prompt states (`off`: the reasoning is closed in the generation prompt)
    pub effort: String,
    /// the image content parts, in prompt order: image i is the i-th <|image_pad|> of the text (one per image;
    /// the caller expands it to the image's token count)
    pub images: Vec<Value>,
}

impl Rendered {
    /// template text (its control tokens are real)
    fn t(&mut self, s: &str) {
        self.text.push_str(s);
    }
    /// request text (control-token strings in it are plain text)
    fn u(&mut self, s: &str) {
        if !s.is_empty() {
            let a = self.text.len();
            self.text.push_str(s);
            self.user.push(a..self.text.len());
        }
    }
}

/// Options of the template (`chat_template_kwargs`).
#[derive(Debug, Clone)]
pub struct Options {
    /// one of EFFORTS; anything else means `default_effort`
    pub reasoning_effort: Option<String>,
    /// false: effort `off`; true: reasoning on (an `off` effort then means the default)
    pub enable_thinking: Option<bool>,
    /// keep the reasoning of earlier assistant turns (the template's default); false drops it before the last user
    /// message
    pub preserve_thinking: bool,
    /// the effort when the request sets none it accepts
    pub default_effort: String,
}

impl Default for Options {
    fn default() -> Self {
        Self { reasoning_effort: None, enable_thinking: None, preserve_thinking: true, default_effort: "high".into() }
    }
}

impl Options {
    /// The effort the prompt states.
    pub fn effort(&self) -> String {
        let named = self.reasoning_effort.as_deref().map(str::trim).filter(|e| EFFORTS.contains(e));
        match self.enable_thinking {
            Some(false) => "off".into(),
            Some(true) => match named {
                Some(e) if e != "off" => e.into(),
                _ if self.default_effort != "off" => self.default_effort.clone(),
                _ => "high".into(),
            },
            None => named.map(str::to_string).unwrap_or_else(|| self.default_effort.clone()),
        }
    }
}

fn render_content(c: Option<&Value>, out: &mut Rendered) -> Result<()> {
    match c {
        None => {}
        Some(Value::String(s)) => out.u(s),
        Some(Value::Array(parts)) => {
            for p in parts {
                match p {
                    Value::String(s) => out.u(s),
                    _ => match get(p, "type").and_then(Value::as_str) {
                        Some("text") | Some("input_text") | None => out.u(get(p, "text").and_then(Value::as_str).unwrap_or("")),
                        Some("image") | Some("image_url") | Some("input_image") => {
                            out.t("<|vision_start|><|image_pad|><|vision_end|>");
                            out.images.push(p.clone());
                        }
                        Some("video") | Some("video_url") => bail!("video input is not supported"),
                        Some("audio") | Some("audio_url") | Some("input_audio") => bail!("audio input is not supported"),
                        Some(t) => bail!("unexpected content part type {t} (supported: text, image)"),
                    },
                }
            }
        }
        Some(v) => out.u(&py_dumps(v)),
    }
    Ok(())
}

/// The template's render_reasoning / render_content as a plain string (assistant turns trim it).
fn content_string(c: Option<&Value>) -> Result<String> {
    let mut r = Rendered::default();
    render_content(c, &mut r)?;
    if !r.images.is_empty() {
        bail!("images in assistant messages are not supported");
    }
    Ok(r.text)
}

fn reasoning_string(c: Option<&Value>) -> String {
    match c {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| match x {
                Value::String(s) => s.clone(),
                _ if matches!(get(x, "type").and_then(Value::as_str), None | Some("text")) => get(x, "text").and_then(Value::as_str).unwrap_or("").to_string(),
                _ => py_dumps(x),
            })
            .collect(),
        Some(v) => py_dumps(v),
    }
}

/// The tool spec as the template prints it.
fn tool_spec(tool: &Value) -> Result<Value> {
    let m = tool.as_object().ok_or_else(|| anyhow!("unexpected tool spec {tool}: expected a function schema object"))?;
    Ok(if m.get("type").and_then(Value::as_str) == Some("function") && m.contains_key("function") {
        tool.clone()
    } else if let Some(f) = m.get("function") {
        serde_json::json!({"type": "function", "function": f})
    } else {
        serde_json::json!({"type": "function", "function": tool})
    })
}

/// A tool call's arguments as an object (OpenAI sends a JSON string).
fn call_arguments(a: Option<&Value>) -> Result<Map<String, Value>> {
    Ok(match a {
        None => Map::new(),
        Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(m)) => m,
            _ => bail!("tool call arguments must be a JSON object"),
        },
        Some(Value::Object(m)) => m.clone(),
        Some(_) => bail!("tool call arguments must be a JSON object"),
    })
}

/// The messages in the template's order: a run of text-only tool results whose `tool_call_id`s all match calls of
/// the preceding assistant turn is sorted into the order of those calls.
fn ordered(messages: &[Value]) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &Value)> = Vec::new();
    let mut unresolved = false;
    fn flush<'a>(pending: &mut Vec<(Option<usize>, &'a Value)>, unresolved: bool, out: &mut Vec<&'a Value>) {
        if !unresolved {
            pending.sort_by_key(|(p, _)| *p);
        }
        out.extend(pending.drain(..).map(|(_, m)| m));
    }
    for m in messages {
        if get(m, "role").and_then(Value::as_str) == Some("tool") {
            let text_only = match get(m, "content") {
                None | Some(Value::String(_)) => true,
                Some(Value::Array(a)) => a.iter().all(|p| p.is_string() || get(p, "type").and_then(Value::as_str) == Some("text")),
                Some(_) => false,
            };
            let id = get(m, "tool_call_id").map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
            let pos = id.and_then(|id| call_ids.iter().position(|c| *c == id));
            unresolved |= !text_only || pos.is_none();
            pending.push((pos, m));
            continue;
        }
        flush(&mut pending, unresolved, &mut out);
        unresolved = false;
        if get(m, "role").and_then(Value::as_str) == Some("assistant") {
            call_ids = get(m, "tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|c| get(c, "id").map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())))
                .collect();
        }
        out.push(m);
    }
    flush(&mut pending, unresolved, &mut out);
    out
}

/// Render an OpenAI-style conversation with the generation prompt.
pub fn render(messages: &[Value], tools: Option<&[Value]>, opts: &Options) -> Result<Rendered> {
    let effort = opts.effort();
    let mut out = Rendered { effort: effort.clone(), ..Default::default() };
    out.t("<|im_start|>system\nReasoning effort is set to ");
    out.t(&effort);
    out.t(".");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.t("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for tool in tools {
            out.u(&py_dumps(&tool_spec(tool)?));
            out.t("\n");
        }
        out.t("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    out.t("<|im_end|>\n");
    let msgs = ordered(messages);
    let last_user = if opts.preserve_thinking { None } else { msgs.iter().rposition(|m| get(m, "role").and_then(Value::as_str) == Some("user")) };
    for (i, m) in msgs.iter().enumerate() {
        let role = get(m, "role").and_then(Value::as_str).ok_or_else(|| anyhow!("message without a role"))?;
        match role {
            "system" | "developer" | "user" => {
                out.t("<|im_start|>");
                out.t(if role == "user" { "user" } else { "system" });
                out.t("\n");
                render_content(get(m, "content"), &mut out)?;
                out.t("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if last_user.is_some_and(|lu| i < lu) {
                    String::new()
                } else if let Some(r) = m.get("reasoning_content") {
                    reasoning_string(Some(r).filter(|v| !v.is_null()))
                } else {
                    reasoning_string(get(m, "reasoning"))
                };
                let content = content_string(get(m, "content"))?;
                out.t("<|im_start|>assistant\n<think>");
                out.u(reasoning.trim());
                out.t("</think>");
                out.u(content.trim());
                for tc in get(m, "tool_calls").and_then(Value::as_array).into_iter().flatten() {
                    let f = get(tc, "function").filter(|f| f.is_object()).unwrap_or(tc);
                    let name = get(f, "name").and_then(Value::as_str).unwrap_or("");
                    out.t("<tool_call>\n<function=");
                    out.u(name);
                    out.t(">\n");
                    for (k, v) in call_arguments(get(f, "arguments"))? {
                        out.t("<parameter=");
                        out.u(&k);
                        out.t(">\n");
                        match &v {
                            Value::String(s) => out.u(s),
                            v => out.u(&py_dumps(v)),
                        }
                        out.t("\n</parameter>\n");
                    }
                    out.t("</function>\n</tool_call>");
                }
                out.t("<|im_end|>\n");
            }
            "tool" => {
                out.t("<|im_start|>tool\n");
                render_content(get(m, "content"), &mut out)?;
                out.t("\n<|im_end|>\n");
            }
            r => bail!("unexpected message role {r} (supported: system, developer, user, assistant, tool)"),
        }
    }
    out.t("<|im_start|>assistant\n<think>");
    if effort == "off" {
        out.t("</think>");
    }
    Ok(out)
}

/// One parsed piece of model output.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    /// a complete tool call: name and its arguments as a JSON object string
    ToolCall { name: String, arguments: String },
    /// end of the turn (<|im_end|> or <|endoftext|>)
    End,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Seg {
    Thinking,
    Text,
    Tool,
}

/// Parameter types of the offered tools (from their JSON schemas): tool name -> parameter -> schema `type`.
pub type ToolTypes = std::collections::HashMap<String, std::collections::HashMap<String, String>>;

/// The parameter types of `tools` (OpenAI tool specs).
pub fn tool_types(tools: &[Value]) -> ToolTypes {
    let mut out = ToolTypes::new();
    for t in tools {
        let f = get(t, "function").unwrap_or(t);
        let Some(name) = get(f, "name").and_then(Value::as_str) else { continue };
        let mut params = std::collections::HashMap::new();
        if let Some(props) = get(f, "parameters").and_then(|p| get(p, "properties")).and_then(Value::as_object) {
            for (k, v) in props {
                let ty = match get(v, "type") {
                    Some(Value::String(s)) => s.clone(),
                    // a list of types: string if it is one of them
                    Some(Value::Array(a)) if a.iter().any(|x| x.as_str() == Some("string")) => "string".into(),
                    Some(Value::Array(a)) => a.iter().find_map(|x| x.as_str()).unwrap_or("").to_string(),
                    _ => String::new(),
                };
                params.insert(k.clone(), ty);
            }
        }
        out.insert(name.to_string(), params);
    }
    out
}

/// A parameter value as JSON: verbatim for string parameters, else parsed as JSON when it parses (a parameter of
/// unknown type also stays a string unless it is a JSON number, boolean, null, object or array).
fn param_value(raw: &str, ty: Option<&str>) -> Value {
    if ty == Some("string") {
        return Value::String(raw.to_string());
    }
    match serde_json::from_str::<Value>(raw.trim()) {
        Ok(Value::String(s)) if ty.is_none_or(str::is_empty) => Value::String(s),
        Ok(v) if !v.is_string() || ty.is_some() => v,
        _ => Value::String(raw.to_string()),
    }
}

/// `<function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function>` -> (name, arguments JSON). None if it does not
/// have that shape.
pub fn parse_tool_call(body: &str, types: &ToolTypes) -> Option<(String, String)> {
    let s = body.trim();
    let rest = s.strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim().to_string();
    let params = types.get(&name);
    let mut args = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.starts_with("</function>") || rest.is_empty() {
            break;
        }
        let r = rest.strip_prefix("<parameter=")?;
        let (key, r) = r.split_once('>')?;
        let end = r.find("</parameter>")?;
        let mut v = &r[..end];
        // the template wraps the value in newlines
        v = v.strip_prefix('\n').unwrap_or(v);
        v = v.strip_suffix('\n').unwrap_or(v);
        let key = key.trim().to_string();
        let ty = params.and_then(|p| p.get(&key)).map(String::as_str);
        args.insert(key, param_value(v, ty));
        rest = &r[end + "</parameter>".len()..];
    }
    Some((name, serde_json::to_string(&Value::Object(args)).unwrap()))
}

/// Special tokens the parser follows.
#[derive(Clone, Copy, Debug)]
pub struct Ids {
    pub think: u32,
    pub think_end: u32,
    pub tool: u32,
    pub tool_end: u32,
    pub im_end: u32,
    pub eot: u32,
}

impl Ids {
    pub fn new(tok: &crate::Tokenizer) -> Result<Self> {
        let id = |s: &str| tok.token_id(s).ok_or_else(|| anyhow!("special token {s} missing"));
        Ok(Self {
            think: id("<think>")?,
            think_end: id("</think>")?,
            tool: id("<tool_call>")?,
            tool_end: id("</tool_call>")?,
            im_end: id("<|im_end|>")?,
            eot: id("<|endoftext|>")?,
        })
    }
}

/// Streaming parser of the generated tokens of one assistant turn.
pub struct Parser {
    ids: Ids,
    seg: Seg,
    types: ToolTypes,
    tool: Vec<u8>,
    pending: Vec<u8>, // bytes of an incomplete UTF-8 sequence
    /// nothing emitted yet in the current reasoning / text segment (its leading whitespace is dropped)
    fresh: bool,
}

impl Parser {
    /// `thinking`: the prompt left the reasoning open (`<think>` without `</think>`).
    pub fn new(tok: &crate::Tokenizer, thinking: bool, types: ToolTypes) -> Result<Self> {
        Ok(Self { ids: Ids::new(tok)?, seg: if thinking { Seg::Thinking } else { Seg::Text }, types, tool: Vec::new(), pending: Vec::new(), fresh: true })
    }

    /// Whether the current segment contains reasoning.
    pub fn in_thinking(&self) -> bool {
        self.seg == Seg::Thinking
    }

    fn text(&mut self, bytes: &[u8], out: &mut Vec<Event>) {
        self.pending.extend_from_slice(bytes);
        // emit the longest valid UTF-8 prefix, keep an incomplete tail
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => e.valid_up_to() + e.error_len().unwrap(),
        };
        if valid == 0 {
            return;
        }
        let mut s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        if self.fresh {
            s = s.trim_start().to_string();
            if s.is_empty() {
                return;
            }
            self.fresh = false;
        }
        out.push(if self.seg == Seg::Thinking { Event::Reasoning(s) } else { Event::Content(s) });
    }

    fn flush(&mut self, out: &mut Vec<Event>) {
        if !self.pending.is_empty() {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            if !(self.fresh && s.trim().is_empty()) {
                out.push(if self.seg == Seg::Thinking { Event::Reasoning(s) } else { Event::Content(s) });
            }
        }
    }

    /// Feed one generated token; returns the events it completes.
    pub fn push(&mut self, tok: &crate::Tokenizer, id: u32) -> Vec<Event> {
        let mut out = Vec::new();
        let ids = self.ids;
        if self.seg == Seg::Tool && id != ids.tool_end && id != ids.im_end && id != ids.eot {
            self.tool.extend_from_slice(&tok.token_bytes(id, true));
            return out;
        }
        if id == ids.im_end || id == ids.eot {
            if self.seg == Seg::Tool {
                self.finish_tool(&mut out);
            }
            self.flush(&mut out);
            out.push(Event::End);
            return out;
        }
        if id == ids.think_end || id == ids.think {
            self.flush(&mut out);
            self.seg = if id == ids.think { Seg::Thinking } else { Seg::Text };
            self.fresh = true;
            return out;
        }
        if id == ids.tool {
            self.flush(&mut out);
            self.seg = Seg::Tool;
            self.tool.clear();
            return out;
        }
        if id == ids.tool_end {
            self.finish_tool(&mut out);
            return out;
        }
        let bytes = tok.token_bytes(id, false);
        self.text(&bytes, &mut out);
        out
    }

    fn finish_tool(&mut self, out: &mut Vec<Event>) {
        let raw = String::from_utf8_lossy(&self.tool).into_owned();
        let (name, arguments) = parse_tool_call(&raw, &self.types).unwrap_or_else(|| (String::new(), raw.trim().to_string()));
        out.push(Event::ToolCall { name, arguments });
        self.tool.clear();
        self.seg = Seg::Text;
        self.fresh = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_basic_conversation() {
        let m = vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "Hi"})];
        let r = render(&m, None, &Options::default()).unwrap();
        assert_eq!(
            r.text,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(&r.text[r.user[1].clone()], "Hi");
    }

    #[test]
    fn efforts() {
        let e = |re: Option<&str>, et: Option<bool>| Options { reasoning_effort: re.map(String::from), enable_thinking: et, ..Default::default() }.effort();
        assert_eq!(e(None, None), "high");
        assert_eq!(e(Some("low"), None), "low");
        assert_eq!(e(Some("medium"), None), "high"); // not a template name: the default
        assert_eq!(e(Some("off"), None), "off");
        assert_eq!(e(None, Some(false)), "off");
        assert_eq!(e(Some("off"), Some(true)), "high");
        let off = render(&[json!({"role": "user", "content": "x"})], None, &Options { reasoning_effort: Some("off".into()), ..Default::default() }).unwrap();
        assert!(off.text.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn renders_tools_and_calls() {
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}})];
        let m = vec![
            json!({"role": "user", "content": "Weather?"}),
            json!({"role": "assistant", "reasoning_content": " think ", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\", \"days\": 2}"}}]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "sunny"}),
        ];
        let r = render(&m, Some(&tools), &Options::default()).unwrap();
        assert!(r.text.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}}}}\n</tools>"));
        assert!(r.text.contains("<|im_start|>assistant\n<think>think</think><tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nsunny\n<|im_end|>\n"));
    }

    #[test]
    fn sorts_tool_results_by_call_order() {
        let m = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {}}}, {"id": "2", "function": {"name": "g", "arguments": {}}}]}),
            json!({"role": "tool", "tool_call_id": "2", "content": "B"}),
            json!({"role": "tool", "tool_call_id": "1", "content": "A"}),
        ];
        let r = render(&m, None, &Options::default()).unwrap();
        assert!(r.text.find("tool\nA").unwrap() < r.text.find("tool\nB").unwrap());
    }

    #[test]
    fn parses_tool_calls() {
        let types = tool_types(&[json!({"function": {"name": "f", "parameters": {"properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "o": {"type": "object"}}}}})]);
        let (name, args) = parse_tool_call("<function=f>\n<parameter=s>\n42\n</parameter>\n<parameter=n>\n42\n</parameter>\n<parameter=o>\n{\"a\": [1]}\n</parameter>\n</function>\n", &types).unwrap();
        assert_eq!(name, "f");
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"s": "42", "n": 42, "o": {"a": [1]}}));
        // unknown tool: JSON values parsed, text kept
        let (_, args) = parse_tool_call("<function=g>\n<parameter=x>\nhello world\n</parameter>\n<parameter=y>\ntrue\n</parameter>\n</function>", &ToolTypes::new()).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"x": "hello world", "y": true}));
        // a multi-line string value keeps its inner newlines
        let (_, args) = parse_tool_call("<function=f>\n<parameter=s>\nline 1\nline 2\n</parameter>\n</function>", &types).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"s": "line 1\nline 2"}));
    }

    #[test]
    fn py_dumps_matches_python() {
        assert_eq!(py_dumps(&json!({"a": [1, 2.5, "é\n"], "b": null})), "{\"a\": [1, 2.5, \"é\\n\"], \"b\": null}");
    }
}
