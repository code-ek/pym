//! Turns the decoded text stream of the model into reasoning, answer text and tool calls.
//!
//! The model writes tool calls as DSML markup (see the DeepSeek V4.1 chat template):
//!   <｜DSML｜ calls> <｜DSML｜ invoke name="f"> <｜DSML｜ parameter name="k" string="true">v</｜DSML｜ parameter> ...
//! The tag words are matched loosely (a space after the bar or none, `calls`, `tool_calls` or `function_calls`), because
//! the exact spelling differs between model versions. A leak detector holds back anything that might be the start of
//! markup, and markup that never completes is returned as plain text at the end instead of being lost.
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub enum Segment {
    Reasoning(String),
    Content(String),
    ToolStart { index: usize, id: String, name: String },
    ToolArgs { index: usize, json: String },
    ToolEnd { index: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Reasoning,
    Content,
    Tool,
}

const DSML: &str = "<｜DSML｜";
const DSML_CLOSE: &str = "</｜DSML｜";

pub struct Segmenter {
    mode: Mode,
    buf: String,
    tool_buf: String,
    tools_enabled: bool,
    stops: Vec<String>,
    stopped: bool,
    matched_stop: Option<String>,
    n_tools: usize,
    id_prefix: String,
    pub leaked_markup: bool,
}

#[derive(Debug)]
enum Tag {
    /// complete tag
    Full { start: usize, end: usize, closing: bool, name: String, attrs: Vec<(String, String)> },
    /// the text ends inside a possible tag
    Partial(usize),
    None,
}

/// Find the next DSML tag at or after `from`.
fn next_tag(s: &str, from: usize) -> Tag {
    let mut at = from;
    loop {
        let rel = s[at..].find("<｜DSML｜").map(|i| (i, false)).into_iter().chain(s[at..].find("</｜DSML｜").map(|i| (i, true))).min_by_key(|x| x.0);
        let Some((rel, closing)) = rel else { return Tag::None };
        let start = at + rel;
        let head = if closing { DSML_CLOSE } else { DSML };
        let mut p = start + head.len();
        let b = s.as_bytes();
        while p < b.len() && (b[p] == b' ' || b[p] == b'\n' || b[p] == b'\t') {
            p += 1;
        }
        let ns = p;
        while p < b.len() && (b[p].is_ascii_alphanumeric() || b[p] == b'_') {
            p += 1;
        }
        if p >= b.len() {
            return Tag::Partial(start);
        }
        let name = s[ns..p].to_string();
        if name.is_empty() {
            at = start + 1;
            continue;
        }
        // attributes up to '>'
        let Some(gt) = s[p..].find('>') else { return Tag::Partial(start) };
        let inner = &s[p..p + gt];
        let mut attrs = Vec::new();
        let mut rest = inner;
        while let Some(eq) = rest.find("=\"") {
            let key = rest[..eq].trim().to_string();
            let after = &rest[eq + 2..];
            let Some(q) = after.find('"') else { break };
            attrs.push((key, after[..q].to_string()));
            rest = &after[q + 1..];
        }
        return Tag::Full { start, end: p + gt + 1, closing, name, attrs };
    }
}

fn is_calls_name(n: &str) -> bool {
    matches!(n, "calls" | "tool_calls" | "function_calls")
}

/// byte index where the longest suffix of `s` that is a proper prefix of one of `marks` starts
fn partial_suffix(s: &str, marks: &[&str]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for m in marks {
        let max = m.len().saturating_sub(1).min(s.len());
        for l in (1..=max).rev() {
            let st = s.len() - l;
            if !s.is_char_boundary(st) {
                continue;
            }
            if m.as_bytes().starts_with(&s.as_bytes()[st..]) {
                best = Some(best.map(|b| b.min(st)).unwrap_or(st));
                break;
            }
        }
    }
    best
}

impl Segmenter {
    pub fn new(start_in_reasoning: bool, tools_enabled: bool, stops: Vec<String>, id_prefix: &str) -> Self {
        Self {
            mode: if start_in_reasoning { Mode::Reasoning } else { Mode::Content },
            buf: String::new(),
            tool_buf: String::new(),
            tools_enabled,
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            stopped: false,
            matched_stop: None,
            n_tools: 0,
            id_prefix: id_prefix.to_string(),
            leaked_markup: false,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }
    pub fn stop_hit(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }
    pub fn tool_count(&self) -> usize {
        self.n_tools
    }
    pub fn in_reasoning(&self) -> bool {
        self.mode == Mode::Reasoning
    }

    pub fn feed(&mut self, text: &str) -> Vec<Segment> {
        let mut out = Vec::new();
        if self.stopped {
            return out;
        }
        match self.mode {
            Mode::Tool => self.tool_buf.push_str(text),
            _ => self.buf.push_str(text),
        }
        self.pump(&mut out, false);
        out
    }

    pub fn finish(&mut self) -> Vec<Segment> {
        let mut out = Vec::new();
        if !self.stopped {
            self.pump(&mut out, true);
        }
        out
    }

    fn emit_text(&self, out: &mut Vec<Segment>, text: &str) {
        if text.is_empty() {
            return;
        }
        let seg = if self.mode == Mode::Reasoning { Segment::Reasoning(text.to_string()) } else { Segment::Content(text.to_string()) };
        // merge with the previous segment of the same kind
        match (out.last_mut(), &seg) {
            (Some(Segment::Reasoning(p)), Segment::Reasoning(t)) => p.push_str(t),
            (Some(Segment::Content(p)), Segment::Content(t)) => p.push_str(t),
            _ => out.push(seg),
        }
    }

    fn pump(&mut self, out: &mut Vec<Segment>, end: bool) {
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.buf.find("</think>") {
                        let before = self.buf[..i].to_string();
                        self.emit_text(out, &before);
                        self.buf.drain(..i + "</think>".len());
                        self.mode = Mode::Content;
                        continue;
                    }
                    let hold = if end { None } else { partial_suffix(&self.buf, &["</think>"]) };
                    let cut = hold.unwrap_or(self.buf.len());
                    let t = self.buf[..cut].to_string();
                    self.emit_text(out, &t);
                    self.buf.drain(..cut);
                    return;
                }
                Mode::Content => {
                    // earliest marker
                    let mut found: Option<(usize, usize, u8, usize)> = None; // (start, end, kind, stop index)
                    let mut consider = |s: usize, e: usize, k: u8, si: usize| {
                        if found.map(|f| s < f.0).unwrap_or(true) {
                            found = Some((s, e, k, si));
                        }
                    };
                    if let Some(i) = self.buf.find("<think>") {
                        consider(i, i + 7, 1, 0);
                    }
                    if let Some(i) = self.buf.find("</think>") {
                        consider(i, i + 8, 2, 0);
                    }
                    for (si, s) in self.stops.iter().enumerate() {
                        if let Some(i) = self.buf.find(s.as_str()) {
                            consider(i, i + s.len(), 4, si);
                        }
                    }
                    let mut dsml_partial: Option<usize> = None;
                    if self.tools_enabled {
                        let mut at = 0;
                        loop {
                            match next_tag(&self.buf, at) {
                                Tag::Full { start, end: e, closing: false, name, .. } if is_calls_name(&name) => {
                                    consider(start, e, 3, 0);
                                    break;
                                }
                                Tag::Full { end: e, .. } => at = e,
                                Tag::Partial(s) => {
                                    dsml_partial = Some(s);
                                    break;
                                }
                                Tag::None => break,
                            }
                        }
                    }
                    if let Some((s, e, kind, si)) = found {
                        // a partial DSML start before the found marker cannot be (the found one is earlier or equal)
                        let before = self.buf[..s].to_string();
                        self.emit_text(out, &before);
                        self.buf.drain(..e);
                        match kind {
                            1 => self.mode = Mode::Reasoning,
                            2 => {}
                            4 => {
                                self.matched_stop = self.stops.get(si).cloned();
                                self.stopped = true;
                                self.buf.clear();
                                return;
                            }
                            _ => {
                                self.mode = Mode::Tool;
                                self.tool_buf = std::mem::take(&mut self.buf);
                            }
                        }
                        continue;
                    }
                    // nothing complete: hold back anything that may become a marker
                    let mut marks: Vec<&str> = vec!["<think>", "</think>"];
                    for s in &self.stops {
                        marks.push(s.as_str());
                    }
                    let mut hold = partial_suffix(&self.buf, &marks);
                    if self.tools_enabled {
                        if let Some(p) = dsml_partial {
                            hold = Some(hold.map(|h| h.min(p)).unwrap_or(p));
                        } else if let Some(h) = partial_suffix(&self.buf, &[DSML]) {
                            hold = Some(hold.map(|x| x.min(h)).unwrap_or(h));
                        }
                    }
                    let cut = if end { self.buf.len() } else { hold.unwrap_or(self.buf.len()) };
                    let t = self.buf[..cut].to_string();
                    self.emit_text(out, &t);
                    self.buf.drain(..cut);
                    return;
                }
                Mode::Tool => {
                    if !self.parse_tool_block(out, end) {
                        return;
                    }
                }
            }
        }
    }

    /// Returns true when the block ended and the mode went back to Content (more text may follow).
    fn parse_tool_block(&mut self, out: &mut Vec<Segment>, end: bool) -> bool {
        let mut pos = 0usize;
        let mut closed = false;
        loop {
            match next_tag(&self.tool_buf, pos) {
                Tag::Full { start, end: e, closing: false, name, attrs } if name == "invoke" => {
                    let _ = start;
                    // wait for the matching close tag
                    let mut q = e;
                    let mut inner_end: Option<(usize, usize)> = None;
                    loop {
                        match next_tag(&self.tool_buf, q) {
                            Tag::Full { start: s2, end: e2, closing: true, name: n2, .. } if n2 == "invoke" => {
                                inner_end = Some((s2, e2));
                                break;
                            }
                            Tag::Full { end: e2, .. } => q = e2,
                            _ => break,
                        }
                    }
                    let Some((is, ie)) = inner_end else { break };
                    let fname = attrs.iter().find(|(k, _)| k == "name").map(|(_, v)| v.clone()).unwrap_or_default();
                    let args = parse_params(&self.tool_buf[e..is]);
                    let idx = self.n_tools;
                    self.n_tools += 1;
                    out.push(Segment::ToolStart { index: idx, id: format!("{}{}", self.id_prefix, &crate::util::new_id("")[..24]), name: fname });
                    out.push(Segment::ToolArgs { index: idx, json: Value::Object(args).to_string() });
                    out.push(Segment::ToolEnd { index: idx });
                    pos = ie;
                }
                Tag::Full { end: e, closing: true, name, .. } if is_calls_name(&name) => {
                    pos = e;
                    closed = true;
                    break;
                }
                Tag::Full { end: e, .. } => pos = e,
                _ => break,
            }
        }
        if closed {
            let rest = self.tool_buf[pos..].to_string();
            self.tool_buf.clear();
            self.buf = rest;
            self.mode = Mode::Content;
            return true;
        }
        // keep the unparsed part for the next feed
        self.tool_buf.drain(..pos);
        if end {
            let left = std::mem::take(&mut self.tool_buf);
            if !left.trim().is_empty() {
                self.leaked_markup = true;
                let mut m = Mode::Content;
                std::mem::swap(&mut self.mode, &mut m);
                self.emit_text(out, &left);
                self.mode = m;
            }
        }
        false
    }
}

/// Parameters of one invoke body: `<｜DSML｜ parameter name="k" string="true">value</｜DSML｜ parameter>` repeated.
fn parse_params(body: &str) -> Map<String, Value> {
    let mut m = Map::new();
    let mut pos = 0;
    while let Tag::Full { end, closing: false, name, attrs, .. } = next_tag(body, pos) {
        if name != "parameter" {
            pos = end;
            continue;
        }
        // value runs to the first closing parameter tag
        let mut q = end;
        let mut val_end = body.len();
        let mut next = body.len();
        loop {
            match next_tag(body, q) {
                Tag::Full { start, end: e2, closing: true, name: n2, .. } if n2 == "parameter" => {
                    val_end = start;
                    next = e2;
                    break;
                }
                Tag::Full { end: e2, .. } => q = e2,
                _ => break,
            }
        }
        let key = attrs.iter().find(|(k, _)| k == "name").map(|(_, v)| v.clone()).unwrap_or_default();
        let is_string = attrs.iter().find(|(k, _)| k == "string").map(|(_, v)| v != "false").unwrap_or(true);
        let raw = &body[end..val_end];
        let value = if is_string {
            // the template writes the value right after the tag and a newline after the closing tag
            Value::String(raw.to_string())
        } else {
            serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
        };
        m.insert(key, value);
        pos = next;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str], reasoning: bool, tools: bool, stops: &[&str]) -> (Vec<Segment>, Segmenter) {
        let mut s = Segmenter::new(reasoning, tools, stops.iter().map(|x| x.to_string()).collect(), "call_");
        let mut v = Vec::new();
        for c in chunks {
            v.extend(s.feed(c));
        }
        v.extend(s.finish());
        // merge adjacent text segments for easy asserting
        let mut m: Vec<Segment> = Vec::new();
        for x in v {
            match (m.last_mut(), &x) {
                (Some(Segment::Content(a)), Segment::Content(b)) => a.push_str(b),
                (Some(Segment::Reasoning(a)), Segment::Reasoning(b)) => a.push_str(b),
                _ => m.push(x),
            }
        }
        (m, s)
    }

    #[test]
    fn reasoning_then_answer_split_at_every_character() {
        let text = "think hard</think>the answer";
        let chunks: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chunks.iter().map(|s| s.as_str()).collect();
        let (v, _) = run(&refs, true, false, &[]);
        assert_eq!(v, vec![Segment::Reasoning("think hard".into()), Segment::Content("the answer".into())]);
    }

    #[test]
    fn tool_call_parsed_with_types_split_anywhere() {
        let text = "ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"create_task\">\n<｜DSML｜ parameter name=\"title\" string=\"true\">Ship v2</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"tags\" string=\"false\">[\"a\",\"b\"]</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for step in [1usize, 2, 3, 7, 1000] {
            let chars: Vec<char> = text.chars().collect();
            let chunks: Vec<String> = chars.chunks(step).map(|c| c.iter().collect()).collect();
            let refs: Vec<&str> = chunks.iter().map(|s| s.as_str()).collect();
            let (v, s) = run(&refs, false, true, &[]);
            assert_eq!(s.tool_count(), 1, "step {step}");
            assert!(!s.leaked_markup);
            match &v[..] {
                [Segment::Content(c), Segment::ToolStart { name, .. }, Segment::ToolArgs { json, .. }, Segment::ToolEnd { .. }] => {
                    assert_eq!(c.trim(), "ok");
                    assert_eq!(name, "create_task");
                    let a: Value = serde_json::from_str(json).unwrap();
                    assert_eq!(a["title"], "Ship v2");
                    assert_eq!(a["tags"], serde_json::json!(["a", "b"]));
                    assert_eq!(a["n"], 3);
                }
                other => panic!("step {step}: {other:?}"),
            }
        }
    }

    #[test]
    fn accepts_spelling_without_space_and_tool_calls_name() {
        let t = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"a\" string=\"true\">x</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>done";
        let (v, _) = run(&[t], false, true, &[]);
        assert!(matches!(&v[0], Segment::ToolStart { name, .. } if name == "f"));
        assert_eq!(v.last().unwrap(), &Segment::Content("done".into()));
    }

    #[test]
    fn value_with_angle_brackets_and_newlines_is_kept() {
        let t = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">if a < b:\n    print(\"<x>\")\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (v, _) = run(&[t], false, true, &[]);
        let Segment::ToolArgs { json, .. } = &v[1] else { panic!("{v:?}") };
        let a: Value = serde_json::from_str(json).unwrap();
        assert_eq!(a["content"], "if a < b:\n    print(\"<x>\")\n");
    }

    #[test]
    fn unfinished_markup_is_returned_as_text() {
        let (v, s) = run(&["hello <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ param"], false, true, &[]);
        assert!(s.leaked_markup);
        assert_eq!(v.len(), 1);
        assert!(matches!(&v[0], Segment::Content(c) if c.starts_with("hello ") && c.contains("invoke name")));
    }

    #[test]
    fn plain_less_than_signs_are_not_held_forever() {
        let (v, _) = run(&["a < b and <think", "ing> c"], false, true, &[]);
        assert_eq!(v, vec![Segment::Content("a < b and <thinking> c".into())]);
    }

    #[test]
    fn stop_string_cuts_text_and_sets_stopped() {
        let (v, s) = run(&["hello wor", "ld STOP never shown"], false, false, &["STOP"]);
        assert!(s.stopped());
        assert_eq!(v, vec![Segment::Content("hello world ".into())]);
    }

    #[test]
    fn two_tool_calls_get_two_indexes() {
        let one = "<｜DSML｜ invoke name=\"a\">\n</｜DSML｜ invoke>\n";
        let t = format!("<｜DSML｜ calls>\n{one}{}</｜DSML｜ calls>", one.replace("\"a\"", "\"b\""));
        let (v, s) = run(&[&t], false, true, &[]);
        assert_eq!(s.tool_count(), 2);
        assert!(matches!(&v[3], Segment::ToolStart { index: 1, name, .. } if name == "b"));
    }
}
