use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role { System, User, Assistant, Tool }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

impl ToolCall {
    pub fn function(id: impl Into<String>, name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self { id: id.into(), kind: "function".into(), function: FunctionCall { name: name.into(), arguments: arguments.into() } }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: Role::System, content: Some(content.into()), tool_calls: None, tool_call_id: None, name: None }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: Role::User, content: Some(content.into()), tool_calls: None, tool_call_id: None, name: None }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: Some(content.into()), tool_calls: None, tool_call_id: None, name: None }
    }
    pub fn assistant_tool_calls(content: Option<String>, calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.filter(|c| !c.trim().is_empty()),
            tool_calls: (!calls.is_empty()).then_some(calls),
            tool_call_id: None,
            name: None,
        }
    }
    pub fn tool(tool_call_id: impl Into<String>, name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
        }
    }
    pub fn content_str(&self) -> &str { self.content.as_deref().unwrap_or("") }
    pub fn estimated_tokens(&self) -> usize {
        let mut bytes = self.content.as_deref().map(str::len).unwrap_or(0);
        if let Some(calls) = &self.tool_calls {
            for c in calls { bytes += c.id.len() + c.function.name.len() + c.function.arguments.len() + 16; }
        }
        bytes.div_ceil(4) + 8
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDef,
}

impl ToolDefinition {
    pub fn function(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self { kind: "function".into(), function: FunctionDef { name: name.into(), description: description.into(), parameters } }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice { Auto, Required, Named(String) }

impl Serialize for ToolChoice {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::Required => s.serialize_str("required"),
            Self::Named(name) => serde_json::json!({"type": "function", "function": {"name": name}}).serialize(s),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatRequest<'a> {
    pub model: &'a str,
    pub messages: &'a [ChatMessage],
    pub tools: &'a [ToolDefinition],
    pub tool_choice: Option<ToolChoice>,
    pub max_tokens: Option<u32>,
    pub session_id: Option<&'a str>,
}

impl<'a> ChatRequest<'a> {
    pub fn new(model: &'a str, messages: &'a [ChatMessage]) -> Self {
        Self { model, messages, tools: &[], tool_choice: None, max_tokens: None, session_id: None }
    }
    pub fn with_tools(mut self, tools: &'a [ToolDefinition], choice: ToolChoice) -> Self {
        self.tools = tools;
        self.tool_choice = Some(choice);
        self
    }
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self { self.max_tokens = Some(max_tokens); self }
    pub fn with_session_id(mut self, session_id: &'a str) -> Self { self.session_id = Some(session_id); self }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatResponse {
    pub content: String,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub model: String,
}

impl ChatResponse {
    pub fn to_assistant_message(&self) -> ChatMessage {
        if !self.tool_calls.is_empty() {
            ChatMessage::assistant_tool_calls((!self.content.trim().is_empty()).then(|| self.content.clone()), self.tool_calls.clone())
        } else {
            ChatMessage::assistant(&self.content)
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ModelCaps {
    pub context_length: usize,
    pub supports_cache_write: bool,
    pub supports_cache_read: bool,
    pub supports_tools: bool,
}

#[derive(Debug, Clone)]
pub struct ResourceMeter {
    pub turn: usize, pub max_turns: usize, pub context_tokens: usize,
    pub context_limit: usize, pub cost_usd: f64, pub cached_tokens: u64,
    started_at: std::time::Instant,
}

impl ResourceMeter {
    pub fn new(max_turns: usize, context_limit: usize) -> Self {
        Self { turn: 0, max_turns, context_tokens: 0, context_limit, cost_usd: 0.0, cached_tokens: 0, started_at: std::time::Instant::now() }
    }
    pub fn add_cost(&mut self, delta: f64) { self.cost_usd += delta; }
    pub fn add_cached_tokens(&mut self, delta: u32) { self.cached_tokens += u64::from(delta); }
    pub fn format(&self) -> String {
        let elapsed = self.started_at.elapsed().as_secs();
        let time_str = if elapsed >= 60 { format!("{}m {:02}s", elapsed / 60, elapsed % 60) } else { format!("{elapsed}s") };
        format!("[Turn {}/{} | Context {}/{} | Cost ${:.4} | Time {}]",
            self.turn, self.max_turns, fmt_commas(self.context_tokens), fmt_commas(self.context_limit), self.cost_usd, time_str)
    }
}

fn fmt_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) { out.push(','); }
        out.push(ch);
    }
    out
}
