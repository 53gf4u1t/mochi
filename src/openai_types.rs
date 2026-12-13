use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    Developer,
    User,
    Assistant,
}

/// Native OpenAI Responses API / OpenResponses typed item (`input` & `output` + JSONL transcripts).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseItem {
    Message {
        role: MessageRole,
        content: String,
    },
    Reasoning {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<Vec<Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: String,
    },
}

impl ResponseItem {
    pub fn developer(content: impl Into<String>) -> Self {
        Self::Message {
            role: MessageRole::Developer,
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::Message {
            role: MessageRole::User,
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::Message {
            role: MessageRole::Assistant,
            content: content.into(),
        }
    }
    pub fn function_call(
        call_id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self::FunctionCall {
            call_id: call_id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }
    pub fn function_call_output(call_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self::FunctionCallOutput {
            call_id: call_id.into(),
            output: output.into(),
        }
    }

    pub fn is_developer(&self) -> bool {
        matches!(
            self,
            Self::Message {
                role: MessageRole::Developer,
                ..
            }
        )
    }
    pub fn is_function_call_output(&self) -> bool {
        matches!(self, Self::FunctionCallOutput { .. })
    }

    pub fn text(&self) -> &str {
        match self {
            Self::Message { content, .. } => content,
            Self::FunctionCallOutput { output, .. } => output,
            Self::FunctionCall { arguments, .. } => arguments,
            Self::Reasoning { .. } => "",
        }
    }

    pub fn estimated_tokens(&self) -> usize {
        let bytes = match self {
            Self::Message { content, .. } => content.len(),
            Self::FunctionCall {
                call_id,
                name,
                arguments,
            } => call_id.len() + name.len() + arguments.len() + 16,
            Self::FunctionCallOutput { call_id, output } => call_id.len() + output.len() + 12,
            Self::Reasoning {
                summary,
                content,
                encrypted_content,
                ..
            } => {
                serde_json::to_string(summary).map(|s| s.len()).unwrap_or(0)
                    + content
                        .as_ref()
                        .and_then(|c| serde_json::to_string(c).ok())
                        .map(|s| s.len())
                        .unwrap_or(0)
                    + encrypted_content.as_deref().map(str::len).unwrap_or(0)
            }
        };
        bytes.div_ceil(4) + 8
    }
}

/// Flattened OpenAI Responses API function tool definition (`strict: true`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub strict: bool,
}

impl ToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self {
            kind: "function".into(),
            name: name.into(),
            description: description.into(),
            parameters,
            strict: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl Serialize for ToolChoice {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::None => s.serialize_str("none"),
            Self::Required => s.serialize_str("required"),
            Self::Named(name) => serde_json::json!({"type": "function", "name": name}).serialize(s),
        }
    }
}

pub type TextDeltaCallback = std::sync::Arc<dyn Fn(&str) + Send + Sync>;

#[derive(Clone)]
pub struct ResponseRequest<'a> {
    pub model: &'a str,
    pub instructions: Option<&'a str>,
    pub input: &'a [ResponseItem],
    pub tools: &'a [ToolDefinition],
    pub tool_choice: Option<ToolChoice>,
    pub max_output_tokens: Option<u32>,
    pub session_id: Option<&'a str>,
    pub on_text_delta: Option<TextDeltaCallback>,
}

impl std::fmt::Debug for ResponseRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseRequest")
            .field("model", &self.model)
            .field("instructions", &self.instructions)
            .field("input_len", &self.input.len())
            .field("tools_len", &self.tools.len())
            .field("tool_choice", &self.tool_choice)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("session_id", &self.session_id)
            .field("on_text_delta", &self.on_text_delta.is_some())
            .finish()
    }
}

impl<'a> ResponseRequest<'a> {
    pub fn new(model: &'a str, input: &'a [ResponseItem]) -> Self {
        Self {
            model,
            instructions: None,
            input,
            tools: &[],
            tool_choice: None,
            max_output_tokens: None,
            session_id: None,
            on_text_delta: None,
        }
    }
    pub fn with_on_text_delta(mut self, cb: TextDeltaCallback) -> Self {
        self.on_text_delta = Some(cb);
        self
    }
    pub fn with_instructions(mut self, instructions: &'a str) -> Self {
        self.instructions = Some(instructions);
        self
    }
    pub fn with_tools(mut self, tools: &'a [ToolDefinition], choice: ToolChoice) -> Self {
        self.tools = tools;
        self.tool_choice = Some(choice);
        self
    }
    pub fn with_max_output_tokens(mut self, max: u32) -> Self {
        self.max_output_tokens = Some(max);
        self
    }
    pub fn with_session_id(mut self, session_id: &'a str) -> Self {
        self.session_id = Some(session_id);
        self
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelResponse {
    #[serde(default)]
    pub output: Vec<ResponseItem>,
    pub input_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    pub output_tokens: u32,
    #[serde(default)]
    pub reasoning_tokens: u32,
    pub cost_usd: f64,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete_reason: Option<String>,
}

impl ModelResponse {
    pub fn output_text(&self) -> String {
        let mut parts = Vec::new();
        for item in &self.output {
            if let ResponseItem::Message {
                role: MessageRole::Assistant,
                content,
            } = item
                && !content.is_empty()
            {
                parts.push(content.as_str());
            }
        }
        parts.join("\n")
    }

    pub fn function_calls(&self) -> Vec<(&str, &str, &str)> {
        self.output
            .iter()
            .filter_map(|item| match item {
                ResponseItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                } => Some((call_id.as_str(), name.as_str(), arguments.as_str())),
                _ => None,
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelCaps {
    pub context_length: usize,
    pub supports_cache_write: bool,
    pub supports_cache_read: bool,
    pub supports_tools: bool,
    /// `input_cache_read / prompt` price ratio (e.g. 0.10 = 90% KV cache discount).
    pub cache_read_ratio: f32,
}

impl Default for ModelCaps {
    fn default() -> Self {
        Self {
            context_length: 0,
            supports_cache_write: false,
            supports_cache_read: false,
            supports_tools: false,
            cache_read_ratio: 0.15,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResourceMeter {
    pub turn: usize,
    pub max_turns: usize,
    pub context_tokens: usize,
    pub context_limit: usize,
    pub cost_usd: f64,
    pub cached_tokens: u64,
    started_at: Instant,
}

impl ResourceMeter {
    pub fn new(max_turns: usize, context_limit: usize) -> Self {
        Self {
            turn: 0,
            max_turns,
            context_tokens: 0,
            context_limit,
            cost_usd: 0.0,
            cached_tokens: 0,
            started_at: Instant::now(),
        }
    }
    pub fn add_cost(&mut self, delta: f64) {
        self.cost_usd += delta;
    }
    pub fn add_cached_tokens(&mut self, delta: u32) {
        self.cached_tokens += u64::from(delta);
    }
    pub fn remaining_turns(&self) -> usize {
        if self.max_turns == 0 {
            64
        } else {
            self.max_turns.saturating_sub(self.turn)
        }
    }
    pub fn format(&self) -> String {
        let elapsed = self.started_at.elapsed().as_secs();
        let time_str = if elapsed >= 60 {
            format!("{}m {:02}s", elapsed / 60, elapsed % 60)
        } else {
            format!("{elapsed}s")
        };
        let turn_str = if self.max_turns == 0 {
            format!("Turn {}", self.turn)
        } else {
            format!("Turn {}/{}", self.turn, self.max_turns)
        };
        format!(
            "[{turn_str} | Context {}/{} | Cost ${:.4} | Time {}]",
            fmt_commas(self.context_tokens),
            fmt_commas(self.context_limit),
            self.cost_usd,
            time_str
        )
    }
}

fn fmt_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}
