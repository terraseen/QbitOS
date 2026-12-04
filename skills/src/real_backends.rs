//! Real backends: concrete implementations wired to the QbitOS tool VM and
//! the native cognitive agent.
//!
//! - [`ToolModuleBackend`] — dispatches skill `Tool` steps through the real
//!   [`ToolModule`] (registry + permission-checked VM).
//! - [`NativeAgentBackend`] — dispatches skill `Infer` steps through the
//!   neural engine's [`NativeAgent`], using late binding: the agent is
//!   constructed *after* the skill module (it needs a cognitive context that
//!   itself needs the skill module) and injected afterwards with
//!   [`NativeAgentBackend::set_agent`].

use async_trait::async_trait;
use parking_lot::RwLock;
use std::sync::Arc;
use uuid::Uuid;

use qbitos_memory::SharedEmbeddingModel;
use qbitos_neural_engine::{InferenceRequest, NativeAgent};
use qbitos_tools::{Permission, ToolCall, ToolModule};

use crate::backends::{BackendError, InferenceOutput, InferBackend, ToolBackend};

/// A tool backend that proxies to the real [`ToolModule`].
///
/// Every skill `Tool` step executed through this backend goes through the
/// tool VM's permission check. The backend runs under its own agent identity
/// which is granted a wildcard permission at construction time — the skill
/// module is a trusted kernel-side executor.
pub struct ToolModuleBackend {
    /// The wrapped tool module.
    pub module: Arc<ToolModule>,
    /// The agent identity used for permission checks.
    pub agent: Uuid,
}

impl ToolModuleBackend {
    /// Create a new backend over the given tool module.
    ///
    /// Grants the backend's agent a wildcard (`*`/`*`) permission so skill
    /// steps can dispatch to any registered tool.
    #[must_use]
    pub fn new(module: Arc<ToolModule>) -> Self {
        let agent = Uuid::new_v4();
        module.grant(agent, Permission::new("*", "*"));
        Self { module, agent }
    }

    /// List the tools available in the underlying tool registry.
    #[must_use]
    pub fn list_tools(&self) -> Vec<String> {
        self.module.vm.registry().list()
    }
}

impl std::fmt::Debug for ToolModuleBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolModuleBackend")
            .field("agent", &self.agent)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl ToolBackend for ToolModuleBackend {
    async fn call(&self, tool: &str, args: &serde_json::Value) -> Result<serde_json::Value, BackendError> {
        let call = ToolCall::new(tool, args.clone(), self.agent);
        let output = self.module.vm.dispatch(call).await.map_err(|e| {
            tracing::warn!(target: "qbitos.skills.tool_backend", tool, error = %e, "tool dispatch failed");
            BackendError::Execution(e.to_string())
        })?;
        if output.success {
            Ok(output.output)
        } else {
            Err(BackendError::Execution(
                output.error.unwrap_or_else(|| "tool reported failure".into()),
            ))
        }
    }

    fn list_tools(&self) -> Vec<String> {
        ToolModuleBackend::list_tools(self)
    }
}

/// An infer backend that dispatches to the neural engine's [`NativeAgent`].
///
/// The agent is *late-bound*: [`NativeAgentBackend::empty`] constructs the
/// backend without an agent (skill construction happens before the agent
/// exists), and [`NativeAgentBackend::set_agent`] injects it once the
/// cognitive context is wired. Until an agent is bound, `infer` returns a
/// marker stub response with zero confidence.
pub struct NativeAgentBackend {
    /// The late-bound native agent.
    agent: RwLock<Option<Arc<NativeAgent>>>,
    /// The shared embedding model (available for query embeddings).
    pub embedder: SharedEmbeddingModel,
    /// The embedding dimension the embedder produces.
    pub embedding_dim: usize,
}

impl NativeAgentBackend {
    /// Create an empty backend with no agent bound yet.
    #[must_use]
    pub fn empty(embedder: SharedEmbeddingModel, embedding_dim: usize) -> Self {
        Self {
            agent: RwLock::new(None),
            embedder,
            embedding_dim,
        }
    }

    /// Late-bind the native agent. Called once the cognitive context (and
    /// therefore the agent) exists.
    pub fn set_agent(&self, agent: Arc<NativeAgent>) {
        *self.agent.write() = Some(agent);
    }

    /// Returns `true` if a native agent is bound.
    #[must_use]
    pub fn is_bound(&self) -> bool {
        self.agent.read().is_some()
    }
}

impl std::fmt::Debug for NativeAgentBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeAgentBackend")
            .field("bound", &self.is_bound())
            .field("embedding_dim", &self.embedding_dim)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl InferBackend for NativeAgentBackend {
    async fn infer(&self, prompt: &str, _context: &serde_json::Value) -> InferenceOutput {
        // Clone the Arc out of the lock so the guard is never held across
        // an await point.
        let agent = self.agent.read().clone();
        let Some(agent) = agent else {
            tracing::warn!(target: "qbitos.skills.infer_backend", "no native agent bound yet");
            return InferenceOutput::new(
                format!("[native-agent-stub] no agent bound for prompt: {prompt}"),
                0.0,
            );
        };
        let request = InferenceRequest {
            prompt: prompt.to_string(),
            ..InferenceRequest::default()
        };
        let response = agent.compose_response(&request).await;
        InferenceOutput::new(response.text, response.confidence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qbitos_memory::{EmbeddingModelStub, MemoryFabric};

    fn tool_module() -> Arc<ToolModule> {
        Arc::new(ToolModule::new().with_builtin_tools())
    }

    fn empty_backend() -> NativeAgentBackend {
        let embedder: SharedEmbeddingModel = Arc::new(EmbeddingModelStub::new(64));
        NativeAgentBackend::empty(embedder, 64)
    }

    #[tokio::test]
    async fn unbound_backend_returns_stub_marker() {
        let backend = empty_backend();
        assert!(!backend.is_bound());
        let output = backend.infer("hello", &serde_json::json!({})).await;
        assert!(output.text.contains("[native-agent-stub]"));
        assert_eq!(output.confidence, 0.0);
    }

    #[tokio::test]
    async fn tool_backend_lists_builtin_tools() {
        let backend = ToolModuleBackend::new(tool_module());
        let tools = backend.list_tools();
        assert!(tools.iter().any(|t| t.contains("calculator")), "tools: {tools:?}");
        assert!(tools.iter().any(|t| t.contains("filesystem")));
    }

    #[tokio::test]
    async fn tool_backend_dispatches_calculator() {
        let backend = ToolModuleBackend::new(tool_module());
        let result = backend
            .call("calculator", &serde_json::json!({"expression": "2 + 3 * 4"}))
            .await
            .expect("calculator call should succeed");
        assert!(result.to_string().contains("14"), "result: {result}");
    }

    #[tokio::test]
    async fn tool_backend_unknown_tool_fails() {
        let backend = ToolModuleBackend::new(tool_module());
        let result = backend.call("does_not_exist", &serde_json::json!({})).await;
        assert!(result.is_err());
    }

    #[test]
    fn embedder_and_dim_are_exposed() {
        let memory = MemoryFabric::with_deterministic_embeddings(64);
        let backend = NativeAgentBackend::empty(Arc::clone(&memory.embedder), 64);
        assert_eq!(backend.embedding_dim, 64);
        assert!(!backend.is_bound());
    }
}
