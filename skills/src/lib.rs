//! QbitOS Skills — the skill genome subsystem.
//!
//! A "skill" is a reusable, parameterized procedure that the cognitive kernel
//! can invoke to accomplish a goal. Skills are composed of ordered steps
//! (Read → Infer → Tool → Verify → Return) and tracked with confidence
//! scores that update after each execution.
//!
//! # Architecture
//!
//! - [`SkillModule`] — top-level handle, wires together the registry,
//!   generator, optimizer, and executor.
//! - [`SkillRegistry`] — stores skills, tracks execution stats, recomputes
//!   confidence with a Beta(2,2) prior.
//! - [`Skill`] — a named procedure with ordered [`SkillStep`]s, tags, and
//!   success criteria.
//! - [`SkillExecutor`] — runs a skill's steps in sequence.
//! - [`SkillGenerator`] — synthesizes new skills from templates.
//! - [`SkillOptimizer`] — prunes low-performing skills, suggests improvements.
//! - [`ToolBackend`] / [`InferBackend`] — traits the executor calls into.
//!
//! With the `real-backends` feature, the module can be wired to the real
//! QbitOS tool VM ([`ToolModuleBackend`]) and native cognitive agent
//! ([`NativeAgentBackend`]) instead of noop backends.

#![cfg_attr(not(test), warn(clippy::pedantic))]
#![warn(missing_docs)]
#![allow(
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::new_without_default,
    missing_docs
)]

pub mod backends;
pub mod composition;
pub mod executor;
pub mod generator;
pub mod optimizer;
pub mod registry;
pub mod signatures;

#[cfg(feature = "real-backends")]
pub mod real_backends;

pub use backends::{
    InferenceOutput, InferBackend, NoopInferBackend, NoopToolBackend, ToolBackend,
};
pub use composition::{PipelineResult, PipelineStep, SkillPipeline};
pub use executor::{ExecutionReport, SkillExecutor};
pub use generator::{GeneratedSkill, SkillGenerator};
pub use optimizer::{OptimizationResult, SkillOptimizer};
pub use registry::{Skill, SkillId, SkillRegistry, SkillStep, StepKind};

#[cfg(feature = "real-backends")]
pub use real_backends::{NativeAgentBackend, ToolModuleBackend};

use std::sync::Arc;

/// Top-level handle for the skills subsystem.
pub struct SkillModule {
    /// The skill registry (shared, thread-safe).
    pub registry: Arc<SkillRegistry>,
    /// The episodic memory (for recording execution outcomes).
    pub episodic: Arc<qbitos_memory::EpisodicMemory>,
    /// The optimizer (audits and prunes the registry).
    pub optimizer: SkillOptimizer,
    /// The executor (runs skills against the backends below).
    pub executor: SkillExecutor,
    /// The tool backend used for `Tool` steps.
    pub tool: backends::SharedToolBackend,
    /// The inference backend used for `Infer` steps.
    pub infer: backends::SharedInferBackend,
}

impl SkillModule {
    /// Create a new skill module wired to the given memory and backends.
    pub fn new(
        episodic: Arc<qbitos_memory::EpisodicMemory>,
        tool: backends::SharedToolBackend,
        infer: backends::SharedInferBackend,
    ) -> Self {
        Self {
            registry: Arc::new(SkillRegistry::new()),
            episodic,
            optimizer: SkillOptimizer::new(),
            executor: SkillExecutor::new(),
            tool,
            infer,
        }
    }

    /// Create a new skill module with the given memory and noop backends.
    pub fn with_noop_backends(episodic: Arc<qbitos_memory::EpisodicMemory>) -> Self {
        Self::new(episodic, Arc::new(NoopToolBackend::new()), Arc::new(NoopInferBackend::new()))
    }

    /// Get a reference to the registry.
    #[must_use]
    pub fn registry(&self) -> &SkillRegistry {
        &self.registry
    }

    /// Number of registered skills.
    #[must_use]
    pub fn len(&self) -> usize {
        self.registry.len()
    }

    /// Returns `true` if no skills are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.registry.is_empty()
    }

    /// List all registered skills.
    #[must_use]
    pub fn list(&self) -> Vec<Skill> {
        self.registry.list()
    }

    /// Execute a skill by ID through this module's backends.
    ///
    /// This is the one-call path used by the service layer; it runs the
    /// skill's steps through the executor and records the outcome in the
    /// registry.
    pub async fn execute(&self, skill_id: SkillId, input: serde_json::Value) -> ExecutionReport {
        self.executor
            .execute(skill_id, input, &self.registry, self.tool.as_ref(), self.infer.as_ref())
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qbitos_memory::{EmbeddingModelStub, SharedEmbeddingModel};

    fn test_memory() -> Arc<qbitos_memory::EpisodicMemory> {
        let embedder: SharedEmbeddingModel = Arc::new(EmbeddingModelStub::new(64));
        Arc::new(qbitos_memory::EpisodicMemory::new(embedder))
    }

    #[test]
    fn with_noop_backends_wires_registry_and_optimizer() {
        let module = SkillModule::with_noop_backends(test_memory());
        assert!(module.is_empty());
        assert_eq!(module.len(), 0);
        assert!(module.list().is_empty());
        assert!(module.tool.list_tools().iter().any(|t| t == "noop"));
    }

    #[tokio::test]
    async fn execute_runs_skill_through_backends() {
        use registry::{Skill, SkillStep, StepKind};

        let module = SkillModule::with_noop_backends(test_memory());
        let mut skill = Skill::new("test", "test skill");
        skill.add_step(SkillStep::new("infer", StepKind::Infer, serde_json::json!({"prompt": "hi"})));
        skill.add_step(SkillStep::new("return", StepKind::Return, serde_json::json!({})));
        let id = module.registry.register(skill);

        let report = module.execute(id, serde_json::json!({})).await;
        assert!(report.status.is_success(), "report: {report:?}");
        assert_eq!(report.steps.len(), 2);
        // The noop infer backend leaves its marker in the context.
        assert!(report.context.get("inference").and_then(|v| v.as_str()).unwrap_or("").contains("[noop-infer]"));
        // Execution stats were recorded.
        let updated = module.registry.get(id).unwrap();
        assert_eq!(updated.execution_count, 1);
        assert_eq!(updated.success_count, 1);
    }
}
