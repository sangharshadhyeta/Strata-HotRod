<p align="center"><i>A system which rewires the model around the way you use it.</i></p>

<p align="center"><img src="docs/media/hotrod-hero.gif" width="380" alt="Strata Hot Rod: the Strata hexagon in fire and ice"></p>

<h1 align="center">Strata-HotRod</h1>

# QDH
## Unified Adaptive Expert Architecture, Predictive Execution and Outcome-Driven Recursive Self-Improvement

**Technical Architecture and Research Proposal**

**Version:** 0.6 (14 Dec 2026; v0.5 text below unchanged except Phase 2)  
**Status:** Consolidated architecture proposal  
**Host:** Qwen4-35B-A3B (fully loaded, does the work)  
**Expert donor:** Qwen3.8-Flash-Next (QFN): experts read on demand, never fully loaded  
**Planned successor host:** Qwen4 Air  
**Execution engine:** Strata-HotRod  
**Core design objective:** One unified, adaptive and continuously evolving model capable of improving its own capabilities through observed outcomes and recursive self-improvement.

---

## Revision 0.6 (14 Dec 2026)

- **The roles are reversed against v0.5:** the 35B is the host and runs fully loaded at its own speed; some of its routed
  picks are served by QFN experts read on demand from QFN's pack. QFN is never fully loaded. The aim: *the 35B's speed,
  with QFN's quality where it is required.*
- **Neither model's weights are modified.** The maps between the two models' spaces, the layer pairing, the mask and the
  escalation set are small learned side files, versioned and switchable off with one flag.
- **The mask selects the experts that are not required** over the combined pool (the 35B's experts and the mapped QFN
  experts). The RCO (§11) and GSQ (§10) components already exist in the engine as its stand-in selection - the per-pick
  weight x gap rule, the per-layer budget allocation, the harm-ranked mask learner and the per-pair output fit - and
  Phase 2 extends those to the QFN experts rather than adding a second selector. Learned from the user's own traffic.
- Where v0.5 below says "host" for QFN and "donor" for the 35B, read the roles of this revision. Phase 2 (§37) is
  replaced; the plan and its stop/go bars are in [docs/PLAN-qdh-phase2.md](docs/PLAN-qdh-phase2.md).

---

# Part I — Vision and Architectural Principles

## 1. Executive Summary

QDH is conceived as a unified adaptive expert architecture that combines the general intelligence of a host model with a functionally engineered expert pool, adaptive computation, unified predictive routing and intelligent expert execution.

It is not an orchestration of multiple models. It is one model, with one unified expert pool and one evolving weight space.

The initial host will be Qwen3.8-Flash-Next (QFN). Qwen4 Air is intended to become the successor host when its architecture, weights and compatibility have been verified.

Qwen4-35B-A3B serves as a capability donor. Its generic and broadly useful experts will form an important foundation of QDH's expert pool. These experts will be functionally aligned, adapted and optimised towards the capability levels required by the host. Where a donor expert cannot achieve the necessary capability, it may be supplemented or replaced by an appropriately adapted host-derived expert.

The architecture introduces the following principal systems:

1. **Unified Expert Architecture:** A single pool of functionally compatible experts from multiple sources.
2. **Unified Predictive Routing (UPR):** One routing intelligence coordinating future route planning and committed expert selection.
3. **Expert Intelligence and Consolidation Engine (EICE):** Offline expert profiling, alignment, transformation, consolidation and validation.
4. **Stand-in Affinity Optimisation (SAO):** Optimisation of generic experts as high-quality substitutes for frequently requested experts.
5. **Strata-HotRod:** The native inference and execution engine, retaining its dynamic expert residency, caching, streaming, prefetching and stand-in mechanisms.
6. **Continuous Intelligence and Weight Evolution:** A learning architecture that identifies weaknesses, experiments with corrections and evolves the model's live weights.
7. **Outcome-Driven Recursive Self-Improvement (OD-RSI):** The overarching process through which QDH improves its capabilities and its ability to improve itself.

The central ambition is to build a model that does not merely use its existing intelligence more efficiently. It should be capable of identifying where its intelligence is insufficient, discovering ways to improve it, validating those improvements and incorporating them into its own evolving architecture.

## 2. Foundational Design Principles

QDH will follow these principles:

- One logical model, not a collection of independent models.
- One unified and addressable expert pool.
- Functional compatibility rather than permanent source-based expert classification.
- Adaptive computation based on the difficulty and requirements of each task.
- Unified predictive and committed routing.
- Dynamic expert residency managed by HotRod.
- Expert consolidation and transformation through weight-space engineering.
- Continuous learning from execution outcomes.
- Controlled live weight evolution.
- No dependency on running an external LLM for self-improvement.
- Objective verification wherever possible.
- Preservation of previously acquired capabilities during evolution.

### 2.1 One model, multiple sources of capability

The fact that experts originate from different models does not mean those models remain separate at runtime.

Their source provenance is retained as metadata for research, diagnostics and reproducibility. Runtime execution treats them as members of one compatible expert pool.

The host supplies the shared model structure, including the backbone, embeddings, attention, residual stream and decoder architecture. The unified expert pool supplies specialised computational capabilities within that structure.

### 2.2 One evolving model

QDH will have one logical deployed identity and one continuously evolving weight space.

Temporary candidate tensors, staging buffers, checkpoints and transactional updates are permitted as internal mechanisms for safe evolution. They do not constitute separate deployed models.

---

# Part II — Unified Expert Architecture

## 3. Host Model and Capability Donors

### 3.1 Initial host: Qwen3.8-Flash-Next

QFN provides the initial host architecture and the structural foundation for QDH.

Its responsibilities include:

- Shared backbone computation.
- Attention and residual processing.
- Embedding and decoder operations.
- Host-compatible routing interfaces.
- Integration with the unified expert pool.

The host provides the common computational structure into which adapted experts are integrated.

### 3.2 Successor host: Qwen4 Air

Qwen4 Air is planned as the successor host.

The migration must be based on verified compatibility rather than assuming that the successor shares all architectural properties with QFN.

The transition must examine:

- Layer and expert structure.
- Expert tensor dimensions.
- Attention and residual architecture.
- Router dimensions and behaviour.
- Tokenisation and embedding compatibility.
- Weight mapping and layer correspondence.
- Kernel and inference-engine compatibility.
- Expert execution and cache requirements.

The objective is to preserve the unified expert engineering methodology and migrate its host-dependent components.

### 3.3 Qwen4-35B-A3B as capability donor

Qwen4-35B-A3B is a capability donor rather than a second runtime model.

Its experts are intended to provide a strong foundation of generic capabilities.

The engineering objective is to adapt these generic experts towards the functional capability of the corresponding host experts.

Where a donor expert is insufficient, a host-derived expert can be used to supplement or replace it.

This should be determined through measured capability and compatibility rather than source identity.

## 4. Unified Expert Pool

The unified expert pool will contain:

- Host-native experts.
- 35B-derived generic experts.
- Functionally consolidated experts.
- Additional non-generic experts.
- Highly specialised experts.
- Adapted and replacement experts generated through continuous evolution.

All experts must be compatible with the host's execution requirements.

This requires compatible:

- Tensor dimensions.
- Weight layouts.
- Layer correspondence.
- Numerical formats.
- Kernel interfaces.
- Expert indexing and addressing.

Source provenance will remain available for diagnostics and future retraining, but must not determine runtime placement or routing.

### 4.1 Expert roles

| Expert category | Intended functional role |
|---|---|
| 35B-derived generic experts | Broad capability and frequent stand-in candidates |
| Host-native experts | Host-specific and complementary capabilities |
| Consolidated experts | Combined capabilities from compatible source experts |
| Additional non-generic experts | Capabilities not adequately represented by generic experts |
| Specialist experts | Narrow, high-value capabilities for particular task classes |
| Evolved experts | Experts improved through QDH's learning and weight evolution process |

The categories describe functional origins and roles. They are not rigid runtime placement classes.

## 5. The 35B-Derived Generic Expert Strategy

The 35B-derived generic experts should become the principal source of broad, frequent stand-in candidates.

The objective is not simply to retain the original donor weights. They should be trained and transformed to reach the functional capability expected from the host's experts.

This process should include:

1. Identifying corresponding functional capabilities.
2. Measuring similarities and differences.
3. Aligning compatible representations.
4. Transforming or adapting weights.
5. Testing functional substitution.
6. Improving expert capability through targeted training.
7. Replacing or supplementing inadequate experts where necessary.

The resulting generic experts should be capable of handling a broad range of requests with minimal quality degradation.

They are candidates for frequent use and substitution, but their actual residency remains HotRod's decision.

## 6. Adaptive Compute

QDH should not apply the same computational effort to every token or task.

An adaptive compute controller should determine the required level of computation based on:

- Task complexity.
- Uncertainty.
- Reasoning requirements.
- Expert availability.
- Expected benefit of additional computation.
- Quality requirements.
- Latency and resource constraints.

Two broad operational objectives are envisaged:

**Compact mode:** Approximately 3B active parameters as an initial design target, seeking broad capability comparable to the 35B-A3B donor's effective capability while using substantially less active computation.

**Full mode:** Access to the broader host and expert capabilities when the task requires greater depth, precision or specialisation.

These are target operating profiles, not fixed parameter counts or hard-coded expert selections. Actual active computation must be measured and validated.

Total resident weights, active parameters and experts executed for a particular operation are separate quantities.

---

# Part III — Expert Intelligence and Weight-Space Engineering

## 7. Expert Intelligence and Consolidation Engine (EICE)

EICE is the offline expert engineering subsystem.

Its purpose is to transform a collection of experts from different sources into a coherent and functionally optimised expert pool.

EICE should be capable of:

- Expert extraction and profiling.
- Functional similarity analysis.
- Redundancy and complementarity detection.
- Representation and weight alignment.
- Candidate expert transformation.
- Expert consolidation.
- Expert capability adaptation.
- Candidate selection and removal.
- Validation and registry management.

EICE performs research and training operations. It is not an inference-time consolidation system.

## 8. Functional Similarity and Capability Analysis

Expert similarity must not be determined solely through weight-space distance.

Two experts may have similar weights but perform different functions. Conversely, two experts with different weight configurations may provide similar functional outputs.

The analysis should include:

- Shared calibration inputs.
- Router activation and routing overlap.
- Intermediate activation patterns.
- Expert output comparisons.
- Logit differences.
- Functional task performance.
- Ablation and substitution tests.
- Complementarity and redundancy measurements.

Calibration should cover relevant domains, including:

- Coding.
- Mathematics.
- General reasoning.
- Language understanding.
- Long-context processing.
- Tool use and agentic tasks.
- Multilingual tasks.
- Multimodal capabilities, where included in scope.

Held-out evaluation data must be used to prevent calibration overfitting.

Similarity is evidence of potential compatibility, not proof of substitutability.

## 9. Weight-Space Engineering

QDH will use weight-space engineering to adapt experts rather than treating expert optimisation as a quantisation-only exercise.

Potential operations include:

- Neuron and channel permutation alignment.
- Representation alignment.
- Layer correspondence.
- Weight interpolation.
- Compatible weight merging.
- Expert transformations.
- Distillation and refinement.
- Targeted expert fine-tuning.
- Functional replacement and consolidation.

Naïve averaging of independently trained weights must be avoided where representations are not aligned.

The objective is to create functionally compatible experts that preserve or improve their intended capabilities.

## 10. GSQ-Inspired Optimisation

GSQ-inspired methods will be investigated for optimisation of expert transformations and parameter assignments.

Gumbel-Softmax-style approaches may be explored for:

- Differentiable expert assignment.
- Candidate parameter selection.
- Transformation choices.
- Consolidation decisions.
- Search over alternative expert configurations.

This is a proposed extension of GSQ-inspired optimisation, not an assumption that the original GSQ method already performs expert merging.

## 11. RCO-Inspired Expert Selection

RCO-inspired optimisation can help determine which experts are necessary under parameter and computation constraints.

The objective is to minimise capability degradation while reducing unnecessary expert complexity.

A representative objective is to minimise divergence from a reference model's output distribution, such as KL divergence, subject to resource constraints.

RCO-style selection does not itself generate merged experts. Candidate consolidated experts must first be created through separate transformations or training operations.

## 12. Integrated EICE Pipeline

```text
             SOURCE EXPERT EXTRACTION
                       |
                       v
             FUNCTIONAL PROFILING
                       |
                       v
           SIMILARITY / REDUNDANCY /
             COMPLEMENTARITY ANALYSIS
                       |
                       v
               REPRESENTATION
                  ALIGNMENT
                       |
                       v
             CANDIDATE TRANSFORMATION
              AND CONSOLIDATION
                       |
                       v
            RCO-INSPIRED SELECTION
                       |
                       v
             CAPABILITY ADAPTATION
                       |
                       v
             INDEPENDENT VALIDATION
                       |
                       v
              UNIFIED EXPERT POOL
                       |
                       v
                EXPERT REGISTRY
```

The registry should preserve expert identity, source provenance, layer mapping, functional profile, validation results and compatibility information.

---

# Part IV — Unified Predictive Routing

## 13. Unified Predictive Routing (UPR)

UPR is a core architectural component.

The routing system must not be divided into two independent authorities, one choosing experts and another independently predicting them.

Predictive route planning and committed routing must be coordinated by one routing intelligence.

### 13.1 Two stages of one routing process

**Predictive route planning**

UPR estimates likely future expert requirements and creates provisional route plans.

These plans allow HotRod to prepare expert residency, prefetching and resource availability.

**Committed routing**

When the actual hidden state becomes available, UPR makes the authoritative expert selection for the current computation.

The actual router decision remains authoritative.

### 13.2 Continuous route revision

Future predictions cannot be immutable because autoregressive hidden states evolve.

UPR must continuously reassess and revise future route plans as new information becomes available.

The route plan is therefore provisional, while committed routing remains based on the actual computation state.

### 13.3 UPR objectives

UPR should optimise:

- Current routing accuracy.
- Future routing prediction accuracy.
- Prefetch usefulness.
- Routing stability.
- Latency.
- Resource utilisation.
- Task quality.
- Robustness to unexpected routing changes.

It should encourage predictable routing where useful without forcing deterministic expert schedules.

## 14. UPR and HotRod Relationship

HotRod should not maintain a second authoritative model-routing system.

It should consume UPR's provisional plans and committed expert requirements.

HotRod remains responsible for:

- Resource availability.
- Expert residency.
- Prefetching.
- Expert loading and streaming.
- Cache management.
- Stand-in evaluation.
- Execution scheduling.

HotRod may retain subordinate scheduling and loading heuristics, but they must operate in coordination with UPR rather than independently deciding model routing.

Existing HotRod predictor functionality must be examined to determine whether it should be integrated into UPR, retained as a subordinate component or replaced by routing-native prediction.

The QDH routing system must be trained and profiled using QDH's own routing behaviour. A predictor trained on QFN must not be assumed to work correctly after major routing or host changes.

---

# Part V — Stand-In Affinity Optimisation

## 15. SAO

Stand-in Affinity Optimisation (SAO) is responsible for improving the ability of generic experts to substitute for more specific requested experts.

The 35B-derived generic experts are the primary candidates for this role.

SAO should identify which generic experts can approximate the outputs of frequently requested experts under different hidden-state and task conditions.

It should optimise:

- Functional compatibility.
- Output similarity.
- Logit deviation.
- Router-weighted substitution error.
- Task-level quality.
- Substitution robustness across calibration distributions.

The objective is to make generic experts useful substitutes without introducing unacceptable quality degradation.

### 15.1 Stand-in optimisation process

```text
         REQUESTED EXPERT
                 |
                 v
       IDENTIFY CANDIDATE
        GENERIC EXPERTS
                 |
                 v
       MEASURE FUNCTIONAL
          COMPATIBILITY
                 |
                 v
        TEST SUBSTITUTION
            QUALITY
                 |
                 v
       OPTIMISE GENERIC
        EXPERT CAPABILITY
                 |
                 v
        VALIDATE ACROSS
         TASK CLASSES
                 |
                 v
       REGISTER STAND-IN
         COMPATIBILITY
```

SAO is an expert-training and optimisation process. HotRod remains responsible for applying its runtime stand-in policy.

---

# Part VI — Strata-HotRod Integration

## 16. HotRod as the Native Execution Engine

Strata-HotRod is the execution engine for QDH.

The objective is to make QDH compatible with HotRod's existing inference architecture rather than replacing its execution and residency mechanisms.

HotRod's existing capabilities include:

- GPU/RAM/SSD expert residency.
- Intelligent expert caching.
- Dynamic placement.
- Expert streaming.
- Swap rounds.
- Learned look-ahead prediction.
- Historical routing profiles.
- Stand-in substitution.
- Resource-aware loading and scheduling.
- Looper execution and related runtime facilities.

These mechanisms should be retained wherever compatible.

The actual implementation must be inspected before deciding whether modifications are required. Documentation and code paths should be reconciled, especially where older documentation describes different residency arrangements.

## 17. Dynamic Expert Residency

QDH must not hard-code expert placement according to source identity.

For example, it must not prescribe that all 35B-derived experts belong in VRAM or that all host-derived experts belong in RAM.

HotRod should decide actual placement according to:

- Usage frequency.
- Predicted future demand.
- Expert utility.
- Memory availability.
- Cache pressure.
- Execution cost.
- Stand-in availability.
- Historical routing behaviour.

The intended functional pattern is:

- Broad and frequently useful generic experts become strong residency candidates.
- Additional non-generic experts remain available through RAM when appropriate.
- Highly specialised experts can be retrieved from SSD when required.

These are expected workload outcomes, not fixed placement rules.

## 18. Dynamic Residency and Stand-In Execution

```text
                 UPR
                  |
                  v
          COMMITTED ROUTE
                  |
                  v
         REQUESTED EXPERT ID
                  |
                  v
          HOTROD EXECUTION
                  |
          +-------+-------+
          |               |
          v               v
    EXPERT RESIDENT    NOT RESIDENT
          |               |
          |               v
          |        CHECK STAND-IN
          |        COMPATIBILITY
          |               |
          |        +------+------+
          |        |             |
          |        v             v
          |   ACCEPTABLE     UNACCEPTABLE
          |    STAND-IN       STAND-IN
          |        |             |
          |        v             v
          |   EXECUTE       LOAD / STREAM
          |   STAND-IN      REQUESTED EXPERT
          |        |             |
          +--------+-------------+
                   |
                   v
             EXPERT OUTPUT
                   |
                   v
             CONTINUE MODEL
```

The requested expert identity and actual executed expert identity should remain distinguishable in the execution trace.

This is important for learning, routing analysis and placement optimisation.

## 19. HotRod Compatibility Requirements

QDH should preserve HotRod's assumptions wherever possible:

- Stable per-layer expert indexing.
- Host-compatible tensor layouts.
- Compatible expert dimensions and execution kernels.
- Addressable unified expert pool.
- Router outputs compatible with the execution interface.
- Predictable expert metadata.
- Actual routing trace availability.
- Cache invalidation and reload support.

Potential code changes should initially be limited to the model loader, expert indexing and layout, predictor integration, metadata registry and weight-update interfaces.

The exact change set must be established by inspecting the current codebase.

## 20. Runtime and Learning Separation

EICE and OD-RSI operate as training and improvement systems.

HotRod remains the inference-time execution engine.

EICE must not perform expert consolidation on every inference request. OD-RSI may schedule background experiments and validated updates, but HotRod should continue to execute the current live expert pool.

This separation keeps inference efficient while allowing continuous evolution.

---

# Part VII — Continuous Intelligence and Weight Evolution

## 21. Continuous Intelligence and Weight Evolution

QDH should be capable of evolving its own weights while remaining one logical deployed model.

This requires distinguishing three levels of adaptation:

1. **Live routing adaptation:** Change expert selection and compute allocation without changing expert weights.
2. **Live expert adaptation:** Change selected expert weights, preferably using targeted and efficient updates.
3. **Weight-space evolution:** Align, transform, consolidate, replace or substantially adapt expert weights.

The third level is more computationally expensive and should be performed through controlled background processes.

## 22. Live Weight Evolution Engine

The Live Weight Evolution Engine manages the safe incorporation of validated weight changes.

A proposed update should pass through:

1. Candidate tensor preparation.
2. Evaluation and regression testing.
3. Safe execution boundary identification.
4. Atomic activation of the affected expert parameters.
5. HotRod cache invalidation or reload.
6. Post-update monitoring.
7. Rollback if unacceptable degradation occurs.

Other experts should continue operating while an individual expert is being updated, subject to safe consistency requirements.

Each inference operation must see a coherent parameter state. The runtime must prevent partially applied updates or stale cached expert copies from producing inconsistent results.

The system should preserve recovery checkpoints and update provenance.

## 23. One Logical Model, Not Multiple Deployed Versions

The architecture explicitly rejects a requirement to operate separate production models for candidate and incumbent inference.

Candidate weights can be prepared and evaluated using temporary internal buffers or offline execution. Once validated, they become part of the one evolving QDH model.

This satisfies the single-model design objective without sacrificing safe updates.

The initial evolution priority should be expert-level adaptation, routing and stand-in optimisation. Host-backbone changes should be approached more cautiously because they can affect the entire model.

---

# Part VIII — Outcome-Driven Recursive Self-Improvement

## 24. The RSI Objective

QDH should not depend on another LLM to identify its weaknesses or propose every correction.

It should use its own intelligence to:

- Observe its behaviour.
- Discover performance gaps.
- Diagnose failures.
- Generate hypotheses.
- Design experiments.
- Evaluate results.
- Improve its own weights and routing.
- Improve the processes through which it learns.

This is the foundation of Outcome-Driven Recursive Self-Improvement (OD-RSI).

The distinction between self-improvement and unbounded RSI must remain explicit.

Operational and capability self-improvement are achievable engineering objectives. Unbounded or accelerating intelligence growth is an open research problem and cannot be guaranteed by the architecture alone.

## 25. Outcome-Based Learning

The principal source of learning should be observable consequences.

Potential sources include:

| Source | Learning signal |
|---|---|
| Code execution | Compilation, runtime behaviour and test results |
| Mathematical computation | Numerical and symbolic verification |
| Tool execution | Success or failure of actual operations |
| Predictions | Comparison against later observations |
| Simulations | Measured outcomes |
| Expert execution traces | Contribution of particular experts and routes |
| Longitudinal performance | Whether earlier improvements continue to work |
| Adversarial testing | Weaknesses exposed through counterexamples |

External human feedback may be incorporated when available, but must not be a prerequisite for normal self-improvement.

No external LLM is required.

## 26. Self-Experimentation

QDH should generate alternative strategies and test them against common evaluation criteria.

Possible experiments include:

- Alternative reasoning approaches.
- Different expert combinations.
- Router parameter changes.
- Alternative stand-in candidates.
- Expert weight transformations.
- Different compute allocations.
- Alternative expert consolidation strategies.
- Improved evaluation and training procedures.

QDH should retain successful experiments and learn from unsuccessful ones.

An experiment that fails is still useful if it produces reliable evidence about a capability limitation or an ineffective optimisation strategy.

## 27. Internal Competition and Self-Play

QDH can explore competing solutions through different reasoning trajectories and expert configurations.

It does not need multiple deployed LLMs.

However, different trajectories from the same model do not provide fully independent intelligence. They can share the same blind spots.

Self-play is therefore a method for generating candidate solutions and exploring alternatives, not a substitute for verification.

## 28. Persistent Experience Repository

QDH requires a persistent experience repository that records:

- Task context.
- Initial approach.
- Execution traces.
- Requested and executed experts.
- Outcome.
- Failure diagnosis.
- Hypothesis.
- Experiment.
- Verification.
- Resulting learning changes.

This repository should become a source of training material for QDH.

Experience storage alone does not create capability. Recorded outcomes must eventually influence model weights, routing parameters, training objectives or compute policies.

## 29. Causal Intelligence and Diagnosis Engine

CIDE identifies the underlying cause of underperformance.

It must distinguish:

| Failure source | Appropriate correction |
|---|---|
| Routing error | Improve UPR |
| Poor stand-in substitution | Improve SAO and stand-in compatibility |
| Weak expert capability | Adapt or replace the expert through EICE |
| Expert redundancy | Consolidation and selection |
| Insufficient compute | Improve adaptive compute |
| Host reasoning limitation | Investigate host-level adaptation |
| Context retention failure | Improve context-related architecture and execution |
| Evaluation weakness | Improve the verification and experiment-design process |

Not every failure should lead to weight modification.

A routing failure should not be treated as an expert capability failure. Similarly, a stand-in substitution error should not automatically trigger backbone retraining.

## 30. Second-Order Self-Improvement

The most important long-term capability is the ability of QDH to improve its own improvement process.

For example:

1. QDH identifies a weak expert.
2. It experiments with weight transformations.
3. It evaluates the candidate transformations.
4. It discovers that its evaluation method misses certain regressions.
5. It improves the evaluation method.
6. It uses the improved method to optimise experts more effectively.

This is second-order self-improvement.

QDH should progressively improve:

- Failure diagnosis.
- Experiment design.
- Evaluation quality.
- Compute efficiency.
- Learning efficiency.
- Weight-space optimisation.
- Capability retention.
- Generalisation to unseen tasks.

The system is therefore improving both its capabilities and its ability to improve those capabilities.

## 31. OD-RSI Integrated Architecture

```text
                 ONE QDH MODEL
          Unified Experts + UPR + HotRod
                       |
                       v
             OBSERVE EXECUTION OUTCOMES
                       |
                       v
            IDENTIFY PERFORMANCE GAPS
                       |
                       v
                CIDE DIAGNOSIS
                       |
                       v
             FORMULATE HYPOTHESES
                       |
                       v
           SELF-EXPERIMENTATION ENGINE
                       |
                       v
          GENERATE CANDIDATE CORRECTIONS
                       |
                       v
           EICE / SAO / UPR OPTIMISATION
                       |
                       v
             INDEPENDENT EVALUATION
                       |
             +---------+---------+
             |                   |
             v                   v
          FAILURE             SUCCESS
             |                   |
             v                   v
       RECORD EVIDENCE      LIVE WEIGHT
       REFINE HYPOTHESIS    EVOLUTION
             |                   |
             +---------+---------+
                       |
                       v
             MONITOR NEW OUTCOMES
                       |
                       v
             IMPROVE LEARNING PROCESS
                       |
                       v
                    REPEAT
```

---

# Part IX — Frontier Research and RSI Lessons

## 32. Research Context

Frontier laboratories have demonstrated important components of AI-assisted research, automated optimisation and iterative model improvement.

Their published work does not establish fully autonomous, self-sustaining recursive self-improvement. Their systems still depend on varying combinations of multiple models, significant compute, human supervision and external evaluation.

QDH should adopt the underlying mechanisms without inheriting the dependency on multiple LLMs.

### 32.1 Google DeepMind — AlphaEvolve

Research: https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/

AlphaEvolve uses model-generated algorithmic proposals, automated evaluators and evolutionary selection.

It maintains candidate solutions, evaluates their performance and uses promising results to guide further exploration.

Its applications include algorithmic optimisation, data-centre efficiency and improvements to computational processes used in AI training.

**QDH adaptation:** Use evolutionary candidate generation, automated evaluation, persistent experiment records and selection. Replace the multi-model proposal mechanism with diverse reasoning trajectories generated by QDH itself.

### 32.2 Anthropic — Automated Alignment Researchers

Research: https://www.anthropic.com/research/automated-alignment-researchers

Anthropic explored multiple AI research agents independently proposing ideas, running experiments and sharing findings.

The study showed that automated research can improve measurable outcomes, but also highlighted limits in generalisation and the need for careful evaluation.

**QDH adaptation:** Adopt independent experiment design, persistent findings, reproducibility and held-out evaluation. Do not assume that improvements on one benchmark translate into general intelligence improvements.

### 32.3 Anthropic — Measuring AI R&D

Research: https://www.anthropic.com/institute/measuring-pace-of-ai-development

Anthropic's AI R&D Automation Index measures the degree to which AI systems perform research and development work.

Its published work distinguishes AI collaboration from fully autonomous research.

**QDH adaptation:** Measure autonomy, intervention requirements, task completion and compute expenditure. A model's ability to assist with research should not be confused with its ability to improve itself autonomously.

### 32.4 OpenAI — Research Acceleration

Research: https://openai.com/index/research-acceleration-the-jagged-frontier/

OpenAI's research describes increasing AI involvement in coding and research tasks while recognising that capability varies substantially across task types.

**QDH adaptation:** Evaluate capability across different research and engineering activities separately. Improving one type of research does not imply universal improvement.

### 32.5 METR — Autonomous Task Evaluation

Research: https://metr.org/

METR's work on measuring autonomous agent capabilities highlights the importance and difficulty of creating reliable evaluations, particularly for tasks that are expensive to verify or require judgement.

**QDH adaptation:** Invest in evaluation quality, counterexample generation, independent verification and calibration of confidence. Self-generated evaluations must not become the sole measure of success.

## 33. Research Synthesis

| Research approach | Mechanism | QDH implementation |
|---|---|---|
| AlphaEvolve | Evolutionary proposal and selection | Single-model self-experimentation |
| Automated Alignment Researchers | Independent research trajectories | Internal competing strategies and persistent experiment records |
| AI R&D measurement | Autonomy and intervention measurement | RSI performance scorecard |
| Research acceleration | AI-assisted development | Automated diagnosis and architecture optimisation |
| METR | Reliable evaluation of autonomous work | Outcome-based verification and generalisation testing |

The key lesson is that QDH should adopt the scientific and evolutionary mechanisms demonstrated by frontier research while designing around its single-model hardware constraint.

---

# Part X — RSI Measurement and Safeguards

## 34. Measuring Genuine Self-Improvement

QDH must maintain a measurable record of its improvement.

| Metric | Measurement objective |
|---|---|
| Task success rate | Overall capability |
| Regression rate | Preservation of existing capability |
| Generalisation | Transfer to unseen tasks |
| Diagnosis accuracy | Correct identification of failure causes |
| Experiment success rate | Effectiveness of proposed corrections |
| Improvement per compute unit | Learning efficiency |
| Evaluation reliability | Accuracy of improvement assessments |
| Capability retention | Preservation of previous skills |
| Autonomy level | Human intervention required |
| Second-order improvement | Improvement in the learning process itself |

An increasing benchmark score is not sufficient evidence of RSI.

The system must demonstrate sustained capability improvements, generalisation and increasing effectiveness of its own improvement process.

## 35. Three Levels of RSI

| Level | Capability | Objective |
|---|---|---|
| Level 1 | Operational self-improvement | Better routing, compute allocation and execution |
| Level 2 | Capability self-improvement | Better experts, weights and acquired skills |
| Level 3 | Recursive capability acceleration | Improving the system's own ability to improve itself |

Levels 1 and 2 are the initial engineering objectives. Level 3 is the longer-term research ambition.

## 36. Risks and Safeguards

The architecture must address:

**Reward hacking:** QDH may optimise a metric without improving the intended capability.

**Self-reinforcing errors:** Incorrect beliefs may be reinforced through repeated internal evaluation.

**Catastrophic forgetting:** Improving one capability may damage another.

**Evaluation overfitting:** QDH may optimise for known test sets rather than generalise.

**Distribution drift:** Previously effective strategies may become less useful.

**Unstable weight evolution:** Live updates may damage expert behaviour or inference consistency.

Safeguards should include:

- Held-out evaluation datasets.
- Diverse task distributions.
- Historical replay.
- Regression testing.
- Independent deterministic verification where available.
- Confidence calibration.
- Update provenance.
- Checkpoints and rollback.
- Safe expert-level update boundaries.
- Continuous monitoring after promotion.

QDH should have broad freedom to investigate and propose changes, but evidence must govern the activation of those changes.

---

# Part XI — Development Roadmap

## 37. Implementation Phases

### Phase 1 — Host and HotRod Compatibility

- Verify QFN architecture and expert layout.
- Inspect current Strata-HotRod code paths.
- Establish stable expert indexing and metadata.
- Verify GPU/RAM/SSD residency and cache interfaces.
- Identify required loader and execution changes.

### Phase 2 — Unified Expert Pool (revised 0.6: the 35B host, QFN experts on demand)

- Record both models on the same text; pair their layers and fit the maps between the two spaces (no weights changed).
- Probe offline: a mapped QFN expert's output against the 35B's own MoE output.
- Build the expert registry over both models (host / donor roles).
- Select the experts per layer with RCO-style selection and GSQ-style soft gates; the mask hides those not required.
- Engine milestone: one layer pair, one QFN expert, read on demand, bit-identical at weight 0.
- Trigger: bring in QFN experts only where the 35B is unsure.
- Evaluate on a panel where QFN beats the 35B: the 35B alone, QFN alone and the hybrid; answers read by hand.

Full plan and stop/go bars: [docs/PLAN-qdh-phase2.md](docs/PLAN-qdh-phase2.md).

### Phase 3 — EICE and Expert Engineering

- Implement functional profiling.
- Develop similarity and redundancy analysis.
- Establish representation alignment.
- Generate candidate transformations.
- Introduce GSQ-inspired optimisation.
- Introduce RCO-inspired selection.
- Validate consolidated experts.

### Phase 4 — UPR and SAO

- Establish unified predictive and committed routing.
- Integrate routing prediction with HotRod.
- Develop stand-in affinity profiling.
- Train 35B-derived generic experts for substitution.
- Evaluate routing accuracy and substitution quality.

### Phase 5 — Adaptive Compute and Runtime Optimisation

- Introduce compact and full operating profiles.
- Optimise expert residency and prefetch behaviour.
- Preserve HotRod's dynamic placement and streaming.
- Measure latency, quality and resource utilisation.

### Phase 6 — Outcome Observability and CIDE

- Implement execution tracing.
- Establish persistent experience records.
- Develop causal failure attribution.
- Connect outcome metrics to routing and expert behaviour.

### Phase 7 — OD-RSI and Self-Experimentation

- Implement hypothesis generation.
- Introduce controlled experimentation.
- Develop candidate evaluation and selection.
- Build persistent learning records.
- Connect EICE, SAO and UPR to outcome-driven learning.

### Phase 8 — Live Weight Evolution

- Introduce candidate tensor staging.
- Implement safe update boundaries.
- Integrate HotRod cache invalidation and reload.
- Introduce checkpoints and rollback.
- Begin with targeted expert-level updates.

### Phase 9 — Second-Order RSI

- Allow QDH to improve experiment design.
- Improve diagnosis and evaluation methods.
- Measure improvement efficiency.
- Investigate self-directed architecture and training optimisation.

### Phase 10 — QFN to Qwen4 Air Migration

- Verify successor architecture.
- Map compatible experts and layers.
- Revalidate tensor dimensions and kernels.
- Re-establish UPR and predictor training.
- Revalidate expert substitutions.
- Regenerate routing and residency profiles.
- Preserve the unified expert engineering and RSI framework.

---

# Part XII — Final Architectural Position

## 38. The Intended QDH

QDH is intended to become a unified adaptive model with the ability to:

1. Use a common host backbone and unified expert pool.
2. Draw broad capabilities from functionally engineered 35B-derived generic experts.
3. Incorporate complementary and specialist capabilities from host-derived and additional experts.
4. Allocate computation adaptively.
5. Coordinate predictive and committed routing through UPR.
6. Use Strata-HotRod for dynamic expert residency, caching, streaming, stand-in substitution and execution.
7. Improve expert capability through EICE and SAO.
8. Learn from its own execution outcomes.
9. Diagnose its own limitations through CIDE.
10. Design and conduct experiments through OD-RSI.
11. Evolve its own live weights through controlled updates.
12. Improve the mechanisms through which it learns and evolves.

The architecture does not assume that self-criticism creates truth, that a model can overcome every limitation using its existing knowledge, or that RSI will automatically produce accelerating intelligence.

It establishes a mechanism through which QDH can discover weaknesses, acquire evidence from its environment, develop corrections, test those corrections and incorporate successful improvements.

**The ultimate objective is to build one model that learns not only how to perform better, but how to become progressively better at improving itself.**

That is the foundation of QDH's pursuit of recursive self-improvement.
