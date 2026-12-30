
# **Healthcare AI Solution Architecture: Agent Harness + GraphRAG + Domain SLM + Inference Engineering**

These four capabilities form the foundation of an enterprise-grade healthcare AI platform, particularly for an organization like Advant Health dealing with:

- PHI (Protected Health Information).
- Payer portals and insurance policies.
- Claims processing and denial management.
- CPT/ICD medical coding.
- PAR (Prior Authorization Request).
- Multi-site inventory and healthcare operations.
- Automated weekly/monthly reporting.

The important thing is that these are not four independent technologies. They work together in one architecture.

**Overall architecture**

**Healthcare enterprise systems**

EHR · Claims · Payer portals · ERP · FHIR · HL7 · Documents

**Agent Harness**

Execution, policies, permissions, guardrails

**GraphRAG + Ontology**

Knowledge, relationships, reasoning

**Domain SLM**

Coding, classification, extraction

**Inference Engine**

vLLM · SGLang · TensorRT-LLM

**Controlled healthcare workflow execution**

Claims validation · Authorization · Denial analysis · Human approval · Audit

Let's understand each component from an architect's perspective, including the implementation flow, technology choices, and interview answers.

# **1. Agent Harness — Making autonomous agents safe**

Very high priority

## **1.1 What is an Agent Harness?**

An agent harness is the infrastructure and control framework surrounding an AI agent.

An LLM by itself is not a reliable autonomous system.

For example, imagine an AI agent that can:

1. Read a patient's medical records.
2. Check insurance eligibility.
3. Access a payer portal.
4. Submit a prior authorization request.
5. Update claim status.

What happens if the agent submits the wrong patient information?

What if it accesses another patient's PHI?

What if it submits the same claim twice?

What if it hallucinates a CPT code?

**The agent harness controls what the agent can see, decide, execute, and change.**

Think of it as an operating system and security layer for autonomous agents.

## **1.2 Agent Harness architecture**

**User / Workflow Trigger**

Claim ID · Patient ID · Authorization request

**Agent Harness**

**Identity & Access**

RBAC / ABAC

**Policy Engine**

Allow / Deny

**Context Manager**

PHI minimization

**Tool Registry**

Approved APIs

**State Manager**

Checkpoint / Resume

**Audit Logger**

Trace every action

**Agent / LLM Reasoning**

Plan → Retrieve → Decide → Request tool

**Policy and risk evaluation**

Validate permissions · schema · business rules · confidence

**High risk**

Human approval required

**Low risk**

Execute if authorized

**Controlled tools**

FHIR APIs · Claims API · Payer portal · Database

## **1.3 Example: Prior Authorization agent**

Suppose a patient needs an MRI and the organization must obtain payer authorization.

The agent performs:

| Step | Agent action            | Harness control                |
| ---- | ----------------------- | ------------------------------ |
| 1    | Retrieve patient record | Patient-level authorization    |
| 2    | Read diagnosis          | PHI access validation          |
| 3    | Identify CPT/ICD        | Code validation                |
| 4    | Retrieve payer policy   | Approved knowledge source      |
| 5    | Check eligibility       | API permission                 |
| 6    | Prepare authorization   | Schema and business validation |
| 7    | Submit request          | Human approval                 |
| 8    | Record response         | Audit and persistence          |

Notice the distinction:

- The LLM proposes the next action.
- The harness validates the action.
- The tool executes the action.
- The audit layer records what happened.

This is critical: **never give the LLM unrestricted access to a payer portal or patient database.**

## **1.4 Technology stack**

| Layer               | Technology                            |
| ------------------- | ------------------------------------- |
| Agent orchestration | LangGraph                             |
| Agent runtime       | OpenAI Agents SDK                     |
| Tool integration    | MCP / FastAPI                         |
| Authentication      | OAuth2 / OIDC                         |
| Authorization       | RBAC / ABAC / policy engine           |
| Policy enforcement  | OPA                                   |
| State management    | PostgreSQL / Redis                    |
| Workflow durability | Temporal                              |
| Secrets             | AWS Secrets Manager / Azure Key Vault |
| Monitoring          | OpenTelemetry                         |
| Audit               | Immutable audit records               |

### **Important safety mechanisms**

1. Least privilege: agent gets only the required permissions.
2. PHI minimization: only necessary patient fields are sent to the model.
3. Tool allowlisting: only approved tools can execute.
4. Idempotency: prevent duplicate claim submissions.
5. Human-in-the-loop: approval for consequential actions.
6. Sandboxing: isolate untrusted content and execution.
7. Auditability: retain trace of input, decision, approval and action.
8. Fail closed: when authorization or policy checks fail, do not execute.

## **1.5 Example implementation using LangGraph**

A simplified workflow:

```
from typing import TypedDictfrom langgraph.graph import StateGraph, ENDclass ClaimState(TypedDict):    patient_id: str    claim_id: str    authorized: bool    policy: dict    codes: list    approved: bool    result: dictdef authorize_access(state):    # Validate user/service identity and patient-level permissions    return {"authorized": check_permissions(state["patient_id"])}def retrieve_policy(state):    if not state["authorized"]:        raise PermissionError("PHI access denied")    return {        "policy": retrieve_payer_policy(state["claim_id"])    }def validate_claim(state):    return {        "codes": validate_cpt_icd(state["claim_id"])    }def request_approval(state):
```

This is an architectural illustration, not a complete production security implementation. In production, use durable checkpoints, authenticated identities, server-side authorization, validated tool arguments and explicit approval/resume handling.

**Interview answer:**

"I would implement a policy-enforced agent harness around LangGraph. Each agent would operate with least-privilege credentials, scoped PHI access, allowlisted tools and explicit state management. I would separate reasoning from execution, introduce human approval for high-impact operations, and maintain end-to-end audit trails. The agent would never independently decide its own permissions."

HIPAA is not simply encryption or an LLM configuration. HHS requires appropriate administrative, physical and technical safeguards, including access controls, authentication, integrity, audit controls and transmission security.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.hhs.gov\&sz=32)

HHS.gov+1

# **2. GraphRAG + Ontology — Understanding healthcare relationships**

Very high priority

## **2.1 Why do we need GraphRAG?**

Consider a question:

"Why was this patient's MRI claim denied by the payer, and what should we do to resolve it?"

A normal vector RAG system retrieves documents containing similar words.

But healthcare questions often require multiple relationships:

- Which payer?
- Which insurance plan?
- Which CPT code?
- Which diagnosis?
- Which medical necessity criteria?
- Which denial reason?
- Which supporting documentation?
- Which appeal procedure?

A graph can explicitly represent these relationships.

**Vector RAG finds relevant information. GraphRAG traverses connected information.**

An ontology defines what the entities mean and how they are allowed to relate.

## **2.2 Build a healthcare ontology**

Let's model the following entities.

| Entity        | Example                      |
| ------------- | ---------------------------- |
| Patient       | Patient 123                  |
| Payer         | UnitedHealthcare             |
| Plan          | Commercial PPO               |
| Provider      | Hospital A                   |
| Procedure     | MRI                          |
| CPT           | 70553                        |
| ICD-10        | G35                          |
| Policy        | MRI Medical Necessity Policy |
| Denial        | Authorization Required       |
| Document      | Clinical Notes               |
| Authorization | PA-12345                     |

Relationships:

- Patient → covered_by → Plan
- Plan → belongs_to → Payer
- Provider → submits → Claim
- Claim → contains → CPT
- Claim → associated_with → ICD
- CPT → governed_by → Payer Policy
- Policy → requires → Clinical Evidence
- Claim → receives → Denial
- Denial → caused_by → Missing Authorization
- Appeal → requires → Supporting Documentation

## **2.3 Visual graph architecture**

**Patient**

covered_by ↓

**Insurance Plan → Payer**

governed by ↓

**Payer Policy**

Effective dates · Coverage · Exclusions

**CPT Code**

Procedure

**ICD-10**

Diagnosis

evaluated against ↓

**Medical Necessity Criteria**

Clinical documentation · Authorization requirements

**Denial Reason**

Missing authorization · Invalid coding · Insufficient evidence

**Resolution / Appeal**

Evidence retrieval · Corrective action · Human review

This is a simplified conceptual graph; actual coding and coverage relationships must be sourced from authoritative, versioned references.

## **2.4 How GraphRAG answers a query**

Let's take:

"Why was claim CLM-1001 denied?"

The complete flow:

**1. User query**

Why was MRI claim CLM-1001 denied?

**2. Entity extraction**

Claim ID, patient, payer, CPT, ICD, denial code.

**3. Graph traversal**

Claim → Payer → Plan → Policy → CPT → Requirements → Denial.

**4. Hybrid retrieval**

- Vector search: similar policy paragraphs.
- BM25: exact denial code.
- Graph search: related entities and rules.

**5. Reranking and validation**

Check payer, plan, effective date and policy version.

**6. Grounded answer**

Denial reason: missing prior authorization.

Supporting policy: applicable payer policy.

Suggested next step: verify authorization records and prepare an appeal if eligible.

## **2.5 Implementation technology**

| Component        | Options                                 |
| ---------------- | --------------------------------------- |
| Graph database   | Neo4j, Amazon Neptune                   |
| Ontology         | RDF, OWL, SKOS                          |
| Graph query      | Cypher, SPARQL                          |
| Vector retrieval | Qdrant, Milvus, pgvector                |
| Sparse retrieval | BM25 / OpenSearch                       |
| Graph extraction | LLM + deterministic entity mapping      |
| Orchestration    | LangGraph                               |
| Reranking        | Cross-encoder                           |
| Source of truth  | PostgreSQL / governed policy repository |

### **Example Neo4j Cypher**

```
MATCH (c:Claim {id: "CLM-1001"})
      -[:SUBMITTED_TO]->(p:Payer)
      -[:HAS_POLICY]->(policy:Policy)

MATCH (c)-[:CONTAINS_CODE]->(code:CPT)

MATCH (c)-[:HAS_DENIAL]->(d:Denial)

RETURN
    c.id,
    p.name,
    policy.policy_id,
    policy.effective_date,
    code.code,
    d.reason;
```

### **Critical architect-level point**

Healthcare policies change. CPT and ICD code sets are versioned. A graph without temporal validity can return an obsolete policy.

Therefore, every policy and coding relationship should have:

- Effective-from date.
- Effective-to date.
- Source document.
- Version.
- Jurisdiction and payer/plan scope.
- Review or verification status.

Do not let an LLM invent or independently validate medical codes. Use authoritative coding references and deterministic validation.

**Interview answer:**

"I would combine ontology-based modeling with GraphRAG. The ontology defines healthcare entities and relationships, while the graph database stores payer, plan, procedure, diagnosis, policy and denial relationships. At query time, I would extract entities, perform graph traversal, combine it with dense and sparse retrieval using RRF, rerank the evidence, and generate a grounded answer with policy provenance and effective-date validation."

# **3. Domain SLMs — Why fine-tune when Azure OpenAI exists?**

High priority

## **3.1 What is a Domain SLM?**

SLM = Small Language Model.

A Domain SLM is a relatively small model adapted to perform a specific domain task.

Examples:

- Medical coding classification.
- CPT/ICD candidate extraction.
- Denial reason classification.
- Prior authorization document extraction.
- Claim field normalization.
- Payer policy question classification.

Instead of using a large general-purpose LLM for every task, we can route specialized tasks to a smaller model.

### **Example**

Input:

```
Clinical note:
Patient presents with persistent neurological
symptoms. MRI with contrast recommended.
```

Desired structured output:

```
{
  "procedure": "MRI",
  "contrast": true,
  "clinical_evidence": [
    "persistent neurological symptoms"
  ],
  "requires_human_validation": true
}
```

The model extracts information. It should not independently decide coverage or assign a definitive billable code without validated clinical and coding workflows.

## **3.2 Azure OpenAI vs Domain SLM**

This is a very important interview question.

| Parameter           | Hosted large LLM                   | Domain SLM                                 |
| ------------------- | ---------------------------------- | ------------------------------------------ |
| Initial development | Faster                             | Requires training/adaptation               |
| General reasoning   | Usually stronger                   | More specialized                           |
| Latency             | Depends on model/API               | Can be lower                               |
| Per-request cost    | Depends on token pricing           | Depends on GPU utilization                 |
| Data control        | Depends on deployment and contract | More control when self-hosted              |
| Domain accuracy     | Prompt/RAG dependent               | Can improve through task-specific training |
| Maintenance         | Provider manages model             | You manage serving and updates             |
| Scale               | Managed infrastructure             | Your infrastructure capacity               |

**Important:** Azure OpenAI is not automatically unsuitable for PHI. A hosted model can be appropriate if the exact service, deployment, contract, configuration and organizational controls meet the applicable requirements. Verify the BAA and covered-service scope rather than assuming all Azure services are HIPAA eligible.

### **When should we fine-tune?**

Consider these situations:

**Scenario A — Structured extraction**

Thousands of claim documents arrive every day.

You repeatedly need:

- Claim ID.
- Diagnosis.
- Procedure.
- Denial code.
- Authorization status.

A small model fine-tuned for extraction may provide better consistency and lower serving cost.

**Scenario B — Domain-specific classification**

You have thousands of reviewed denial examples.

Train a classifier or SLM to classify:

- Authorization denial.
- Medical necessity denial.
- Coding mismatch.
- Eligibility issue.
- Missing documentation.

**Scenario C — Low-latency workflow**

An application needs quick classification of a claim before sending it to a more expensive reasoning model.

The SLM handles the first-stage decision.

## **3.3 SLM training pipeline**

**Healthcare data**

Claims · Clinical notes · Denial examples · Payer documents

**Data governance**

PHI access controls · De-identification where appropriate · Quality checks

**Dataset construction**

Input → Expected structured output → Expert-reviewed labels

**Base model selection**

Qwen · Llama · Gemma · other suitable models

**SFT**

Supervised fine-tuning

**LoRA / QLoRA**

Parameter-efficient tuning

**Evaluation**

F1 · Precision · Recall · Exact match · Hallucination · Calibration

**Model registry and deployment**

Versioning · Canary · Monitoring · Rollback

### **Tools for training**

| Task                | Tools                            |
| ------------------- | -------------------------------- |
| Data preparation    | Python, Pandas, PySpark          |
| Dataset format      | JSONL                            |
| Base models         | Hugging Face                     |
| Fine-tuning         | Transformers, TRL                |
| PEFT                | PEFT / LoRA                      |
| Quantization        | bitsandbytes, AWQ, GPTQ          |
| Experiment tracking | W&B, MLflow                      |
| Evaluation          | DeepEval, custom golden datasets |
| Registry            | MLflow                           |
| Deployment          | vLLM / SGLang                    |

### **Which fine-tuning technique?**

| Technique             | When to use                           |
| --------------------- | ------------------------------------- |
| Full fine-tuning      | Large dataset and substantial compute |
| LoRA                  | Adapt task behavior efficiently       |
| QLoRA                 | Fine-tune with limited GPU memory     |
| SFT                   | Teach desired input/output behavior   |
| DPO                   | Align outputs to expert preferences   |
| Continued pretraining | Adapt language/domain representations |

My recommended starting approach would be:

1. Start with a capable base SLM.
2. Build a gold-standard healthcare dataset.
3. Benchmark prompting + RAG.
4. If there is a repeatable task-specific performance gap, use LoRA/QLoRA.
5. Compare against the hosted LLM on accuracy, latency, operational complexity and total cost.

Do not fine-tune simply to memorize changing payer policies. Keep those policies in a versioned retrieval/knowledge layer.

## **3.4 The hybrid model routing architecture**

**Incoming healthcare query**

**Model Router**

Classify task complexity, sensitivity and risk

**SLM**

Extraction / classification

**RAG**

Policy lookup

**Large LLM**

Complex reasoning

**Validation and policy engine**

**Validated output / Human review**

This is the pattern I would propose in an enterprise healthcare architecture: use the smallest model that meets the task's quality and safety requirements, and escalate when necessary.

# **4. Inference Engineering — vLLM, SGLang, TensorRT-LLM**

High priority

This is where the architecture moves from model development to production engineering.

Suppose your healthcare organization processes 100,000 claims per day.

You have trained a domain SLM, but:

- How many requests can one GPU serve?
- How much GPU memory is required?
- What is the latency per claim?
- What happens when 500 requests arrive simultaneously?
- How much does processing 1,000 claims cost?

These are inference engineering questions.

## **4.1 What is inference?**

Inference means using a trained model to generate predictions or responses.

For example:

```
Input:
Claim document

        ↓

Tokenizer

        ↓

Token IDs

        ↓

Embedding

        ↓

Transformer layers
  Attention + FFN

        ↓

Logits

        ↓

Sampling / Decoding

        ↓

Output:
Structured claim classification
```

During production inference, two phases are particularly important.

**LLM inference: Prefill vs Decode**

**Prefill**

Process all input tokens together.

Input tokens → Attention → KV Cache

Compute-intensive phase

**Decode**

Generate one token at a time.

Previous KV → Next token → Repeat

Often memory-bandwidth sensitive

**KV Cache**

Stores previously calculated attention keys and values to avoid recomputing them during autoregressive generation.

For a multi-agent healthcare application, repeated system prompts, policy context and long conversations can make prefill expensive. Reusing identical prefixes can improve efficiency.

## **4.2 What does vLLM do?**

[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://images.openai.com/static-rsc-4/XadBI6MzIM_as5GYNl2ajpfgdAmQqqA0p90YsG0CY0rb31-4kdCHcWMSQo7IfGzNr7xKVsDZ_98fpdxCbntrMt3fwLv77UJ2DeLGMDtHHqrK6z5XvpxeRGaGFq9Qh0yie-QbZeMWfRpAfqNgEg4Q2sJecQ66m1h-Yx-_FbM5oeg?purpose=inline)

**vLLM**

High-throughput LLM inference and serving framework.

The key concept is **PagedAttention**.

Traditional KV cache allocation can waste GPU memory because requests have different sequence lengths.

PagedAttention manages KV cache using blocks, allowing more efficient allocation and sharing.

Other important features:

- Continuous batching.
- Paged KV cache.
- Prefix caching.
- Quantization.
- Tensor parallelism.
- OpenAI-compatible serving API.

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

vLLM+2

### **Visual: PagedAttention**

**Traditional allocation**

1

2

3

4

5

6

Large contiguous reservations can leave unused space.

**Paged KV cache**

**A1**

**B1**

**A2**

**C1**

**B2**

**A3**

**C2**

**B3**

**A4**

**C3**

**B4**

**A5**

A = Request A

B = Request B

C = Request C

Illustrative logical-to-physical block allocation, not a literal memory dump.

## **4.3 What is SGLang?**

[Why SGLang is a Game-Changer for LLM Workflows](https://images.openai.com/static-rsc-4/eLLf9YImDVrQpEonSURp2MucJFL2RiUbmUtk7PdQ8p3qJot6snWxGeeh9vQh1ASl17BnH7SRVERgcjNEfP-uHktrPyJ9qD1zuS6XOcsvK4S9MzTxpjBDzOtsVBKnPuKS5rsR9Db4YXb4xWbfyPLirf8iKnFnlJStmQxxYTVsFfM?purpose=inline)

**SGLang**

Focuses on efficient serving of complex LLM programs and workloads.

One important technique is **RadixAttention**.

Imagine multiple agents using the same system prompt:

```
Agent 1:
You are a healthcare claims assistant...
Patient claim A...

Agent 2:
You are a healthcare claims assistant...
Patient claim B...

Agent 3:
You are a healthcare claims assistant...
Patient claim C...
```

The common prefix can potentially be reused instead of being processed from scratch.

SGLang's radix-tree-based prefix caching is useful for repeated prefixes, multi-turn interactions and structured LLM workloads.

## **4.4 What is TensorRT-LLM?**

[TensorRT LLM | NVIDIA Developer](https://images.openai.com/static-rsc-4/k3WFwXEgygpK_L0tYdlKQdOwhdABbTCehSEPh_tC9tJqdGNIskFUeatNc1fcrXfbzWjQNdnWNr-qnOCEin5vYtqSeO8_Ae-TLalTOL6AZGKcxB1rcNg3iOLtOGFR1Yp_-y8m6qul2CeDT5aRmHfD3LCLrAdZ1APQX9IBPld-kwQ?purpose=inline)

**TensorRT-LLM**

NVIDIA's inference optimization stack for NVIDIA GPU environments.

Its focus includes:

- GPU-specific kernel optimization.
- Quantization.
- In-flight batching.
- Tensor parallelism.
- Memory-efficient inference.

It is particularly relevant when deploying models at scale on NVIDIA hardware and optimizing for throughput and latency.

## **4.5 Which inference engine should I choose?**

| Requirement                                 | Suggested starting point |
| ------------------------------------------- | ------------------------ |
| General production SLM serving              | vLLM                     |
| Complex agentic / repeated-prefix workloads | SGLang                   |
| NVIDIA-specific optimization                | TensorRT-LLM             |
| Quick development and benchmarking          | vLLM                     |
| Custom specialized serving pipeline         | Benchmark all three      |

There is no universally fastest engine. Actual performance depends on the model architecture, GPU, workload, sequence lengths, concurrency and configuration.

## **4.6 Hardware-aware inference engineering**

This is the most important part of the architect interview.

You need to understand the relationship between:

1. Model parameters.
2. GPU VRAM.
3. KV cache.
4. Batch size.
5. Input/output token length.
6. Throughput.
7. Latency.
8. Cost.

### **A. GPU memory estimation**

Total GPU memory requirement is approximately:

\\[ M\_{\text{total}} = M\_{\text{weights}}+ M\_{\text{KV}}+ M\_{\text{activations}}+ M\_{\text{overhead}} \\]

For a transformer model:

\\[ M\_{\text{KV}} = 2 \times L \times T \times H\_{KV} \times D \times B \\]

Where:

- \\(L\\): Number of transformer layers.
- \\(T\\): Sequence length.
- \\(H\_{KV}\\): Number of KV heads.
- \\(D\\): Head dimension.
- \\(B\\): Bytes per element.

For example, FP16 uses 2 bytes per element.

Increasing context length increases KV cache requirements. GQA/MQA can reduce this memory requirement by reducing the number of KV heads.

### **B. Important performance metrics**

| Metric           | Meaning                                     |
| ---------------- | ------------------------------------------- |
| TTFT             | Time to first token                         |
| ITL / TPOT       | Inter-token latency / time per output token |
| Tokens/sec       | Generation throughput                       |
| Requests/sec     | Request throughput                          |
| GPU utilization  | GPU compute utilization                     |
| VRAM utilization | GPU memory utilization                      |
| P50/P95 latency  | Typical and tail latency                    |
| Cache hit rate   | Reuse of cached prefixes                    |

### **C. Cost per 1,000 claims**

Do not just compare model API prices.

Calculate the total serving cost.

\\[ C\_{1000} = \frac{C\_{\text{GPU}}+C\_{\text{infra}}+C\_{\text{ops}}} {N\_{\text{claims}}} \times 1000 \\]

For illustration:

Assume:

- GPU infrastructure cost = ₹1,00,000/month.
- Other infrastructure and operational allocation = ₹20,000/month.
- Claims processed = 100,000/month.

\\[ C\_{1000} = \frac{120000}{100000}\times1000 \\]

Illustrative monthly infrastructure cost per 1,000 claims

# **₹1,200**

Excludes model development, training, human review and other unallocated costs.

This calculation helps you compare self-hosted SLM inference against a hosted LLM API using the same workload and quality requirements.

## **4.7 Production inference monitoring**

I would monitor:

- GPU metrics using NVIDIA DCGM Exporter.
- Prometheus for metric collection.
- Grafana for dashboards.
- OpenTelemetry for traces.
- W&B or MLflow for model experiments and evaluation.
- Kubernetes for GPU workload scheduling.

For healthcare claims, I would additionally monitor:

- Cost per successfully processed claim.
- Claim extraction accuracy.
- Coding validation failure rate.
- Denial classification F1.
- Human escalation rate.
- PHI access violations.
- Duplicate submission rate.

**Interview answer:**

"I would benchmark vLLM, SGLang and TensorRT-LLM against the actual claim workload. I would profile prefill and decode separately, estimate KV cache memory, optimize batching and quantization, and evaluate throughput, P95 latency and cost per 1,000 claims. I would then deploy the best-performing configuration with GPU telemetry, model monitoring and autoscaling."

# **5. Putting all four together — End-to-end healthcare AI architecture**

Now let's connect everything into one practical use case.

**Use case: Autonomous Claim Denial Analysis and Resolution**

A healthcare organization receives a claim denial from a payer. The objective is to identify the reason, gather evidence, recommend corrective action and prepare an appeal.

## **End-to-end system flow**

**1. Enterprise data sources**

EHR · Claims · Payer portals · Clinical notes · Insurance policies

**2. Agent Harness**

Authentication · PHI access · Tool permissions · Audit · State

**3A. GraphRAG**

Payer → Policy → CPT → ICD → Denial

**3B. Domain SLM**

Extraction · Classification · Normalization

**4. Inference Engine**

vLLM / SGLang / TensorRT-LLM

**5. Decision and validation engine**

Business rules · Coding validation · Policy applicability · Evidence verification

**6A. Human review**

Approve appeal / action

**6B. Authorized execution**

Submit / update / notify

**7. Monitoring and continuous improvement**

Audit · Feedback · Evaluation · Model updates · Cost optimization

## **6. Example: How the four technologies collaborate**

Suppose claim CLM-1001 was rejected.

| Component        | Responsibility                                                     |
| ---------------- | ------------------------------------------------------------------ |
| Agent harness    | Checks authorization to access the patient's claim                 |
| Domain SLM       | Extracts denial code and relevant claim information                |
| GraphRAG         | Finds the payer's applicable policy and authorization requirements |
| Inference engine | Efficiently serves the SLM and reasoning model                     |
| Rules engine     | Validates policy version, CPT/ICD and required evidence            |
| Human reviewer   | Approves appeal or corrective action                               |
| Agent harness    | Executes the approved operation and logs it                        |

The agent's output might look like:

```
{
  "claim_id": "CLM-1001",
  "denial_category": "Missing authorization",
  "evidence_found": [
    "Payer policy requires prior authorization",
    "No matching authorization found"
  ],
  "recommended_action": "Verify authorization records",
  "confidence": 0.94,
  "requires_human_review": true
}
```

The confidence value is illustrative, not a clinically or operationally validated probability.

The system must not automatically assume that an absent authorization record proves authorization was never obtained.

# **7. What should you learn and implement?**

For a Data Science Solution Architect interview, I would prioritize the following practical exercises.

**Architecture preparation tracker**

0/20 completed

**1. Agent Harness**

Build a LangGraph workflow with checkpoints

Implement RBAC and tool-level authorization

Add human-in-the-loop approval

Implement idempotency and audit logging

Create an MCP server for claims tools

**2. GraphRAG + Ontology**

Design payer-policy ontology

Create Claim, Payer, CPT, ICD and Denial nodes

Load sample data into Neo4j

Implement Cypher traversal

Combine vector + BM25 + graph retrieval using RRF

**3. Domain SLM**

Prepare a synthetic claims dataset

Benchmark a base model using structured extraction

Fine-tune using LoRA or QLoRA

Evaluate precision, recall and F1

Build an SLM vs hosted LLM cost comparison

**4. Inference Engineering**

Deploy an SLM using vLLM

Benchmark throughput and latency

Understand KV cache and PagedAttention

Test quantization and continuous batching

Monitor GPU metrics with Prometheus and Grafana

Reset checklist

# **8. Interview questions you should be prepared for**

| Question                                           | What the interviewer expects                                            |
| -------------------------------------------------- | ----------------------------------------------------------------------- |
| How do you secure autonomous agents handling PHI?  | Harness, RBAC/ABAC, least privilege, approval, audit                    |
| How is GraphRAG different from Vector RAG?         | Relationships, ontology, graph traversal, hybrid retrieval              |
| Why fine-tune an SLM when GPT/Azure OpenAI exists? | Cost, latency, specialization, deployment control                       |
| When would you use RAG instead of fine-tuning?     | Dynamic knowledge vs learned task behavior                              |
| How do you optimize inference?                     | KV cache, batching, quantization, GPU memory                            |
| How do you choose between vLLM and SGLang?         | Workload-based benchmarking                                             |
| How do you evaluate a healthcare agent?            | Task accuracy, groundedness, safety, authorization and audit            |
| How do you measure ROI?                            | Cost per claim, processing time, denial recovery and human intervention |

## **9. My suggested interview storyline**

If asked to design an enterprise healthcare AI solution, answer in this order:

1. **Data architecture:** Understand EHR, claims, payer portals, APIs, FHIR/HL7 and document ingestion.
2. **Security architecture:** Introduce the agent harness before allowing autonomous execution.
3. **Knowledge architecture:** Use GraphRAG and ontology to connect payer policies, medical codes and denial reasons.
4. **Model architecture:** Use hosted LLMs for complex reasoning and specialized SLMs for repetitive extraction/classification.
5. **Inference architecture:** Benchmark vLLM/SGLang/TensorRT-LLM based on workload, GPU memory, latency and cost.
6. **Execution architecture:** Use deterministic validation, human approval and controlled tools.
7. **MLOps/LLMOps:** Monitor accuracy, drift, latency, cost, PHI access and business outcomes.

**One strong closing statement for the interview:**

"I would not build a healthcare AI system around an LLM alone. I would build a governed AI execution platform. The agent harness controls execution and PHI access, GraphRAG provides domain knowledge and traceable relationships, domain-specific SLMs handle repetitive healthcare tasks efficiently, and inference engineering makes the system economically scalable. Deterministic business rules and human approval remain responsible for consequential decisions."

## **10. Reference material**

These are useful starting points for deeper technical preparation:

- [HHS — HIPAA Security Rule](https://www.hhs.gov/hipaa/for-professionals/security/laws-regulations/index.html?utm_source=chatgpt.com) — security requirements and safeguards.
- [Model Context Protocol](https://modelcontextprotocol.io/?utm_source=chatgpt.com) — controlled agent-tool integration.
- [Neo4j documentation](https://neo4j.com/docs/?utm_source=chatgpt.com) — graph database and Cypher.
- [Hugging Face PEFT](https://huggingface.co/docs/peft/index?utm_source=chatgpt.com) — LoRA and parameter-efficient fine-tuning.
- [vLLM documentation](https://docs.vllm.ai/?utm_source=chatgpt.com) — production inference.
- [SGLang documentation](https://docs.sglang.ai/?utm_source=chatgpt.com) — high-performance serving.

**My recommendation:** Master Agent Harness and GraphRAG first, because they demonstrate enterprise architecture and healthcare domain understanding. Then demonstrate SLM fine-tuning and inference engineering through one end-to-end claims-processing POC.
