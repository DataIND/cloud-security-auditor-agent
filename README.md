# Cloud Security Auditor Agent

An AI agent that audits AWS accounts for security misconfigurations, backs every finding with CIS and AWS guidance, and applies fixes only after human approval.

**Python 3.13 · FastAPI · LangGraph · Claude · PostgreSQL · Celery · Redis · Qdrant · Docker · Terraform**

## Overview

Security scanners list misconfigurations, but engineers still have to judge what each one means, find the official guidance, and plan a safe fix. This project automates that work and keeps a human in control of every change.

**Core principle: code detects, the LLM reasons.** Python checks decide what is misconfigured, so results are repeatable. The LLM plans the audit, investigates context, explains risk, and answers questions.

## What I built

- **Audit engine:** read-only AWS tools and deterministic checks across S3, network, IAM, and logging
- **Multi-agent workflow:** a LangGraph pipeline with a planner, parallel specialists, and a critic
- **RAG pipeline:** hybrid search, reranking, relevance grading, and citations verified in code
- **Human-approved remediation:** fixes tied to one exact action and run with short-lived credentials
- **Backend service:** a FastAPI application with role-based access, background jobs, and crash recovery
- **AI security:** prompt injection defences, secret masking, and per-audit cost limits
- **Evaluation suite:** automated scoring against an AWS lab with planted misconfigurations
- **MCP server:** read-only audit tools available to any MCP-compatible client

## Architecture

```mermaid
flowchart LR
    Client --> API[FastAPI]
    API --> Queue[Redis and Celery]
    Queue --> Planner

    subgraph Audit[Audit worker: read-only role]
        Planner --> S3 & Network & IAM & Logging
        S3 & Network & IAM & Logging --> Grounding[Grounding: RAG]
        Grounding --> Critic
        Critic -- "max 2 revisions" --> Grounding
        Critic --> Report
    end

    Report --> Approval{Human approval}

    subgraph Fix[Remediation worker: fix role]
        Remediate --> Rescan
    end

    Approval --> Remediate
```

### How an audit works

1. A client requests an audit, and the API queues a background job.
2. The planner selects which domains to inspect.
3. Specialists read the AWS configuration in parallel and run the checks.
4. The RAG pipeline retrieves guidance and attaches citations.
5. The critic verifies the evidence and citations.
6. The report ranks findings by risk and proposes fixes.
7. The workflow pauses until an approver selects which fixes to run.
8. Approved fixes are applied, and each resource is scanned again to confirm the result.

## Security checks

| Check | CIS AWS v5.0.0 | Remediation |
|---|---|---|
| Public S3 bucket | 2.1.4 | Block public access |
| Admin port open to the internet | 5.3 | Revoke the rule |
| Console user without MFA | 1.9 | Manual steps |
| Access key past its age limit | 1.13 | Deactivate the key |
| CloudTrail not logging | 3.1 | Start logging |
| Full-admin policy attached | - | Manual steps |

## Engineering highlights

### Reliability

- **Idempotent requests:** sending the same request twice creates one audit.
- **Crash recovery:** jobs resume from the last checkpoint in PostgreSQL.
- **Safe approvals:** a single conditional update prevents two approvers from acting at once.
- **Honest reporting:** missing permissions appear as "not assessed", never as "no problem".
- **Graceful degradation:** if the LLM budget runs out, findings are still returned.

### Security

- **No write access for the LLM:** fixes are plain Python, reachable only after approval.
- **Exact approvals:** each approval is bound to the SHA-256 digest of one change.
- **Least privilege:** audits and fixes use separate IAM roles. Fix credentials last 15 minutes and cover one action on one resource.
- **Untrusted input handling:** AWS names, tags, and descriptions are cleaned, masked, and labelled before reaching the model.
- **Reversible changes:** keys, users, and buckets are never deleted.

### Evaluation

- **Detection:** precision and recall against known misconfigurations and decoys
- **Retrieval and answers:** context recall, context precision, and faithfulness with RAGAS
- **Agent behaviour:** tool use, repeated calls, latency, cost, and injection resistance
- **CI gates:** pull requests that reduce quality are blocked

## Tech stack

| Area | Technologies |
|---|---|
| AI and agents | Claude API, LangGraph, LangChain, MCP |
| Retrieval | Qdrant, BM25, bge-small-en-v1.5, bge-reranker-base |
| Backend | Python 3.13, FastAPI, Pydantic, Celery, Redis |
| Data | PostgreSQL, SQLAlchemy, Alembic |
| Cloud | AWS, boto3, ECS Fargate, RDS, Terraform |
| Quality | pytest, moto, RAGAS, Langfuse, GitHub Actions |

## Getting started

### Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose
- A Claude API key
- AWS roles for auditing and remediation

### Installation

```bash
git clone https://github.com/<your-username>/cloud-security-auditor-agent.git
cd cloud-security-auditor-agent

cp .env.example .env      # add your keys and role ARNs
docker compose up --build
```

API documentation is available at http://localhost:8000/docs.

### Start an audit

```bash
curl -X POST http://localhost:8000/audits \
  -H "Authorization: Bearer $TOKEN" \
  -H "Idempotency-Key: first-audit-001" \
  -H "Content-Type: application/json" \
  -d '{"account_id": "<12-digit-id>", "regions": ["us-east-1"]}'
```

### Run the tests

The tests use mocked AWS services and need no credentials.

```bash
uv sync
uv run pytest -q
```

### Test lab

The `lab/` folder contains Terraform for a deliberately vulnerable AWS environment.

> **Warning:** use a dedicated AWS account that holds nothing else.

```bash
cd lab
terraform init
terraform apply -var lab_account_id=<12-digit-id>
terraform destroy -var lab_account_id=<12-digit-id>   # when finished
```

## API

| Endpoint | Role | Purpose |
|---|---|---|
| `POST /audits` | auditor | Start an audit |
| `GET /audits/{id}` | viewer | Status, progress, and cost |
| `GET /audits/{id}/events` | viewer | Live progress stream |
| `GET /audits/{id}/findings` | viewer | Paginated findings |
| `GET /audits/{id}/report` | viewer | Markdown report |
| `GET /audits/{id}/actions` | approver | Proposed fixes |
| `POST /audits/{id}/approvals` | approver | Approve selected fixes |
| `POST /audits/{id}/chat` | viewer | Ask about the results |

## Project structure

```text
app/
  agents/      Workflow graph, specialists, critic, prompts
  checks/      Security checks
  tools/       Read-only AWS tools and gated fixes
  rag/         Ingestion, chunking, retrieval, grading
  memory/      Past audits and exceptions
  security/    Input handling, citation checks, limits
  db/          Models and migrations
evals/         Ground truth, golden questions, scoring
infra/         Application infrastructure
lab/           Vulnerable test environment
tests/         Unit and security tests
```

## License

Released under the [MIT License](LICENSE). The CIS Benchmark is licensed separately and is not included in this repository.

## Author

**Akash Jadhav**
Python Backend Developer | AI Applications

[LinkedIn](linkedin.com/in/akash-jadhav-087666b6/) · [GitHub](https://github.com/DataIND)
