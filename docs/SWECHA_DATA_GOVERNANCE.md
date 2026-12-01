# IndicDeepGuard Phase 2 — Swecha Data Governance

**Status: IMPLEMENTED AND TESTED** (policy module, governance propagation and
synthetic tests).  
**Swecha Corpus integration: BLOCKED** — no authorised local corpus, licence,
consent record, label set or language metadata was supplied.

This document defines how community media must be handled if authorised data is
later provided. It does not claim that Swecha contains deepfake-labelled data.

---

## 1. What was verified

The Swecha organisation website was read and confirms a free-software community
organisation. It does **not** provide a corpus-level licence, consent protocol,
manipulation annotations, speaker IDs, language/dialect metadata or a download
procedure suitable for this project.

Therefore:

- `licence.status = UNVERIFIED`
- `access.status = DATA_OWNER_APPROVAL_REQUIRED`
- `research_use.allowed = false`
- registry status = `BLOCKED`
- no contact was made with Swecha
- no private data was uploaded anywhere

---

## 2. Non-negotiable safeguards

### Authentic contributions

Authentic community recordings are `real` with
`manipulation_type=NOT_APPLICABLE`. They are never labelled `fake` merely
because they are community recordings.

### Explicit fake labels

A `fake` label is accepted only when all of the following are present:

- `metadata.swecha_manipulation_label = ANNOTATED_FAKE`
- explicit non-sentinel `manipulation_type`
- explicit provenance (`original_source_id`, `collection_source`)
- documented licence and permitted research use
- `consent_status = CONSENTED`

### Prohibited transformations

The following metadata flags block a record:

- `synthetic_voice_clone`
- `generated_from_community_identity`
- `voice_conversion`

No synthetic voice or identity is generated from a community member.

### Consent

`consent_status=CONSENTED` is mandatory for Swecha community data. `UNKNOWN`,
`UNAVAILABLE`, `PENDING`, `NOT_APPLICABLE` and `NOT_CONSENTED` are rejected at
the Swecha policy layer.

### Privacy

Manifests and reports keep opaque `identity_id`/`speaker_id` tokens only. Raw
names, phone numbers, emails, addresses or secrets are rejected by schema
validation and are never copied into governance reports.

### Language and dialect

Telugu is `language="te"`. Dialect is preserved when supplied and reported as
missing when absent; it is never guessed.

---

## 3. Policy flow

```
authorised local data
  -> explicit annotation manifest
  -> validate_swecha_records()
  -> validate_governance()
  -> Telugu protocol (metrics = null)
  -> group-disjoint split protocol
```

If any stage reports `BLOCKED`, the sample is not eligible for training or
evaluation.

---

## 4. Registry blockers

From `data_engineering/dataset_registry.json`, exact blocker:

> No authorised local corpus, licence, consent record or annotation provenance
> was supplied; no contact was made.

Required manual actions:

1. Obtain explicit authorisation from the data owner.
2. Record licence, consent scope and permitted use in writing.
3. Supply explicit labels, language/dialect, opaque speaker/identity tokens,
   source IDs and manipulation annotations.
4. Keep private data local; do not upload it to external services.
5. Update `local_availability`, `licence` and `blocking_reason` in the registry
   only after evidence exists.

---

## 5. Telugu protocol boundary

The Telugu builder filters `language="te"`, applies Swecha safeguards, keeps
identity/speaker/source groups disjoint and returns:

```json
{
  "metrics": null,
  "metrics_note": "This protocol builder does not compute or fabricate accuracy metrics."
}
```

This means:

- no Telugu deepfake detection accuracy is claimed
- no audio deepfake detection result is claimed
- no multimodal detection result is claimed
- aggregate metrics, if ever produced, must come from a separately approved
  evaluation on an untouched group-disjoint holdout
- raw community identifiers must not be published

---

## 6. Commands

```bash
python -m data_engineering.cli adapters --name swecha
python -m data_engineering.cli registry --dataset swecha-corpus
python -m data_engineering.cli governance \
  --manifest /path/to/swecha_manifest.jsonl \
  --base-dir /path/to/authorised/data \
  --json-report /path/to/swecha_governance.json \
  --force
python -m data_engineering.cli telugu-eval \
  --manifest /path/to/swecha_manifest.jsonl \
  --base-dir /path/to/authorised/data \
  --output /path/to/telugu_protocol.json \
  --force
python -m data_engineering.cli protocol \
  --manifest /path/to/swecha_manifest.jsonl \
  --base-dir /path/to/authorised/data \
  --scenario telugu_holdout \
  --output /path/to/telugu_holdout_protocol.json \
  --force
```

All paths are supplied by the user. No command contacts Swecha or downloads
data.

---

## 7. Test evidence

Synthetic tests in `tests/test_swecha.py` and `tests/test_phase2.py` verify:

- authentic `real` records pass policy checks
- fake labels without `ANNOTATED_FAKE` are blocked
- synthetic voice/identity flags are blocked
- missing consent is blocked
- Telugu protocol filters non-`te` samples and keeps `metrics: null`
- Swecha blocks propagate into the consolidated governance report

No real Swecha sample was used.
