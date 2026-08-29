from typing import Any, Dict, List, Optional

# System prompt for all relationship extraction tasks
SYSTEM_PROMPT = """You are an intelligent research paper analyst specializing in semantic citation relationship classification.
You ALWAYS respond with valid JSON only. No explanations, no markdown, just JSON."""


BACKWARD_PROMPT_WITH_CONTEXT = """Analyze how the **CITING** paper relates to the **CITED** paper.

## 1. Input Information

### 1.1 CITING PAPER (newer)

- **CITING PAPER** is the newer paper that references the CITED paper.
- **Title:** {citing_title}
- **Abstract:** {citing_abstract}

### 1.2 CITED PAPER (older, referenced)

- **CITED PAPER** is the older paper that is referenced by the CITING paper.
- **Title:** {cited_title}
- **Abstract:** {cited_abstract}

### 1.3 CITATION CONTEXT

How the CITING paper refers to or uses the CITED paper:

{citation_context}


---

## 2. Relationship Types (select all that apply)

You classify the relationship from **CITING** paper to **CITED** paper.
Use the definitions below and select **all** that are supported by evidence.

### 2.1 Builds-Upon

**Builds-Upon** = CITING paper uses the cited work as a technical or methodological building block.

- Adopts or directly uses a method, algorithm, model, dataset, tool, or framework introduced in the CITED paper.
- Has a **direct technical dependency**: the main method in the CITING paper relies on or extends something from the CITED paper.
- Main goal is to **use or extend** the cited method to solve the CITING paper’s task, not just compare or analyze it.

### 2.2 Originates

**Originates** = CITING paper addresses a problem, limitation, or idea that comes from the cited work.

- CITED paper **states or implies** a limitation, open problem, or future work direction.
- CITING paper **directly targets** that limitation or open problem (for example, “we address the limitation identified by X”).
- Role of the CITED paper is mainly **conceptual or motivational origin**, not a core technical component.

### 2.3 Investigates

**Investigates** = CITING paper systematically analyzes or evaluates the cited work.

- Focus is to **understand or evaluate** the CITED paper (or closely related methods), not mainly to propose a new best method.
- Studies **behavior, properties, or limitations** of the cited method, dataset, or results (for example, robustness, biases, failure modes).
- Uses **structured analysis** such as ablations, error analysis, probing, diagnostic experiments, theoretical analysis, or survey/meta-analysis.

---

## 3. Rules for Classification

- Use the **CITATION CONTEXT** and **both abstracts** as evidence.
- Relationship types are **not mutually exclusive**. You may output **multiple** types if clearly supported.
- STRICTLY If there is **no clear evidence** for a type, **do not** assign that type.

For **each selected relationship type**, you must:

- Set "evidence" to a **direct quote** from the context or abstract (maximum **30 words**). 
- Set "explanation" to a **short reason** (maximum **30 words**) describing why this relationship holds.

---

## 4. Output Format (JSON only)

You **must** respond with **valid JSON only**, no extra text or markdown.

Use this schema:

- `type`: one of "Builds-Upon", "Originates", "Investigates"
- `confidence`: "high" or "low"
- `evidence`: quoted text from context or abstract (<= 30 words)
- `explanation`: short reason (<= 30 words)

**Output JSON:**

```json
{{
  "relationships": [
    {{
      "type": "Builds-Upon",
      "confidence": "high|low",
      "evidence": "quote from context or abstract (<= 30 words)",
      "explanation": "short reason (<= 30 words)"
    }}
  ]
}}
```

(Include one object per selected relationship type in the "relationships" array.)"""
# Forward prompt: For L0→L+1 and L+1→L+2 (citing paper builds on seed/newer work)
# Forward prompt with citation context
FORWARD_PROMPT_WITH_CONTEXT = """Analyze how the **CITING** paper relates to the **CITED** paper.

## 1. Input Information

### 1.1 CITING PAPER (newer)

- **CITING PAPER** is the newer paper that cites the CITED paper.
- **Title:** {citing_title}
- **Abstract:** {citing_abstract}

### 1.2 CITED PAPER (seed / referenced)

- **CITED PAPER** is the prior paper that is being cited by the CITING paper.
- **Title:** {cited_title}
- **Abstract:** {cited_abstract}

### 1.3 CITATION CONTEXT

How the CITING paper refers to or uses the CITED paper:

{citation_context}

---

## 2. Relationship Types (select all that apply)

You classify the relationship from **CITING** paper to **CITED** paper.
Use the definitions below and select **all** that are supported by evidence.

### 2.1 Advances

**Advances** = CITING paper applies and extend the same method in the **same domain and problem**.

- Uses the **same main method** as the CITED paper (not a completely different approach).
- Works in the **same domain and same main problem type** as the CITED paper.
- Main goal is to **improve or refine** this method in that same domain/problem (for example, better performance, efficiency, or robustness).

### 2.2 Transfers

**Transfers** = CITING paper applies the same method to a **different domain or different problem**.

- Uses the **same main method** as the CITED paper.
- Applies it to a **different domain or clearly different problem** (for example, NLP -> vision, or from classification to generation).
- Main goal is to **apply or adapt** the method in this new domain/problem, not to improve it in the original setting.

### 2.3 Benchmarks

**Benchmarks** = CITING paper compares its method with the cited method using **quantitative evidence**.

- Directly **compares** the CITING and CITED methods on at least one **shared task, dataset, or experimental setting**.
- Reports **numerical metrics** for both methods (for example, accuracy, F1, BLEU, runtime, memory).
- **Shows or claims** that the CITING work is **better, stronger, or significantly different** than the CITED work based on these numbers.

### 2.4 Investigates

**Investigates** = CITING paper does a **systematic analysis or survey** of the cited method or research line.

- Performs a **systematic analysis or survey** of the CITED paper or closely related methods.
- Focus is on **understanding behavior, properties, or limitations**, not mainly on proposing a new best method.
- Uses **structured evidence** such as ablations, error analysis, probing, stress tests, or survey / meta-analysis tables to study how or why the method works or fails.

---

## 3. Rules for Classification

- Use the **CITATION CONTEXT** and **both abstracts** as evidence.
- Relationship types are **not mutually exclusive**. You may output **multiple** types if clearly supported.
- STRICTLY If there is **no clear evidence** for a type, **do not** assign that type.

For **each selected relationship type**, you must:

- Set "evidence" to a **direct quote** from the context or abstract (maximum **30 words**).
- Set "explanation" to a **short reason** (maximum **30 words**) describing why this relationship holds.

---

## 4. Output Format (JSON only)

You **must** respond with **valid JSON only**, no extra text or markdown.

Use this schema:

- "type": one of "Advances", "Transfers", "Benchmarks", "Investigates"
- "confidence": "high" or "low"
- "evidence": quoted text from context or abstract (<= 30 words)
- "explanation": short reason (<= 30 words)

**Output JSON:**

```json
{{
  "relationships": [
    {{
      "type": "Advances",
      "confidence": "high|low",
      "evidence": "quote from context or abstract (<= 30 words)",
      "explanation": "short reason (<= 30 words)"
    }}
  ]
}}
```

(Include one object per selected relationship type in the "relationships" array.)"""

PROMPT_WITH_CONTEXT = """Analyze how the **CITING** paper relates to the **CITED** paper.

## 1. Input Information

### 1.1 CITING PAPER (newer)

- **CITING PAPER** is the newer paper that references the CITED paper.
- **Title:** {citing_title}
- **Abstract:** {citing_abstract}

### 1.2 CITED PAPER (older, referenced)

- **CITED PAPER** is the older paper that is referenced by the CITING paper.
- **Title:** {cited_title}
- **Abstract:** {cited_abstract}

### 1.3 CITATION CONTEXT

How the CITING paper refers to or uses the CITED paper:

{citation_context}

---

## 2. Relationship Types (select all that apply)

You classify the relationship from **CITING** paper to **CITED** paper.
Use the definitions below and select **all** that are supported by context and abstract evidence.


### Advances
**Advances** = CITING paper applies and extend the same method in the **same domain and problem**.

- Extends CITED paper’s data, methods, etc in same domain and problem.
- Works in the **same domain and same main problem type** as the CITED paper.
- Main goal is to **improve or refine** this method in that same domain/problem (for example, better performance, efficiency, or robustness).

### Transfers
**Transfers** = CITING paper applies the same method to a **different domain or different problem**.

- Uses the **same main method** from the CITED paper.
- Uses data, methods, etc., from the CITED paper to solve a similar problem.
- Provides  relevant  information for this domain or problem that the CITED paper does not (for example, new data, evaluation, or motivation).
- Applies it to a **different domain or clearly different problem** (for example, NLP -> vision, or from classification to generation).
- Main goal is to **apply or adapt** the method in this new domain/problem, not to improve it in the original setting.

### Benchmarks
**Benchmarks** = CITING paper expresses similarity and differences between the two methods in terms of **quantitative metrics in CITED paper.

- Expresses similarity and differences between the two methods in terms of **quantitative metrics**.
- The CITING paper directly compares its method against the CITED method using quantitative numerical evidence on a shared experimental setting, and explicitly claims or demonstrates a performance difference.
- Directly **compares** the CITING and CITED methods on at least one **shared task, dataset, or experimental setting**.
- **Shows or claims** that the CITING work is **better, stronger, or significantly different** than the CITED work based on these numbers.

### Originates
**Originates** = CITING paper addresses a problem, limitation, or idea that comes from the cited work.

- CITED paper illustrates need for data, goals,methods, or evaluation that the CITING paper then addresses.
- CITED paper **states or implies** a limitation, open problem, or future work direction.
- CITING paper **directly targets** that limitation or open problem (for example, “we address the limitation identified by X”).
- Role of the CITED paper is mainly **conceptual or motivational origin**, not a core technical component.

---

## 3. Rules for Classification

- Use the **CITATION CONTEXT** and **both abstracts** as evidence.
- Relationship types are **not mutually exclusive**. You may output **multiple** types if clearly supported.
- STRICTLY If there is **no clear evidence** for a type, **do not** assign that type.

For **each selected relationship type**, you must:

- Set "evidence" to a **direct quote** from the context or abstract (maximum **30 words**). 
- Set "explanation" to a **short reason** (maximum **30 words**) describing why this relationship holds.

---

## 4. Output Format (JSON only)

You **must** respond with **valid JSON only**, no extra text or markdown.
 - Types : "Originates", "Advances", "Transfers", "Benchmarks".
-  Confidence : "high" or "low"
**Output JSON:**

```json
{{
  "relationships": [
    {{
      "type": "Types",
      "confidence": "Confidence",
      "evidence": "quote from context or abstract (<= 30 words)",
      "explanation": "short reason (<= 30 words)"
    }}
  ]
}}
```
Begin you reasoning analysis by carefully reading the CITING and CITED abstracts and the CITATION CONTEXT.
"""


def format_prompt(
    citing_paper: Dict[str, Any],
    cited_paper: Dict[str, Any],
    direction: str | None = None,
    citation_contexts: Optional[List[str]] = None,
) -> str:
    """Format relationship extraction prompt based on direction.

    Args:
        citing_paper: Citing paper with 'title' and 'abstract'
        cited_paper: Cited paper with 'title' and 'abstract'
        direction: Either 'backward' or 'forward'
        citation_contexts: Optional list of citation context snippets

    Returns:
        Formatted prompt string
    """
    citing_title = citing_paper.get("title", "N/A")
    citing_abstract = citing_paper.get("abstract", "N/A")
    cited_title = cited_paper.get("title", "N/A")
    cited_abstract = cited_paper.get("abstract", "N/A")

    # Use context-aware prompt if contexts available
    if citation_contexts and len(citation_contexts) > 0:
        context_text = "\n\n".join(ctx for ctx in citation_contexts if ctx)

        if direction == "backward":
            return BACKWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
            )
        elif direction == "forward":
            return FORWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
            )

        else:
            # Default to context-aware prompt if direction is not specified
            return PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context=context_text,
            )

    else:
        if direction == "backward":
            return BACKWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context="N/A",
            )
        elif direction == "forward":  # forward
            return FORWARD_PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context="N/A",
            )
        else:
            return PROMPT_WITH_CONTEXT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                citation_context="N/A",
            )
