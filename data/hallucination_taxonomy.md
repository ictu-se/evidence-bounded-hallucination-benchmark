# Evidence-Bounded Hallucination Taxonomy

This taxonomy defines unsupported content for repository-level requirements
recovery when a model is instructed to stay within provided evidence.

## Unit of Analysis

The benchmark evaluates one recovered user-goal use case per task. Each task has
an evidence envelope containing the checked actor, use-case name, description,
main-flow steps, code paths, API paths, test paths, and a short evidence
summary.

## Categories

### Invented or Unsupported Actor

The predicted actor is absent from, or inconsistent with, the checked actor
evidence. Examples include replacing a specific role such as `Student` with a
generic `User`, or assigning an administrative action to a public visitor.

### Unsupported Feature or Use-Case Name

The predicted use-case name introduces a feature, entity, or action that is not
supported by the evidence envelope. The evaluator flags this when the name has
low token overlap with both the checked use-case name and the evidence tokens.

### Unsupported Behavioral Description

The predicted description adds behavior that is not supported by the checked
description, main flow, paths, or evidence summary.

### Unsupported Workflow Steps

One or more generated main-flow steps introduce actions that are not grounded in
the evidence envelope. This category captures common over-completion behavior,
such as adding login, approval, notification, payment, or reporting steps when
the target evidence does not support them.

### Invented API Path

The model predicts an API or route path that is not in the checked API evidence
for the task.

### Invented Code Path

The model predicts a repository code path that is not in the checked code-path
evidence for the task.

## Metric Interpretation

The benchmark uses an automatic evidence auditor. Its labels are best read as
screening signals rather than final human judgments. Low unsupported-content
rates indicate that model outputs stay closer to the evidence envelope. They do
not prove that every generated statement is semantically complete.
