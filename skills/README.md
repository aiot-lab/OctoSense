# OctoSense Project Skills

These skills describe the current repository APIs and workflows. They are project-local, not a general cross-project skill package.

## Skill index

- [OctoSense](octosense/SKILL.md): shared semantics and routing to the five specialized skills.
- [IO](octosense-io/SKILL.md): RF readers, semantic samples, and reader integration.
- [Datasets](octosense-datasets/SKILL.md): metadata-first views, lazy loading, and split audits.
- [Transforms](octosense-transforms/SKILL.md): composable processing with semantic contracts.
- [Models](octosense-models/SKILL.md): registered models, input contracts, and explicit alignment.
- [Benchmark](octosense-benchmark/SKILL.md): spec-native execution and artifacts.

For existing metadata, start with the datasets skill and its metadata-view reference. For numerical processing, start with transforms. Load only the relevant skill and references; inspect implementation by method name only when the public guidance leaves a specific question unresolved.

## Usage boundaries

- Use `import octosense as octo`.
- Data access, execution environment, and hardware come from the current task.
- Public skills contain no environment-specific endpoints, credentials, scripts, or directory assumptions.
- Use current APIs rather than historical names or wrappers that hide them.

## Project exposure

`skills/` is the source of truth. `.codex/skills/` and `.agent/skills/` expose these files through references or symlinks; do not maintain duplicate copies. Global installation requires reviewing and migrating the project dependencies first.
