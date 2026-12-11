# Atlas UI System — Context Window + RAG AI Chatbot

## Design direction: Carbon Bloom

A distinctive, calm, dark workspace with a warm graphite foundation, a sharp chartreuse action color, and a soft lavender signal for document retrieval. The interface is designed around the product's primary workflow: **add sources → build the index → ask and explore**. Technical controls remain available, but are grouped into collapsible areas so the document and conversation tasks stay in focus.

## Color tokens

| Role | Name | Hex | Use |
|---|---|---|---|
| Main canvas | Carbon Black | `#101014` | Main app background |
| Sidebar | Graphite | `#17171F` | Knowledge library and navigation |
| Main surface | Charcoal Panel | `#1D1D27` | Chat cards and workspace surfaces |
| Raised surface | Ash Slate | `#262633` | Inputs, metric cards, secondary controls |
| Hover surface | Soft Graphite | `#30303E` | Hover and active secondary controls |
| Primary action | Bloom Chartreuse | `#D7F36B` | Indexing, primary action, active state |
| Primary hover | Light Bloom | `#E5FF83` | Primary button hover |
| Retrieval accent | Orchid Mist | `#B9A4FF` | RAG references, source chips, assistant accent |
| Main text | Warm Porcelain | `#F3F0E7` | Headings and readable body text |
| Supporting text | Quiet Mauve | `#A5A2B3` | Captions, hints, metadata |
| Borders | Graphite Line | `#393847` | Card and input boundaries |
| Success | Mint Signal | `#9BE2B8` | Connected / ready states |
| Warning | Soft Amber | `#FFC56B` | Context and configuration warnings |
| Error | Coral Signal | `#FF927E` | Missing connection and failure states |

## Meaning and usage rules

- **Chartreuse means action.** Reserve it for the main indexing action, focus states, and the active workflow step.
- **Lavender means retrieved knowledge.** Use it for source tags and RAG indicators, not for primary buttons.
- **Mint means ready.** Use it for healthy service or index status only.
- **Amber means attention.** Use it for context-budget warnings and configuration cautions.
- **Coral means a problem.** Use it for missing API configuration or failed actions.
- Keep large surfaces neutral. Avoid using every accent in one component.

## Task-first layout

### 1. Knowledge library

The sidebar starts with the highest-frequency task: adding source files. It makes supported formats visible, gives the indexing button a clear verb, shows indexed document and passage counts, and provides an expandable file list. Retrieval controls are placed directly below the library because they affect document-grounded answers.

### 2. Main workspace

The hero area explains the assistant's value and surfaces model, context, Groq readiness, and RAG-index status. Three compact status tiles show the document corpus, available input budget, and current conversation size.

### 3. Guided first-use state

When there is no conversation, the main area explains the three-step workflow: add sources, build the index, then ask questions. This replaces an empty chat with a practical onboarding path.

### 4. Conversation and references

Messages use restrained surfaces and clear role distinction. Retrieved filenames appear as lavender source chips, and matched passages remain inspectable in an expander after a document-grounded answer.

### 5. Advanced controls

Context monitoring, model/generation controls, and conversation export tools are grouped into expanders. They remain accessible without competing with the primary workflow.

## Accessibility and interaction

- Warm off-white text is used on dark surfaces for comfortable reading.
- Muted text is reserved for supporting information, not essential instructions.
- Buttons have explicit hover and focus differentiation.
- Status is communicated with labels and shape/color cues, rather than color alone.
- Layout collapses to a single workflow column on narrow screens.

## Applied files

- `.streamlit/config.toml`: base theme and primary palette.
- `app.py`: design tokens, hero, task-first sidebar, workspace metrics, guided empty state, chat styling, source chips, and grouped advanced controls.

## Product principle

The interface should answer three questions at a glance: **Where do I add knowledge? Is it indexed? Where do I ask?** Advanced settings should never obscure those answers.
