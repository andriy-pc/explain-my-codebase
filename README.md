# 🔍 Explain My Codebase — Semantic Search for Python Repositories

> Ask plain-English questions about any Python codebase and get precise, context-aware answers backed by real code snippets.

---

## 💡 High-Level Idea

Reading an unfamiliar codebase is hard. Grep is too literal. Full-text search misses intent. LLM chat without context hallucinates.

**Explain My Codebase** bridges the gap by building a local semantic search index over your `.py` files and letting you query it in natural language:

```
> Where is authentication implemented?
> How does the API client work?
> What handles database connection pooling?
```

It returns the most relevant code chunks — complete with file paths and line numbers — so you can jump straight to what matters.

This is a practical, minimal **Retrieval-Augmented Generation (RAG)** system applied to source code.

---

## 🗺️ Roadmap

- [ ] Support for `.js` / `.ts` / `.java` / `.go` / `.rs` files
- [ ] Incremental re-indexing (only re-embed changed files)
- [ ] Interactive query REPL mode
- [ ] LLM-generated answers using retrieved chunks as context (full RAG)
- [ ] Web UI

---

## 📄 License

MIT License. See [LICENSE](./LICENSE) for details.