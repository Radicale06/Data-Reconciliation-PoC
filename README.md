# Order-Trade Reconciliation PoC

A GenAI reconciliation proof of concept 
### Prerequisites
- Python 3.10+
- OpenAI API key

### Setup
set `.env` to contains your OpenAI API key:
```
OPENAI_API_KEY=sk-...
```

### Run the PoC

```powershell

python run_poc.py --sample nb_of_tests

```

1. **GenAI Semantic Enrichment**: GPT-4 extracts structured information from messy reference fields
2. **Probabilistic Matching**: Soft confidence scores instead of hard rules
3. **Multi-Scenario Support**: Handles 1:1, N:1, 1:N, and N:M matching
4. **Explainable AI**: LLM provides reasoning for each match decision
5. **Human Review Queue**: Low-confidence matches routed for manual review


