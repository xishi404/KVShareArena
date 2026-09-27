# Add a method or report a result

Implement `BaseRepairMethod`, then register your class with `@register("my_method")`.

```python
from kvsharearena import AnswerResult, BaseRepairMethod, register

@register("my_method")
class MyMethod(BaseRepairMethod):
    track = {"re"}

    def setup(self, model_id, config):
        raise NotImplementedError("Load your receiver and method here")

    def build_cache(self, source_text):
        raise NotImplementedError("Encode one source without the question")

    def answer(self, question, caches, config):
        raise NotImplementedError("Return AnswerResult with text and measured costs")
```

See `kvsharearena/drivers/naive_pos.py` for a working implementation. Import a new driver before
calling the harness so that its registration runs.

Use the frozen inputs without selecting samples after seeing results. Include a method card with the
model, backend, versions, training data, implementation source, and cost measurement procedure. Never
substitute zeros for unavailable cost measurements.

```bash
kva validate runs/my_method.json --data_dir data/queryset
kva score runs/my_method.json --data_dir data/queryset --model_slug qwen3-8b
kva submit runs/my_method.json --data_dir data/queryset --dry-run
```

The last command prepares the files and a pull request body locally without publishing. Without
`--dry-run`, and with the GitHub CLI (`gh`) signed in, `kva submit` forks this repository and opens a
pull request with the result file and the method card. Maintainers re-score the result on CPU before
review; results are added to the leaderboard only after review.

Review requires matching model and prompt settings, the frozen sample ids and gold answers,
independently recomputed quality, and documented costs. An uploaded score file is not evidence of
verification. Never include access tokens, private paths, cluster logs, personal data, or model weights
in submissions.
