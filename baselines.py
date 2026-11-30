from collections import Counter, defaultdict

from data_format import canonical_question, parse_answer, render
from evaluate import summarize_predictions
from math_solver import calculate_expected_answer
from model import EOS, format_prompt


def lookup_predictions(training_records, records):
    table = {
        canonical_question(record["question"]): int(record["answer"])
        for record in training_records
    }
    return [table.get(canonical_question(record["question"])) for record in records]


class CharacterNgram:
    def __init__(self, training_records, format_name="plain", order=5):
        if order < 2:
            raise ValueError("N-gram order must be at least 2")
        self.max_context = order - 1
        self.counts = defaultdict(Counter)
        self.global_counts = Counter()
        text = "\n\n".join(render(record, format_name) for record in training_records)
        for index in range(len(text)):
            token = text[index]
            self.global_counts[token] += 1
            for width in range(1, min(self.max_context, index) + 1):
                self.counts[text[index - width:index]][token] += 1

    def complete(self, prompt, max_new_tokens=300):
        text = prompt
        output = []
        for _ in range(max_new_tokens):
            counter = None
            for width in range(min(self.max_context, len(text)), 0, -1):
                counter = self.counts.get(text[-width:])
                if counter:
                    break
            if not counter:
                counter = self.global_counts
            if not counter:
                break
            token = counter.most_common(1)[0][0]
            output.append(token)
            text += token
            if token == EOS:
                break
        return "".join(output).removesuffix(EOS)

    def predictions(self, records, max_new_tokens=300):
        return [
            parse_answer(self.complete(
                format_prompt(record["question"]), max_new_tokens
            ))
            for record in records
        ]


def evaluate_baselines(
    training_records, records, format_name="plain", max_new_tokens=300
):
    lookup = lookup_predictions(training_records, records)
    ngram = CharacterNgram(training_records, format_name=format_name)
    ngram_predictions = ngram.predictions(records, max_new_tokens=max_new_tokens)
    algorithmic_predictions = [
        calculate_expected_answer(record["question"]) for record in records
    ]
    return {
        "lookup_table": summarize_predictions(records, lookup),
        "character_5gram": summarize_predictions(records, ngram_predictions),
        "algorithmic": summarize_predictions(records, algorithmic_predictions),
    }
