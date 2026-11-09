"""One SDK, explicit model selection and conservative pre-request token admission."""
import json
from dataclasses import dataclass


@dataclass
class Budget:
    limit: int
    spent: int = 0

    def reserve(self, amount):
        if amount > self.limit - self.spent:
            raise BudgetExceeded('Token budget cannot admit the next request')
        self.spent += amount

    def settle(self, reserved, actual):
        # An absent usage report must never refund a request.
        if actual is not None:
            self.spent += actual - reserved


class BudgetExceeded(RuntimeError):
    pass


class Model:
    def __init__(self, name):
        from openai import OpenAI
        self.client = OpenAI(max_retries=0, timeout=60)
        self.name = name

    def available(self):
        return sorted(model.id for model in self.client.models.list().data)

    def check(self):
        if self.name not in self.available():
            raise ValueError('Configured model not available for this API account')

    def decide(self, messages, budget, max_output):
        # UTF-8 bytes overestimate normal tokenization; include framing allowance.
        # Reserve the full output cap, including reasoning tokens, before API I/O.
        prompt_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 1024
        reservation = prompt_bound + max_output
        budget.reserve(reservation)
        response = self.client.responses.create(
            model=self.name, input=messages, max_output_tokens=max_output,
            text={'format': {'type': 'json_object'}}, store=False,
        )
        actual = response.usage.total_tokens if response.usage else None
        budget.settle(reservation, actual)
        return response.output_text, {'tokens': actual, 'reserved': reservation,
                                     'response_id': response.id}
