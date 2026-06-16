from typing import Callable, List


class LocalExchanger:
    def __init__(self, generator: Callable[[], List]) -> None:
        self.generator = generator
        self.to_exchange: List = []

    def publish(self, lymphocytes: List) -> None:
        self.to_exchange = lymphocytes

    def receive(self) -> List:
        return self.generator()
