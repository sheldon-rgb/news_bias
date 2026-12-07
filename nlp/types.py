from dataclasses import dataclass, field


@dataclass
class Article:
    id: str
    source: str
    title: str
    text: str
    url: str = ""
    sentences: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.id} · {self.source}"

    @property
    def word_count(self) -> int:
        return len(self.text.split())
